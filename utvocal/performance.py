"""Render predicted frames with no query spectrum, recording, phase or latent input."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from . import acoustic, analysis_v2 as ac, code_texture
from .articulation import Timing, from_score
from .dsp import HOP, SR
from .expression import Expression, Gesture
from .provenance import sha256
from .runtime_v2 import V2Codec
from .score import score_key
from .tuning import Tuner


@dataclass(frozen=True)
class Prediction:
    score_sha256: str | None
    plan: acoustic.Plan
    controls: np.ndarray
    spans: np.ndarray
    nuclei: np.ndarray

    def with_pitch(self, pitch):
        curve = np.array(pitch, dtype=np.float32, copy=True)
        if (curve.shape != self.plan.pitch.shape or not np.isfinite(curve).all()
                or curve.min() < -6900 or curve.max() > 5800):
            raise ValueError("Expected an absolute pitch curve on this score timeline")
        p = self.controls.copy()
        p[:, ac.PITCH] = np.where(p[:, ac.ACTIVE] > .5, curve, 0.)
        return replace(self, plan=replace(self.plan, pitch=curve), controls=p)

    def gesture(self, expression, device):
        if expression is None:
            return None
        if (not isinstance(expression, Expression) or expression.score_sha256 != self.score_sha256
                or expression.samples != self.plan.samples+self.plan.lead
                or expression.lead != self.plan.lead):
            raise ValueError("Expression and score timing must match")
        if not expression.values.any():
            return None
        t = (np.arange(len(self.plan.pitch))+.5)*HOP-self.plan.lead
        seconds = (t-self.nuclei[self.plan.index])/SR
        attack = np.exp(-.5*(seconds/np.where(seconds < 0, .026, .055))**2)
        return Gesture(torch.tensor(expression.values, device=device)[None],
                       torch.as_tensor(attack, device=device, dtype=torch.float32)[None, :, None],
                       tuple(bool(c.any()) for c in expression.values.T), 0)

    def gate(self, samples):
        """Smooth only at the ends of connected runs. Exactly zero outside the runs."""
        out = np.zeros(self.plan.samples+self.plan.lead, dtype=np.float32)
        for a, b in self.spans:
            start = max(0, a+self.plan.lead)
            end = min(len(out), b+self.plan.lead)
            if end <= start:
                continue
            out[start:end] = 1.
            fade = min(int(.004*SR), (end-start)//2)
            if fade:
                ramp = np.sin(np.linspace(0., np.pi/2, fade))**2
                out[start:start+fade] = ramp
                out[end-fade:end] = ramp[::-1]
        return samples[:len(out)]*out


def segments(items, marks):
    _, _, onset, nucleus, finish, connected = acoustic.timeline(items, marks)
    runs = np.column_stack((onset[np.r_[True, ~connected]], finish[np.r_[~connected, True]]))
    return runs, nucleus


def from_plan(plan, items, marks, prior, *, key=None, use_model=True):
    spans, nuclei = segments(items, marks)
    p = prior.predict(plan, use_model=use_model)
    return Prediction(key, plan, p, spans, nuclei)


def calibrated(plan, frame, temporal, typical, *, shape=.70, sharpen=True):
    """Blend the neural corrections in the training domain, not in waveform space.

    Both priors tend to predict intermediate periodicities near a transition.
    A smoothstep preserves the voiced/unvoiced decision at 0.5 and favors
    periodic or noise excitation away from the boundary.
    """
    weight = np.ones(acoustic.OUT)
    weight[0] = .85
    weight[2:2+len(ac.KNOTS)] = shape
    weight[2+len(ac.KNOTS):-4] = .65
    y = (acoustic.target(frame)+acoustic.target(temporal))*.5
    base = acoustic.target(typical)
    out = base+weight*(y-base)
    if sharpen:
        q = out[:, 1]
        out[:, 1] = q*q*(3.-2.*q)
    return acoustic.controls(out, plan)


class ScoreVoice:
    def __init__(self, acoustic_path: Path, timing_path: Path, tuner_path: Path, device="cpu"):
        self.timing = Timing.load(timing_path)
        self.tuner = Tuner.load(tuner_path)
        self.prior, self.proof = acoustic.AcousticPrior.load(acoustic_path, device)
        if self.proof["timing"] != sha256(timing_path) or self.proof["tuner"] != sha256(tuner_path):
            raise ValueError("Use the timing and tuning priors associated with this acoustic model")

    def prepare(self, score, *, use_model=True):
        items = from_score(score)
        marks = self.timing.predict(items)
        lead = max(0, -int(marks[0, 0]))
        plan = acoustic.design(items, marks, score.samples, lead=lead, tuner=self.tuner)
        return from_plan(plan, items, marks, self.prior, key=score_key(score), use_model=use_model)


class PairedVoice(ScoreVoice):
    """A pointwise and a temporal score model sharing timing, pitch and state means."""

    def __init__(self, frame_path, temporal_path, timing_path, tuner_path, device="cpu"):
        super().__init__(frame_path, timing_path, tuner_path, device)
        self.temporal, proof = acoustic.AcousticPrior.load(temporal_path, device)
        if (proof != self.proof or not np.array_equal(self.prior.table, self.temporal.table)
                or len(self.prior.model.blocks) or not len(self.temporal.model.blocks)):
            raise ValueError("Expected matching pointwise and temporal acoustic models in this order")
        self.models = (sha256(frame_path), sha256(temporal_path))

    def predict(self, plan):
        return calibrated(plan, self.prior.predict(plan), self.temporal.predict(plan),
                          self.prior.predict(plan, use_model=False))

    def prepare(self, score):
        items = from_score(score)
        marks = self.timing.predict(items)
        lead = max(0, -int(marks[0, 0]))
        plan = acoustic.design(items, marks, score.samples, lead=lead, tuner=self.tuner)
        spans, nuclei = segments(items, marks)
        return Prediction(score_key(score), plan, self.predict(plan), spans, nuclei)


@torch.inference_mode()
def residual(codec, p, kind, seed):
    """Generate a residual without target audio or an encoded reference phase."""
    model = codec.model
    if isinstance(kind, code_texture.Generated):
        return kind.spectrum(codec, p, seed)
    if kind == "zero":
        # Pad only the missing-code path to an integral number of 20 ms blocks.
        m = p.shape[1]
        if m % 4:
            p = torch.cat((p, p[:, -1:].expand(-1, -m % 4, -1)), 1)
        z = torch.zeros((1, p.shape[1]//4, model.config.latent), dtype=p.dtype, device=p.device)
        return codec.residual(p, z, seed)[:, :m]
    if kind in ("noise", "balanced"):
        rng = torch.Generator(device=p.device).manual_seed(seed)
        white = torch.randn((1, p.shape[1]*HOP), generator=rng, device=p.device)
        # Each real STFT bin has expected squared magnitude 3/8 under white
        # unit-variance excitation with the model's periodic Hann window.
        spectrum = model.spectrum(white)*model.amplitude(p)*model.support(p)*np.sqrt(8/3)
        return code_texture.balance(model, spectrum, p) if kind == "balanced" else spectrum
    raise ValueError("Expected a residual control or a loaded predictor")


@torch.inference_mode()
def synthesize(codec, prediction, *, kind="noise", expression=None, seed=421, techniques=None, upper=None):
    if not isinstance(codec, V2Codec) or codec.mode != "auto" or codec.analysis != ac.REFINED:
        raise ValueError("This acoustic model requires a pitched V2.1 decoder")
    p = torch.as_tensor(prediction.controls, dtype=torch.float32, device=codec.device)[None]
    f0 = torch.as_tensor(prediction.plan.pitch, dtype=torch.float32, device=codec.device)[None, :, None]
    if (p.shape != (1, f0.shape[1], ac.CHANNELS)
            or p.shape[1] != (prediction.plan.samples+prediction.plan.lead+HOP-1)//HOP):
        raise ValueError("Mismatched prediction lengths")
    cue = None
    if techniques is not None:
        from .techniques import Techniques
        if not isinstance(techniques, Techniques):
            raise ValueError("Expected aligned technique curves")
        plan = prediction.plan
        techniques.validate(prediction.score_sha256, plan.lead, plan.samples+plan.lead, codec.mode)
        cue = techniques.for_plan(prediction, p)
        p = cue.condition(p)
    texture = residual(codec, p, kind, seed)
    if upper is not None:
        if not isinstance(upper, code_texture.Upper):
            raise ValueError("Expected an upper-band predictor")
        texture = upper.apply(codec, p, texture, f0)
    gesture = prediction.gesture(expression, codec.device)
    waveform = codec.render(texture, p, f0, None, None, seed, gesture=gesture)
    if cue is not None:
        waveform = cue.apply(waveform)
    y = prediction.gate(waveform[0].cpu().numpy())
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite score synthesis")
    return y
