"""Optional, score-bound spectral prompts for voiced Japanese vowel nuclei."""

from dataclasses import dataclass
import json

import numpy as np
import torch

from . import analysis_v2 as ac, singer_prior as sp
from .dsp import HOP
from .expression import frame_grid, unique_keys
from .japanese import phones
from .score import score_key
from .texture import Texture


FORMAT = "utvocal.techniques.v1"
NAMES = ("belt", "breathy", "rough")
ROUGH_DEPTH = .55
RAMP = np.array([1., 2., 3., 4., 3., 2., 1.])/16.


def template(score):
    return dict(format=FORMAT, score_sha256=score_key(score), curves={name:[] for name in NAMES})


def style_shapes(prior, midi, vowel):
    """Population differences only. A supplied voice keeps its local baseline."""
    v = sp.VOWELS.index(vowel)
    ordinary = sp.at_note(prior.population[0], midi)[v]
    return np.stack([sp.at_note(prior.population[sp.MODES.index(name)], midi)[v]-ordinary
                     for name in NAMES[:2]])


def ramp(gate):
    smooth = np.convolve(np.pad(gate.astype(float), 3), RAMP, mode="valid")
    return (smooth*gate).astype(np.float32)


@dataclass(frozen=True)
class Cue:
    shift: torch.Tensor | None
    amount: torch.Tensor | None
    model: Texture | None
    seed: int

    def condition(self, controls):
        if self.shift is None:
            return controls
        shift = self.shift*controls[..., ac.STRENGTH, None]
        shape = controls[..., ac.ENV]+shift
        env = torch.clamp_min(shape-shape.amax(-1, keepdim=True), -sp.RANGE)
        out = controls.clone()
        out[..., ac.ENV] = torch.where(shift.any(-1, keepdim=True), env, controls[..., ac.ENV])
        return out

    def apply(self, signal):
        if self.amount is None:
            return signal
        return self.model(signal, self.amount, seed=self.seed)


class Techniques:
    """Bind notation and curves once. Cues never re-open weights or recordings."""

    def __init__(self, score, lead, curves, *, prior=None, texture=None):
        self.values, self.provided = frame_grid(score, lead, curves, NAMES, minimum=0.)
        if (self.values[:, 0]+self.values[:, 1] > 1.000001).any():
            raise ValueError("Combined belt and breathy strength must not exceed one")
        self.spectral = bool(self.values[:, :2].any())
        self.rough = bool(self.values[:, 2].any())
        if self.spectral and not isinstance(prior, sp.SingerPrior):
            raise ValueError("Belt and breathy curves require a singer prior")
        if self.rough and (not isinstance(texture, Texture) or texture.excitation != "shelf"):
            raise ValueError("Rough texture requires a low-frequency protected shelf model")
        self.lead = lead
        self.samples = lead+score.samples
        self.score_sha256 = score_key(score)
        self.texture = texture
        self.has_vowel = np.zeros(len(score.notes), bool)
        self.shapes = np.zeros((len(score.notes), 2, sp.N), np.float32)
        if self.spectral or self.rough:
            for j, note in enumerate(score.notes):
                cv = phones(note.lyric)
                if cv is None:
                    raise ValueError("Technique curves need unambiguous Japanese lyrics")
                if cv[1] == "N":
                    continue
                self.has_vowel[j] = True
                if self.spectral:
                    self.shapes[j] = style_shapes(prior, note.midi, cv[1])
        for array in (self.provided, self.values, self.has_vowel, self.shapes):
            array.setflags(write=False)

    def validate(self, key, lead, samples, mode):
        if (key, lead, samples) != (self.score_sha256, self.lead, self.samples):
            raise ValueError("Technique timeline no longer matches this score")
        if mode not in ("auto", "mixed"):
            raise ValueError("Singing techniques require pitched V2 analysis")

    def cue(self, values, gate, index, controls, offset):
        gate = ramp(gate & self.has_vowel[index])
        values = values*gate[:, None]
        device = controls.device
        shift, amount = None, None
        if self.spectral and values[:, :2].any():
            delta = np.einsum("ni,nij->nj", values[:, :2], self.shapes[index])
            shift = torch.as_tensor(delta, dtype=torch.float32, device=device)[None]
        if self.rough and values[:, 2].any():
            if self.texture.bias.device != device:
                raise ValueError("Load texture model on the renderer device")
            level = torch.as_tensor(values[:, 2], dtype=torch.float32, device=device)[None]
            amount = level*ROUGH_DEPTH*controls[..., ac.STRENGTH].clamp(0., 1.).square()
        return Cue(shift, amount, self.texture, (1471+offset*31) % 2**64)

    def for_unit(self, index, unit, positions, controls):
        grid = np.arange(len(self.values))
        rows = np.stack([np.interp(positions, grid, c) for c in self.values.T], axis=1)
        mask = (positions+.5)*HOP >= unit.note.start+self.lead
        return self.cue(rows, mask, np.full(len(mask), index, int), controls, unit.note.start)

    def for_plan(self, prediction, controls):
        plan = prediction.plan
        return self.cue(self.values, plan.on & ~plan.consonant, plan.index, controls, 0)

    @classmethod
    def load(cls, path, score, lead, *, prior=None, texture=None):
        data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_keys)
        if (not isinstance(data, dict) or set(data) != {"format", "score_sha256", "curves"}
                or data["format"] != FORMAT or data["score_sha256"] != score_key(score)):
            raise ValueError("Incompatible technique file or score")
        return cls(score, lead, data["curves"], prior=prior, texture=texture)


def from_args(args, score, lead):
    if args.techniques is None:
        if args.singer_prior or args.rough_model:
            raise ValueError("Supply a techniques file along with the requested models")
        return None
    prior = sp.SingerPrior.load(args.singer_prior)[0] if args.singer_prior else None
    texture = Texture.load(args.rough_model)[0].to(args.device) if args.rough_model else None
    return Techniques.load(args.techniques, score, lead, prior=prior, texture=texture)
