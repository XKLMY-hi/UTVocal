"""Multi-singer Japanese phone-to-acoustics model. No per-singer embedding table.

A bank contributes a static five-vowel vector. Its continuous pitch response
is evaluated on a nominal grid, independently of any manual F0 edits.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .. import acoustic as am, analysis_v2 as ac
from .. import performance as perf
from ..articulation import Timing, from_score
from ..provenance import sha256
from ..score import score_key
from ..tuning import Tuner
from . import sequence as seq, tract as tr


FORMAT = "utvocal.joint.acoustics.v1"
MODES = ("bare", "fixed", "guided")
SHAPE = slice(2, 2+tr.N)
SCALE = am.SCALE.copy()
SCALE[SHAPE] = .115
COLOR = tr.N


def target(frames):
    y = am.target(frames)
    y[:, SHAPE] = tr.zero_gain(y[:, SHAPE])
    return y


def table_check(table):
    array = np.asarray(table, dtype=np.float32)
    if array.shape != (seq.COUNT, am.OUT) or not np.isfinite(array).all():
        raise ValueError("Invalid phone templates")
    return array


class Projection:
    """Precompute an observation grid once. Never synthesize from observed query envelopes."""

    def __init__(self, field):
        self.field = field
        notes = np.clip(np.arange(128), 36, 84)
        self.mean = field.predict(notes[:, None], np.arange(tr.K)[None]).astype(np.float32)
        self.operator = tr.operator(notes, harmonic=field.harmonic).astype(np.float32)

    def bank(self, code=None):
        shape = np.zeros((tr.K, tr.N)) if code is None else tr.validate(code, (tr.K, tr.N))
        delta = np.einsum("tij,vj->tvi", self.operator, shape).astype(np.float32)
        return Bank(self.mean+delta, delta, tr.zero_gain(shape.mean(0)).astype(np.float32))


@dataclass(frozen=True)
class Bank:
    vowels: np.ndarray
    delta: np.ndarray
    global_shape: np.ndarray

    def features(self, state, midi):
        if state.shape != midi.shape:
            raise ValueError("Expected aligned phone and register arrays")
        ix = state-seq.FIRST
        live = (ix >= 0) & (ix < tr.K)
        shape = np.zeros((*state.shape, tr.N), dtype=np.float32)
        color = np.broadcast_to(self.global_shape, shape.shape).copy()
        color[state == seq.REST] = 0.
        index = midi[live], ix[live]
        shape[live] = self.vowels[index]
        color[live] = self.delta[index]
        return shape, color


def base(table, mode, bank, state, midi):
    """Zero code and no profile are equivalent. Shape carries no loudness."""
    y = table[state].copy()
    if mode == "bare":
        return y, np.zeros((*state.shape, COLOR), dtype=np.float32)
    if mode not in MODES or not isinstance(bank, Bank):
        raise ValueError("Expected a timbre prior for the anchored model")
    shape, color = bank.features(state, midi)
    use = (state >= seq.FIRST) & (state < seq.STOP)
    y[..., SHAPE][use] = shape[use]
    return y, color


class Model(nn.Module):
    """Shared local context. Absolute note can be blocked from the envelope head."""

    def __init__(self, mode="fixed", width=96, dilations=(1, 2, 4, 8, 16), *, block_register=False):
        super().__init__()
        if (mode not in MODES or width not in (48, 64, 96, 128, 160, 192, 256)
                or not 0 < len(dilations) <= 12 or any(d not in (1, 2, 4, 8, 16, 32) for d in dilations)):
            raise ValueError("Invalid joint acoustic architecture")
        self.mode = mode
        self.block_register = block_register
        self.symbols = nn.Embedding(seq.COUNT, 20)
        self.stem = nn.Linear(60+seq.FEATURES, width)
        self.note = nn.Sequential(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, width))
        if mode == "guided":
            self.voice = nn.Sequential(nn.Linear(COLOR, width, bias=False), nn.Tanh(),
                                       nn.Dropout(.15), nn.Linear(width, width, bias=False))
        self.context = nn.Sequential(*(am.TemporalBlock(width, d) for d in dilations), nn.LayerNorm(width))
        self.envelope = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, tr.N))
        self.other = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, am.OUT-tr.N))

    def forward(self, tokens, features, midi, color):
        positions = (midi.to(features.dtype)-60.)/12.
        p = positions.clamp(-2., 2.)
        h = self.note(torch.stack((p, p*p, torch.abs(p)), -1))
        z = self.stem(torch.cat((self.symbols(tokens).flatten(-2), features), -1))
        if self.mode == "guided":
            z = z+self.voice((color/.14).clamp(-4., 4.))
        if not self.block_register:
            z = z+h
        z = self.context(z)
        shape = self.envelope(z)
        shape = shape-shape.mean(-1, keepdim=True)
        aux = self.other(z+h)
        return torch.cat((aux[..., :2], shape, aux[..., 2:]), -1)


class Prior:
    def __init__(self, model, table, projection, device="cpu"):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.table = table_check(table).copy()
        self.projection = projection

    @torch.inference_mode()
    def predict(self, sequence, bank=None, *, plan=None, learned=True):
        if plan is not None and (not np.array_equal(plan.on, sequence.on)
                                 or len(plan.pitch) != len(sequence.state)):
            raise ValueError("Different timing in the score and acoustic clock")
        if bank is None and self.model.mode != "bare":
            bank = self.projection.bank()
        y, color = base(self.table, self.model.mode, bank, sequence.state, sequence.midi)
        if learned:
            rows = (sequence.tokens, sequence.features, sequence.midi, color)
            args = [torch.as_tensor(x, device=self.device)[None] for x in rows]
            y += self.model(*args)[0].cpu().numpy()*SCALE
        return am.controls(y, sequence if plan is None else plan)

    @classmethod
    def load(cls, path: Path, field_path: Path, device="cpu"):
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state.get("format") != FORMAT or state["proof"]["field"] != sha256(field_path):
            raise ValueError("Use the original vowel field with the selected acoustic prior")
        field, _ = tr.Field.load(field_path)
        with torch.random.fork_rng(devices=[]):
            model = Model(**state["architecture"])
        model.load_state_dict(state["network"])
        return cls(model, state["table"].numpy(), Projection(field), device), state["proof"]


class ScoreVoice:
    """Pass only the score, its predicted landmarks and bank parameters at runtime."""

    def __init__(self, acoustic_path, field_path, timing_path, tuner_path, *, device="cpu"):
        self.prior, self.proof = Prior.load(acoustic_path, field_path, device)
        self.timing = Timing.load(timing_path)
        self.tuner = Tuner.load(tuner_path)
        self.models = sha256(acoustic_path), sha256(field_path)

    def prepare(self, score, code=None):
        items = from_score(score)
        marks = self.timing.predict(items)
        lead = max(0, -int(marks[0, 0]))
        plan = am.design(items, marks, score.samples, lead=lead, tuner=self.tuner)
        sequence = seq.proposed(items, marks, score.samples, lead=lead)
        bank = self.prior.projection.bank(code)
        p = self.prior.predict(sequence, bank, plan=plan)
        spans, nuclei = perf.segments(items, marks)
        return perf.Prediction(score_key(score), plan, p, spans, nuclei)
