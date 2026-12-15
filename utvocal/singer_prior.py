"""Small singer prior for unobserved vowels and prompted techniques.

Inputs are stable 32-point log envelopes. Source pitch indexes only the
population subtraction, not the learned identity encoder. Target register
and requested mode enter the readout separately. All outputs are shapes.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import analysis_v2 as ac
from .timbre import centered
from .vowel_prior import VOWELS


FORMAT = "utvocal.singer_prior.v1"
NOTES = tuple(range(42, 85, 3))
MODES = ("ordinary", "straight", "belt", "breathy", "vibrato")
N = len(ac.KNOTS)
K = len(VOWELS)
SIGMA = .14
RANGE = ac.LOG_SPAN/5


def bound(x):
    """V2 relative log amplitudes, 0 dB at the maximum, 80 dB range."""
    v = centered(x)
    return np.maximum(v-v.max(-1, keepdims=True), -RANGE)


def at_note(values, note):
    """Interpolate population profiles over MIDI pitch. Clamp the end registers."""
    x = np.asarray(values)
    pitch = np.asarray(note, dtype=float)
    if (x.shape != (len(NOTES), K, N) or not np.isfinite(x).all() or not np.isfinite(pitch).all()
            or (pitch < 0).any() or (pitch > 127).any()):
        raise ValueError("Expected a complete register grid and finite MIDI notes")
    a = np.clip((pitch-NOTES[0])/3., 0., len(NOTES)-1.)
    i = np.minimum(a.astype(int), len(NOTES)-2)
    return x[i]+(a-i)[..., None, None]*(x[i+1]-x[i])


class SetModel(nn.Module):
    """Permutation-invariant pooling over *labeled* reference entries.

    One mean deviation plus a learned nonlinear summary form G. The local
    vector is exposed only when that vowel is explicitly in the support.
    """
    def __init__(self, width=64):
        super().__init__()
        self.register_buffer("labels", torch.eye(K))
        self.register_buffer("styles", torch.eye(len(MODES)))
        self.lift = nn.Sequential(nn.Linear(N+K, width), nn.SiLU(), nn.Linear(width, N))
        self.readout = nn.Sequential(nn.Linear(3*N+K+len(MODES)+4, width), nn.SiLU(),
                                     nn.Linear(width, width), nn.SiLU(), nn.Linear(width, N, bias=False))

    def encode(self, observations, mask):
        # Apply masking before any learned transform, and again before pooling.
        x = torch.where(mask[..., None], observations, 0.)
        tags = self.labels.expand(len(x), -1, -1)
        h = self.lift(torch.cat((x, tags), -1))-self.lift(torch.cat((torch.zeros_like(x), tags), -1))
        weight = mask.sum(1, keepdim=True).clamp_min(1)
        return torch.cat((x.sum(1), (h*mask[..., None]).sum(1)), -1)/weight

    def decode(self, g, x, mask, vowel, midi, mode):
        row = torch.arange(len(x), device=x.device)
        seen = mask[row, vowel, None]
        target = torch.where(seen, x[row, vowel], 0.)
        q = ((midi[:, None]-63.)/18.).clamp(-1.3, 1.3)
        count = mask.sum(1, keepdim=True)/K
        design = torch.cat((self.labels[vowel], self.styles[mode], q, q*q, count, seen.to(x.dtype)), -1)
        z = torch.cat((g, target), -1)
        # An empty deviation must leave the population prediction unchanged.
        z = nn.functional.dropout(z, p=.1, training=self.training)
        a = self.readout(torch.cat((z, design), -1))
        b = self.readout(torch.cat((torch.zeros_like(z), design), -1))
        result = a-b
        return result-result.mean(-1, keepdim=True)

    def forward(self, x, mask, vowel, midi, mode):
        return self.decode(self.encode(x, mask), x, mask, vowel, midi, mode)


class FrequencyFilter(nn.Module):
    """Shared per-frequency shrinkage, with no dense singer-specific transform.

    Predict gains for the global, local and smoothed differences. Inverting
    the deviations exactly inverts the correction, even on unseen voices.
    """

    def __init__(self, width=12):
        super().__init__()
        self.register_buffer("frequency", torch.tensor(ac.KNOTS, dtype=torch.float32))
        smooth = np.zeros((N, N), np.float32)
        for i in range(N):
            for j, w in enumerate((1., 2., 3., 4., 3., 2., 1.)):
                smooth[i, min(N-1, max(0, i+j-3))] += w/16.
        self.register_buffer("smooth", torch.from_numpy(smooth))
        self.gate = nn.Sequential(nn.Linear(10, width), nn.SiLU(), nn.Linear(width, 4), nn.Tanh())

    def forward(self, x, mask, vowel, midi, mode):
        rows = torch.arange(len(x), device=x.device)
        clean = torch.where(mask[..., None], x, 0.)
        count = mask.sum(1, keepdim=True).clamp_min(1)
        pooled = clean.sum(1)/count
        dev = ((clean-pooled[:, None]).abs()*mask[..., None]).sum(1)/count
        local = clean[rows, vowel]
        high = pooled-pooled@self.smooth.T
        detail = local-local@self.smooth.T
        f = self.frequency[None]
        # Only target register occurs here. Never pass a source note or singer ID.
        f0 = 440.*torch.exp2((midi[:, None]-69.)/12.)
        features = torch.stack((pooled.abs(), local.abs(), high.abs(), detail.abs(), dev,
                                (count/K).expand_as(local), mask[rows, vowel, None].expand_as(local),
                                (torch.log2(f/1000.)/3.).expand_as(local), f0/(f0+f),
                                (mode[:, None] == 0).expand_as(local)), -1)
        basis = torch.stack((pooled, local, high, detail), -1)
        delta = .65*(self.gate(features)*basis).sum(-1)
        return delta-delta.mean(1, keepdim=True)


def network(width, encoder="dense"):
    if encoder == "dense":
        return SetModel(width)
    if encoder == "filter":
        return FrequencyFilter(width)
    raise ValueError("Unknown singer correction model")


@dataclass(frozen=True)
class Signature:
    deviation: np.ndarray
    present: np.ndarray

    def __post_init__(self):
        if (self.deviation.shape != (K, N) or not np.isfinite(self.deviation).all()
                or self.present.shape != (K,) or self.present.dtype != np.bool_
                or not self.present.any() or np.any(self.deviation[~self.present])):
            raise ValueError("Malformed sparse reference")
        self.deviation.setflags(write=False)
        self.present.setflags(write=False)


class SingerPrior:
    """Two inference options share the same population baseline and coverage."""
    def __init__(self, support, population, gains, model=None):
        self.support = np.asarray(support, float)
        self.population = np.asarray(population, float)
        self.gains = np.asarray(gains, float)
        if (self.support.shape != (len(NOTES), K, N)
                or self.population.shape != (len(MODES), len(NOTES), K, N)
                or self.gains.shape != (2, K, 2)
                or not all(np.isfinite(a).all() for a in (self.support, self.population, self.gains))):
            raise ValueError("Invalid singer prior")
        self.model = model.eval() if model is not None else None

    def prepare(self, references):
        """Take only known vowels. A missing vowel requires no pitch or placeholder."""
        x, count = np.zeros((K, N)), np.zeros(K, int)
        seen = set()
        for r in sorted(references, key=lambda value: value.source):
            if r.vowel not in tuple(VOWELS) or r.source in seen or not r.source:
                raise ValueError("Use each independent vowel observation once")
            v = VOWELS.index(r.vowel)
            x[v] += (centered(r.envelope)-at_note(self.support, r.midi)[v])/SIGMA
            count[v] += 1
            seen.add(r.source)
        # Multiple layers vote within vowel. A densely sampled vowel does
        # not receive more weight than another vowel in the singer mean.
        return Signature(x/np.maximum(1, count[:, None]), count > 0)

    @torch.inference_mode()
    def predict(self, signature, vowel, midi, mode="ordinary", *, neural=True):
        if (not isinstance(signature, Signature) or vowel not in tuple(VOWELS)
                or mode not in MODES or np.ndim(midi) != 0):
            raise ValueError("Unknown vowel, note, mode or singer signature")
        v, m = VOWELS.index(vowel), MODES.index(mode)
        base = at_note(self.population[m], midi)[v]
        observed = signature.deviation
        mask = signature.present
        k = mask.sum()
        amount = self.gains[int(mask[v]), k-1]
        adjustment = amount[0]*observed.sum(0)/k+amount[1]*observed[v]
        if neural:
            if self.model is None:
                raise ValueError("No learned set correction in this prior")
            x = torch.tensor(observed, dtype=torch.float32)[None]
            y = self.model(x, torch.tensor(mask)[None], torch.tensor([v]),
                           torch.tensor([float(midi)], dtype=torch.float32), torch.tensor([m]))
            adjustment += y[0].numpy()
        return bound(base+SIGMA*adjustment)

    @classmethod
    def load(cls, path: Path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("format") != FORMAT:
            raise ValueError("Wrong singer prior format")
        with torch.random.fork_rng(devices=[]):
            model = network(**state["config"])
        model.load_state_dict(state["network"])
        return cls(state["support"].numpy(), state["population"].numpy(),
                   state["gains"].numpy(), model), state["proof"]
