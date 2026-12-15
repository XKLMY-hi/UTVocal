"""Japanese score-to-acoustics research model, independent of the waveform encoder.

No measured frames are accepted by the score front end. Pitch is supplied to
the oscillator separately from the predicted spectrum, even on a pitch edit.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from . import analysis_v2 as ac
from .articulation import INITIALS, NUCLEI, Mora, _ordered
from .dsp import HOP, SR
from .score import Note, Unit, pitch_plan


FORMAT = "utvocal.score_acoustics.v1"
OUT = ac.PITCH-1  # all but the deterministic ONSET, requested F0 and ACTIVE
ENERGY_FLOOR = np.log(.001)/5


@dataclass(frozen=True)
class Plan:
    features: np.ndarray
    on: np.ndarray
    initials: np.ndarray
    vowels: np.ndarray
    consonant: np.ndarray
    index: np.ndarray
    pitch: np.ndarray
    samples: int
    lead: int

    @property
    def state(self):
        """One template index per frame. 0 = rest, followed by initials, then nuclei."""
        return np.where(self.on, np.where(self.consonant, self.initials, len(INITIALS)+self.vowels), 0)


def units(items):
    """Equivalent onset-class spellings for the frozen score pitch predictor."""
    out = []
    for m in items:
        if not m.initial and m.nucleus != "N":
            marker = "あ"
        elif m.initial in ("r", "ry", "n", "ny", "m", "my", "y", "w") or m.nucleus == "N":
            marker = "ま"
        elif m.initial in ("g", "gy", "b", "by", "d", "z", "j"):
            marker = "が"
        else:
            marker = "か"
        out.append(Unit(Note(marker, m.midi, m.start, m.end), {}, m.start, m.end, 0, 0))
    return tuple(out)


def timeline(items, marks):
    _ordered(items)
    a = np.asarray(marks)
    if a.shape != (len(items), 2) or not np.issubdtype(a.dtype, np.signedinteger):
        raise ValueError("Expected integral onset and nucleus times per note")
    start = np.asarray([m.start for m in items])
    end = np.asarray([m.end for m in items])
    onset, nucleus = a.T
    connected = end[:-1] == start[1:]
    finish = end.copy()
    finish[:-1] = np.where(connected, onset[1:], finish[:-1])
    if ((onset > nucleus).any() or (nucleus >= finish).any() or (finish[:-1] > onset[1:]).any()
            or (abs(onset-start) > SR).any() or (abs(nucleus-start) > SR).any()):
        raise ValueError("Wrong order or incompatible landmark times")
    return start, end, onset, nucleus, finish, connected


def design(items, marks, samples, *, lead=0, tuner=None, pitch=None):
    """Map the written CV sequence and proposed landmarks to 5 ms centers."""
    if type(samples) is not int or samples <= 0 or type(lead) is not int or lead < 0:
        raise ValueError("Expected a positive length and nonnegative pre-roll")
    start, end, onset, nucleus, finish, connected = timeline(items, marks)
    t = (np.arange((samples+lead+HOP-1)//HOP)+.5)*HOP-lead
    i = np.maximum(0, np.searchsorted(onset, t, side="right")-1)
    active = (t >= onset[i]) & (t < finish[i])
    cs = np.asarray([INITIALS.index(m.initial) for m in items])
    vs = np.asarray([NUCLEI.index(m.nucleus) for m in items])
    midi = np.asarray([m.midi for m in items])
    before = (t < nucleus[i]) & (cs[i] > 0) & active
    duration = (end-start)/SR
    age = (t-onset[i])/SR
    remaining = (finish[i]-t)/SR
    center = (t-nucleus[i])/SR
    ratio = np.clip(age/np.maximum(1.e-6, age+remaining), 0., 1.)
    initial = np.eye(len(INITIALS))[cs[i]]
    vowel = np.eye(len(NUCLEI))[vs[i]]
    vowel_soon = (1+np.tanh(center/.018))*.5
    inputs = [np.ones(len(t)), before.astype(float), (midi[i]-65)/12.,
              np.log(duration[i].clip(.06, 2.)), ratio, ratio*(1-ratio),
              np.clip((t-start[i])/(.1*SR), -2., 2.), center.clip(-.1, .2)*10,
              ((nucleus-onset)[i]/(.1*SR)).clip(0., 3.), vowel_soon]
    for tau in (.012, .04, .12, .36):
        inputs += [np.exp(-np.maximum(age, 0.)/tau), np.exp(-np.maximum(remaining, 0.)/tau),
                   np.exp(-abs(center)/tau)]
    rows = [initial, vowel, initial*(1-vowel_soon[:, None]), vowel*vowel_soon[:, None]]
    for offset, neighbors, distance in ((-1, np.r_[False, connected], age),
                                        (1, np.r_[connected, False], remaining)):
        j = (i+offset).clip(0, len(items)-1)
        adjacent = neighbors[i]
        near = np.exp(-np.maximum(distance, 0.)/.1)*adjacent
        interval = ((midi[j]-midi[i])/6).clip(-2., 2.)
        inputs += [adjacent, adjacent*interval, near, near*interval, adjacent*(vs[i] == vs[j])]
        rows.append(np.eye(len(NUCLEI))[vs[j]]*near[:, None])
        if offset > 0:
            rows.append(np.eye(len(INITIALS))[cs[j]]*near[:, None])
    x = np.column_stack([*inputs, *rows]).astype(np.float32)
    x[~active] = 0.
    if pitch is None:
        sequence = units(items)
        pitch = (tuner.predict(sequence, samples, lead) if tuner is not None else
                 pitch_plan(sequence, samples, lead, vibrato=False))
    pitch = np.asarray(pitch, dtype=np.float32)
    if (pitch.shape != t.shape or not np.isfinite(pitch).all()
            or pitch.min() < -6900 or pitch.max() > 5800):
        raise ValueError("Expected a finite absolute pitch curve in the MIDI range")
    return Plan(x, active, cs[i], vs[i], before, i, pitch, samples, lead)


INPUT = design([Mora(0, SR, 60, "", "a")], [[0, 0]], SR).features.shape[1]


def target(p):
    """Energy, periodicity, envelope, relative band levels and flatness."""
    if p.ndim != 2 or p.shape[1] != ac.CHANNELS or not np.isfinite(p).all():
        raise ValueError("Invalid acoustic targets")
    return np.column_stack((p[:, ac.LEVEL], p[:, ac.STRENGTH], p[:, ac.ENV],
                            p[:, ac.BANDS]-p[:, :1], p[:, ac.FLAT])).astype(np.float32)


def controls(out, plan):
    """Project estimates onto the V2 conventions, including band energy conservation."""
    y = np.asarray(out, dtype=np.float64)
    if y.shape != (len(plan.on), OUT) or not np.isfinite(y).all():
        raise ValueError("Expected one finite prediction per planned frame")
    p = np.zeros((len(y), ac.CHANNELS), dtype=np.float64)
    p[:, :2] = y[:, :2]
    p[:, 3:ac.PITCH] = y[:, 2:]
    p[:, ac.LEVEL] = p[:, ac.LEVEL].clip(-2.8, np.log(.5)/5)
    p[~plan.on, ac.LEVEL] = np.log(1.e-6)/5
    env = p[:, ac.ENV]
    env[:] = np.maximum(env-env.max(-1, keepdims=True), -ac.LOG_SPAN/5)
    bands = p[:, ac.BANDS]
    bands[:] = bands.clip(-3., .25)
    bands[:] = bands-np.log(np.exp(bands*10.).sum(-1, keepdims=True))/10.+p[:, :1]
    p[:, ac.FLAT] = p[:, ac.FLAT].clip(0., 1.)
    p[1:, ac.ONSET] = np.maximum(np.diff(bands, axis=0), 0.).mean(-1)
    active = plan.on & (p[:, ac.LEVEL] > ENERGY_FLOOR) & (p[:, ac.STRENGTH] > .02)
    p[:, ac.STRENGTH] = np.where(active, p[:, ac.STRENGTH].clip(0., 1.), 0.)
    p[:, ac.ACTIVE] = active
    p[:, ac.PITCH] = np.where(active, plan.pitch, 0.)
    return p.astype(np.float32)


class TemporalBlock(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.temporal = nn.Conv1d(width, width, 5, padding=2*dilation, dilation=dilation, groups=width)
        self.ff = nn.Sequential(nn.Linear(width, 2*width), nn.GELU(), nn.Dropout(.12),
                                nn.Linear(2*width, width))

    def forward(self, x):
        h = self.temporal(self.norm(x).transpose(1, 2)).transpose(1, 2)
        return x+self.ff(h)


class AcousticModel(nn.Module):
    def __init__(self, width=96, dilations=(1, 2, 4, 8)):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(INPUT, width), nn.GELU())
        self.blocks = nn.Sequential(*(TemporalBlock(width, d) for d in dilations))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                                  nn.Dropout(.08), nn.Linear(width, OUT))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))

SCALE = np.r_[.22, .40, np.full(len(ac.KNOTS), .14),
              np.full(len(ac.EDGES)-1, .17), np.full(4, .18)].astype(np.float32)
STATES = len(INITIALS)+len(NUCLEI)


class AcousticPrior:
    """A training-only population table with an optional temporal correction."""

    def __init__(self, table, model=None, *, device="cpu"):
        self.table = np.asarray(table, dtype=np.float32).copy()
        if self.table.shape != (STATES, OUT) or not np.isfinite(self.table).all():
            raise ValueError("Invalid acoustic template table")
        self.device = torch.device(device)
        self.model = None if model is None else model.eval().to(self.device)

    @torch.inference_mode()
    def predict(self, plan, *, use_model=True):
        y = self.table[plan.state]
        if use_model:
            if self.model is None:
                raise ValueError("No trained acoustic model in this prior")
            x = torch.from_numpy(plan.features).to(self.device)[None]
            y = y+self.model(x)[0].cpu().numpy()*SCALE
        return controls(y, plan)

    @classmethod
    def load(cls, path, device="cpu"):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("format") != FORMAT:
            raise ValueError("Expected trained Japanese score-to-acoustics weights")
        with torch.random.fork_rng(devices=[]):
            model = AcousticModel(**state["config"])
        model.load_state_dict(state["network"])
        return cls(state["table"].numpy(), model, device=device), state["provenance"]

