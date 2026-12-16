"""Smooth pitch transitions evaluated from a written score alone.

Each connection predicts a local correction in semitones to the same
glide baseline. No absolute note number or acoustic measurement reaches
the shape coefficients. The optional style coefficient interpolates two
learned timing tendencies. It never changes a score's key.
"""
from dataclasses import dataclass
import json

import numpy as np

from .. import tuning
from ..dsp import HOP, SR
from ..score import pitch_plan


FORMAT = "utvocal.joint.intonation.v1"
CENTERS = np.asarray([-170., -105., -65., -38., -18., 0., 20., 44., 75., 130., 215.])
WIDTHS = np.asarray([57., 36., 23., 16., 12., 12., 14., 20., 27., 45., 73.])
TERMS = 22
CHANNELS = 1+TERMS*len(CENTERS)


def changes(units):
    """Local event descriptors. Both edges at a gap belong to separate runs."""
    start = np.asarray([r.note.start for r in units])
    end = np.asarray([r.note.end for r in units])
    midi = np.asarray([r.note.midi for r in units], dtype=float)
    if (not len(start) or start[0] < 0 or (end <= start).any() or (end[:-1] > start[1:]).any()
            or not np.isfinite(midi).all() or (midi < 0.).any() or (midi > 127.).any()):
        raise ValueError("Expected ordered, monophonic MIDI notes")
    c = np.asarray([tuning.onset_class(u.note.lyric) for u in units])
    length = np.log(np.clip((end-start)/(.35*SR), .25, 4.))
    gaps = np.flatnonzero(end[:-1] != start[1:])+1
    for group in np.split(np.arange(len(start)), gaps):
        first, last = int(group[0]), int(group[-1])
        events = []
        for i in range(first, last+2):
            attack, release = i == first, i > last
            event = np.zeros(TERMS)
            if attack or release:
                event[0 if attack else 1] = 1.
                event[2 if attack else 3] = length[first if attack else last]*.5
            else:
                d = np.clip((midi[i]-midi[i-1])/4., -3., 3.)
                main = (1., d, abs(d), np.tanh(2.*d))
                event[4:8] = main
                for j in range(4):
                    if c[i] == j:
                        event[8+2*j:10+2*j] = (.7, d*.7)
                before = np.clip((midi[i-1]-midi[max(first, i-2)])/4., -2., 2.)
                after = np.clip((midi[min(last, i+1)]-midi[i])/4., -2., 2.)
                event[16:] = np.asarray((length[i-1], length[i], d*length[i-1],
                                         d*length[i], before, after))*.45
            events.append((end[last] if release else start[i], event))
        yield start[first], end[last], events


def design(units, samples, lead):
    """Evaluate continuous changes at host frame centers, with independent rests."""
    if samples <= 0 or lead < 0:
        raise ValueError("Invalid pitch clock")
    t = (np.arange((samples+lead+HOP-1)//HOP)+.5)*HOP-lead
    out = np.zeros((len(t), CHANNELS), np.float32)
    for first, stop, events in changes(units):
        a, b = t.searchsorted([first, stop])
        out[a:b, 0] = 1.
        for tick, event in events:
            u, v = t.searchsorted([tick-.45*SR, tick+.60*SR])
            i, j = max(a, u), min(b, v)
            if i >= j:
                continue
            dt = (t[i:j, None]-tick)*(1000./SR)
            r = np.exp(-.5*((dt-CENTERS)/WIDTHS)**2)
            out[i:j, 1:] += (r[:, :, None]*event).reshape(j-i, -1)
    return out


def coefficient(x):
    if (isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating))
            or not 0. <= x <= 1.):
        raise ValueError("Choose a transition style between zero and one")
    return float(x)


@dataclass(frozen=True)
class Model:
    weights: np.ndarray
    proof: dict

    def __post_init__(self):
        w = np.asarray(self.weights)
        if (w.shape != (2, CHANNELS) or w.dtype.kind not in "fi" or not np.isfinite(w).all()
                or abs(w).max() > 20 or not isinstance(self.proof, dict)):
            raise ValueError("Invalid transition coefficients")
        value = np.array(w, dtype=np.float32, copy=True)
        value.setflags(write=False)
        object.__setattr__(self, "weights", value)

    def predict(self, units, samples, lead, *, style=.5):
        amount = coefficient(style)
        x = design(units, samples, lead)
        w = self.weights[0]*(1.-amount)+self.weights[1]*amount
        base = pitch_plan(units, samples, lead, vibrato=False)
        return tuning.apply_correction(base, (x@w)*100., x[:, 0] > 0.)

    def save(self, file):
        file.parent.mkdir(parents=True, exist_ok=True)
        with file.open("x", encoding="utf8") as target:
            json.dump(dict(format=FORMAT, rate=SR, hop=HOP, weights=self.weights.tolist(), proof=self.proof),
                      target, allow_nan=False, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, file):
        if file.stat().st_size > 1 << 20:
            raise ValueError("Oversize intonation model")
        data = json.loads(file.read_text(encoding="utf-8-sig"))
        if (not isinstance(data, dict) or data.get("format") != FORMAT or data.get("rate") != SR
                or data.get("hop") != HOP):
            raise ValueError("Expected an intonation model for this frame clock")
        return cls(np.asarray(data.get("weights")), data.get("proof"))


def infer(tendencies):
    """Estimate one bounded coordinate from independent song fragments.

    Each fragment contains observed pitch and the two predicted endpoint
    curves on the same, already verified clock. Never infer an additive key
    or change the underlying regression. Huber weighting and a weak prior
    suppress outliers and collapse short or uninformative examples to 0.5.
    """
    points = []
    for y, low, high in tendencies:
        y, low, high = (np.asarray(z, dtype=float) for z in (y, low, high))
        if (y.ndim != 1 or y.shape != low.shape or y.shape != high.shape
                or not np.isfinite([y, low, high]).all()):
            raise ValueError("Use paired, finite pitch measurements")
        shift = high-low
        residual = y-.5*(low+high)
        # Require useful disagreement and reject deviations of 700 cents
        # or more from the midpoint. Do not transpose mislabeled takes.
        ok = (abs(shift) >= 10.) & (abs(residual) < 700.)
        points.extend(zip(shift[ok], residual[ok], strict=True))
    if not points:
        return .5
    slope, target = np.asarray(points).T
    value = 0.
    for _ in range(10):
        w = 1./np.maximum(1., abs(target-slope*value)/40.)
        value = np.clip((slope*w)@target/((slope*w)@slope+20.*40.**2), -.5, .5)
    return float(value+.5)
