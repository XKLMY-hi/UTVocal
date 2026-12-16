"""Reference-only calibration for large shifts in the vowel spectrum.

The standard Gaussian prior represents only small shifts around its mean.
Here a shared Japanese template can move in frequency before measuring the
residual. Reproject the result onto the original pitch-independent code.
The prior and its templates are only needed when importing a bank.
"""

from dataclasses import dataclass
import json

import numpy as np

from .. import vowel_profile as vp
from ..bank_timbre import Reference
from ..timbre import centered
from . import tract as tr
from .profile import Profile


FORMAT = "utvocal.joint.atlas.v1"
LOW, HIGH = 36, 84
GRID = np.arange(LOW, HIGH+1)
CANONICAL = np.arange(54, 76, 3)


@dataclass(frozen=True)
class Atlas:
    shapes: np.ndarray
    proof: dict

    def __post_init__(self):
        x = tr.validate(self.shapes, (len(GRID), tr.K, tr.N)).copy()
        if not isinstance(self.proof, dict) or abs(x).max() > 4. or abs(x.mean(-1)).max() > 1.e-5:
            raise ValueError("Expected centered template measurements")
        x.setflags(write=False)
        object.__setattr__(self, "shapes", x)

    @classmethod
    def from_voice(cls, voice):
        curves = np.asarray([[vp.prototype(voice, int(n), v) for v in tr.VOWELS] for n in GRID])
        return cls(curves, dict(sources=list(voice.models), timing=voice.proof["timing"],
                                tuner=voice.proof["tuner"]))

    @classmethod
    def from_field(cls, field, fingerprint):
        return cls(field.predict(GRID[:, None], np.arange(tr.K)), dict(field=fingerprint))

    def save(self, path):
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("x", encoding="utf8") as f:
            json.dump(dict(format=FORMAT, proof=self.proof, shapes=self.shapes.tolist()),
                      f, allow_nan=False, indent=2)

    @classmethod
    def load(cls, path):
        if path.stat().st_size > 2**20:
            raise ValueError("Oversize vowel templates")
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            raise ValueError("Expected shared vowel templates")
        return cls(data.get("shapes"), data.get("proof"))

    def read(self, midi, vowel):
        pitch = tr.checked(midi)
        table = tr.weights(GRID, pitch)
        return np.einsum("...m,...mn->...n", table, self.shapes.transpose(1, 0, 2)[vowel])


def observations(refs):
    """Aggregate repeated measurements before scoring. Never use query pitches."""
    groups = {}
    known = set()
    for r in refs:
        if not isinstance(r, Reference) or r.source in known:
            raise ValueError("Expected distinct independent references")
        known.add(r.source)
        key = tr.VOWELS.index(r.vowel), int(np.floor(r.midi/3.+.5))
        groups.setdefault(key, []).append(r)
    if not groups:
        raise ValueError("No reliable vowel evidence")
    notes, indices, data = [], [], []
    for (i, _), rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda r:r.source)
        notes.append(np.mean([r.midi for r in rows]))
        indices.append(i)
        data.append(np.mean([r.envelope for r in rows], axis=0))
    return np.asarray(notes), np.asarray(indices), centered(data)


def estimate(measured, prototype, *, contrasts=False):
    """Search stretch and contrast with equal weight for each supplied cell."""
    if measured.shape != prototype.shape or len(measured.shape) != 2 or measured.shape[-1] != tr.N:
        raise ValueError("Expected paired spectral measurements")
    if not len(measured):
        raise ValueError("No observations")
    x, y = centered(prototype), centered(measured)
    if contrasts:
        x, y = x-x.mean(0), y-y.mean(0)
    candidates = vp.warp(x, vp.GRID)
    cross = np.mean(candidates*y[:, None], axis=(0, 2))
    square = np.mean(candidates**2, axis=(0, 2))
    gains = ((cross+vp.PRIOR)/(square+vp.PRIOR)).clip(.5, 2.5)
    error = np.mean(abs(y[:, None]-candidates*gains[None, :, None]), axis=(0, 2))
    winner = np.argmin(error+.025*abs(np.log2(vp.GRID)))
    return float(vp.GRID[winner]), float(gains[winner])


class Estimator:
    """Compute a 5 x 32 offset from a nonlinear template, then update on observations."""

    def __init__(self, field, atlas, *, regularization=.25, contrasts=False):
        if (not isinstance(atlas, Atlas) or not isinstance(field, tr.Field)
                or not .01 <= regularization <= 8. or type(contrasts) is not bool):
            raise ValueError("Invalid calibration prior")
        self.field = field
        self.atlas = atlas
        self.contrasts = contrasts
        self.regularization = regularization
        # Solve the least-squares projection at the same canonical pitch
        # points for every singer, regardless of their available references.
        b = tr.operator(CANONICAL, harmonic=field.harmonic).reshape(-1, tr.N)
        self.project = np.linalg.solve(b.T@b+.08*np.eye(tr.N), b.T)
        self.base = field.predict(CANONICAL[:, None], np.arange(tr.K))
        self.proto = atlas.shapes[CANONICAL-LOW]

    def prior(self, scale, gain):
        expected = gain*vp.warp(self.proto, scale)
        correction = (expected-self.base).transpose(1, 0, 2).reshape(tr.K, -1)
        return tr.zero_gain(correction@self.project.T)

    def infer(self, note, index, observed):
        if len(np.unique(index)) < 2:
            raise ValueError("Need multiple vowel categories to estimate a common spectral shift")
        proto = self.atlas.read(note, index)
        scale, gain = estimate(observed, proto, contrasts=self.contrasts)
        initial = self.prior(scale, gain)
        op = tr.operator(note, harmonic=self.field.harmonic)
        # Subtract the projected prior before the normal update. Only the
        # reference vowel and pitch cells can contribute observations.
        residual = observed-np.einsum("nij,nj->ni", op, initial[index])
        weight = np.full(len(note), 1./self.regularization)
        ev = self.field.collect(note, index, residual, weight=weight)
        return tr.zero_gain(initial+self.field.solve(ev)), scale, gain

    def fit(self, refs, field_sha):
        note, index, target = observations(refs)
        code, _, _ = self.infer(note, index, target)
        return Profile(field_sha, tuple(map(int, np.bincount(index, minlength=tr.K))), code)

    def choose(self, refs, field_sha):
        """Compare the two priors only on the available vowels, held out in turn."""
        note, index, target = observations(refs)
        labels = np.unique(index)
        estimates = []
        for v in labels if len(labels) >= 3 else ():
            keep = index != v
            p, i, y = note[keep], index[keep], target[keep]
            plain = self.field.solve(self.field.collect(p, i, y))
            moved, _, _ = self.infer(p, i, y)

            def error(code):
                x = self.field.predict(note[~keep], index[~keep], code)
                return float(abs(x-target[~keep]).mean()*tr.DB)

            estimates.append((error(plain), error(moved)))
        scaled = False
        if estimates:
            benefit = np.asarray([a-b for a, b in estimates])
            scaled = bool(benefit.mean() > benefit.std(ddof=1)/np.sqrt(len(benefit)))
        if scaled:
            code, scale, gain = self.infer(note, index, target)
        else:
            code = self.field.solve(self.field.collect(note, index, target))
            scale = gain = 1.
        decision = dict(scaled=scaled, scale=scale, gain=gain, withheld_db=estimates)
        coverage = tuple(map(int, np.bincount(index, minlength=tr.K)))
        return Profile(field_sha, coverage, code), decision
