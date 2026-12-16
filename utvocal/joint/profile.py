"""A small private vowel profile for score synthesis with a frozen shared prior."""
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import re

import numpy as np

from .. import bank_timbre as bt
from ..provenance import sha256
from . import tract as tr


FORMAT = "utvocal.joint.profile.v1"


@dataclass(frozen=True)
class Profile:
    field: str
    coverage: tuple
    code: np.ndarray

    def __post_init__(self):
        code = np.asarray(self.code)
        if (not isinstance(self.field, str) or not re.fullmatch("[0-9a-f]{64}", self.field)
                or not isinstance(self.coverage, tuple) or len(self.coverage) != tr.K
                or any(type(n) is not int or n < 0 for n in self.coverage) or not sum(self.coverage)
                or code.dtype.kind not in "if" or code.shape != (tr.K, tr.N) or not np.isfinite(code).all()
                or abs(code).max() > 8. or abs(code.mean(-1)).max() > 1.e-5):
            raise ValueError("Invalid private vowel code, coverage or vowel field fingerprint")
        data = np.array(code, dtype=np.float32, copy=True)
        data.setflags(write=False)
        object.__setattr__(self, "code", data)

    @classmethod
    def fit(cls, field, fingerprint, refs):
        """Give one vote to each register and vowel, even for repeated recordings."""
        groups = defaultdict(list)
        seen = set()
        refs = tuple(refs)
        if any(not isinstance(r, bt.Reference) for r in refs):
            raise ValueError("Expected measured vowel references")
        for r in sorted(refs, key=lambda row:row.source):
            if r.source in seen:
                raise ValueError("Use distinct independent vowel recordings")
            seen.add(r.source)
            key = tr.VOWELS.index(r.vowel), int(np.floor(r.midi/3.+.5))
            groups[key].append(r)
        if not groups:
            raise ValueError("No stable pitched vowel reference. Keep unpitched material in material mode")
        notes, vowels, shapes = [], [], []
        for (v, _), sample in sorted(groups.items()):
            notes.append(float(np.mean([row.midi for row in sample])))
            vowels.append(v)
            shapes.append(np.mean([row.envelope for row in sample], axis=0))
        evidence = field.collect(notes, vowels, shapes)
        return cls(fingerprint, tuple(map(int, evidence.count)), field.solve(evidence))

    def bank(self, voice):
        if voice.proof.get("field") != self.field:
            raise ValueError("Profile and voice must use the same vowel field")
        return voice.prior.projection.bank(self.code)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf8") as f:
            # No paths, aliases, audio, recording hashes or pitch trajectories.
            json.dump(dict(format=FORMAT, field=self.field, vowels=tr.VOWELS,
                           coverage=self.coverage, code=self.code.tolist()), f, indent=2, allow_nan=False)

    @classmethod
    def load(cls, path: Path):
        v = json.loads(path.read_text(encoding="utf-8-sig"))
        if (not isinstance(v, dict) or v.get("format") != FORMAT or v.get("vowels") != tr.VOWELS
                or not isinstance(v.get("coverage"), list) or not isinstance(v.get("code"), list)):
            raise ValueError("Use a joint profile with this voice")
        return cls(v.get("field"), tuple(v["coverage"]), np.asarray(v["code"]))


def collect(bank, report, field, *, note=None, suffix="", layers=None, vowels=tr.VOWELS):
    """Read only explicitly requested pitch layers. Return all omissions."""
    if layers is not None:
        if (note or suffix or not layers or len(set(layers)) != len(layers)
                or any(not isinstance(x, str) for x in layers)):
            raise ValueError("Use a distinct list of named layers, or one mapped note or suffix")
    elif note and suffix:
        raise ValueError("Use a mapped note or exact suffix")
    else:
        layers = [suffix]
    observations, diagnostics = [], []
    for layer in layers:
        refs, skipped = bt.collect(bank, report, note=note, suffix=layer, vowels=vowels)
        observations.extend(refs)
        diagnostics.append(dict(layer=note or layer, found="".join(r.vowel for r in refs), skipped=skipped))
    if not observations:
        raise ValueError(f"No stable pitched vowels found: {diagnostics}")
    model, _ = tr.Field.load(field)
    value = Profile.fit(model, sha256(field), observations)
    return value, diagnostics
