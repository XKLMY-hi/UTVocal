"""Independent spectral evidence for unvoiced initials.

A vowel match never implies a consonant match. This layer can only change
relative spectra in consonant frames selected by the host.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from . import bank, conditioning, timbre

INITIALS = frozenset("s sh h f hy ts ch k ky p py t ty".split())


@dataclass(frozen=True)
class Selection:
    ids: tuple[str, ...]
    match: str
    spectrum: np.ndarray


class Consonants:
    """Optional, reviewed descriptors indexed by the same stable IDs as the voice."""

    def __init__(self, catalog, descriptors):
        rows = defaultdict(list)
        values = {}
        if (
            not isinstance(catalog, bank.Bank)
            or not isinstance(descriptors, dict)
            or not all(bank._name(k) for k in descriptors)
        ):
            raise ValueError("Expected a voice and a mapping of take IDs to spectra")
        for key, x in sorted(descriptors.items()):
            t = catalog.takes.get(key)
            if t is None or t.syllable[:-1] not in INITIALS:
                raise ValueError("Only reviewed unvoiced initials are supported")
            spectrum = timbre.normalize(x)
            if spectrum.shape != (timbre.DIM,):
                raise ValueError("Expected a single relative spectrum per take")
            spectrum.setflags(write=False)
            values[key] = spectrum
            rows[t.voice, t.syllable[:-1]].append(t)
        self.catalog = catalog
        self._rows = {key: tuple(v) for key, v in rows.items()}
        self.descriptors = MappingProxyType(values)

    def choose(self, request):
        """Return None if the requested evidence is unavailable. Never switch voice or initial."""
        if not isinstance(request, bank.Request):
            raise ValueError("Expected a note request")
        if request.uid is not None:
            self.catalog._select(request)
            x = self.descriptors.get(request.uid)
            if x is None:
                return None
            return Selection((request.uid,), "pinned", x.copy())
        group = self._rows.get((request.voice, request.syllable[:-1]), ())
        if request.layer is not None:
            group = tuple(t for t in group if t.layer == request.layer)
        if not group:
            return None
        match = "initial"
        same = tuple(t for t in group if t.syllable == request.syllable)
        if same:
            match = "syllable"
            group = same
            if request.context is not None:
                specific = tuple(t for t in same if t.context == request.context)
                if specific:
                    match = "context"
                    group = specific
        # Pitch is a soft recorded-register preference. Multiple labels
        # within a file share one vote. The note pitch itself never changes.
        counts = Counter(t.clip for t in group)
        delta = np.array([(t.pitch - request.midi) / 5.0 for t in group])
        cost = 0.5 * delta**2
        w = np.exp(cost.min() - cost) / np.array([counts[t.clip] for t in group])
        ids = tuple(t.uid for t in group)
        x = np.stack([self.descriptors[k] for k in ids])
        return Selection(ids, match, timbre.normalize(np.average(x, axis=0, weights=w)))


def blend(choices, shares):
    """Combine one note's choices. An unsupported voice keeps its own share of the base."""
    row = tuple(choices)
    w = np.asarray(shares, float)
    if (
        not row
        or w.shape != (len(row),)
        or (w < 0.0).any()
        or not np.isfinite(w).all()
        or abs(w.sum() - 1.0) > 1.0e-6
        or any(c is not None and not isinstance(c, Selection) for c in row)
    ):
        raise ValueError("Expected nonnegative voice shares adding to one")
    w = w / w.sum()
    present = [i for i, c in enumerate(row) if c is not None and w[i] > 0.0]
    if not present:
        return None, 0.0
    if len(present) == 1:
        return row[present[0]], float(w[present[0]])
    x = np.stack([row[i].spectrum for i in present])
    keys = tuple(k for i in present for k in row[i].ids)
    return Selection(keys, "blend", bank.mix(x, w[present])), min(1.0, float(w[present].sum()))


def apply(frames, index, unvoiced, choices, *, amount=0.5):
    """Use caller-selected unvoiced consonant frames. No alteration to vowel frames or timing."""
    seq = tuple(choices)
    if not seq or any(c is not None and not isinstance(c, Selection) for c in seq):
        raise ValueError("Expected one optional consonant per note")
    goals = np.stack([c.spectrum if c is not None else np.zeros(timbre.DIM) for c in seq])
    gain = np.broadcast_to(np.asarray(amount, float), (len(seq),))
    if not np.isfinite(gain).all() or (gain < 0.0).any() or (gain > 1.0).any():
        raise ValueError("Invalid consonant amount")
    gain = np.where([c is not None for c in seq], gain, 0.0)
    return conditioning.condition(frames, index, unvoiced, goals, amount=gain, ramp=3)
