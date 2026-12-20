"""Two independent editor passes. Changing a take cannot rerun the pitch expert."""

import hashlib
import json
from dataclasses import dataclass, replace

import numpy as np

from . import calibration, completion, diction, effort, performer, style, timbre
from .bank import MissingVowel, mix


@dataclass(frozen=True)
class Proposal:
    score_id: str
    marks: np.ndarray
    lead: int
    performance: performer.Performance

    def edited(self, pitch, lock):
        """Apply absolute, score-aligned user edits to a new proposal."""
        curve = self.performance.edit(pitch, lock)
        return replace(self, performance=replace(self.performance, pitch=curve))


class Expert:
    """Infer note timing, pitch and level from notation before choosing a voice."""

    def __init__(self, planner, timing, sustain=None):
        self.planner = planner
        self.timing = timing
        self.sustain = sustain

    def propose(self, notes, samples, *, example=None, **controls):
        seq = tuple(notes)
        marks = diction.predict(self.timing, seq)
        events = [(n.start, n.end, n.midi, n.onset) for n in seq]
        lead = max(0, -int(marks[0, 0]))
        grid = performer.clock(events, samples, lead)
        if isinstance(example, style.Holds):
            controls = {**example.options(), **controls}
        elif example is not None:
            if self.sustain is None:
                raise ValueError("No example interpreter configured")
            controls = {**style.options(self.sustain, example), **controls}
        controls.setdefault("density", 0.5)
        path = performer.perform(self.planner, grid, **controls)
        key = [samples, [(n.start, n.end, n.midi, n.initial, n.nucleus) for n in seq]]
        digest = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()
        return Proposal(digest, marks, lead, path)


class Voice:
    """Import-time calibration with optional separate weak/strong response.

    A host may prepare multiple voices for one identity. Each returned row
    remains addressable by its take IDs for diagnostics and manual overrides.
    """

    def __init__(self, bank, field, name, response=None, completer=None):
        self.bank = bank
        self.name = name
        self.field = field
        self.response = response
        self.completer = completer
        self.trust = calibration.calibrate(bank, field, name)

    def predict(self, requests):
        req = tuple(requests)
        if self.completer is None:
            return self._observed(req)
        if not req or any(r.voice != self.name for r in req):
            raise ValueError("Expected requests for this voice")
        direct = []
        result = [None] * len(req)
        for i, r in enumerate(req):
            try:
                self.bank._select(r)
            except MissingVowel:
                result[i] = completion.complete(self.completer, self.bank, self.field, r)
            else:
                direct.append(i)
        if direct:
            values, rows = self._observed(tuple(req[i] for i in direct))
            for i, y, ev in zip(direct, values, rows, strict=True):
                result[i] = (y, ev)
        y, rows = zip(*result, strict=True)
        return np.stack(y), rows

    def _observed(self, req):
        if self.response is None:
            return calibration.predict(self.bank, self.field, req, self.trust)
        # A single observed strength defines a real anchor. With unknown metadata
        # use the neutral projection, while keeping the uncertainty flag visible.
        base, changed, desired = list(req), [], {}
        for i, r in enumerate(req):
            sources = self.bank._select(r)[0]
            levels = {s.effort for s in sources}
            if len(levels) != 1:
                continue
            source = next(iter(levels))
            level = 0.0 if source is None else source
            if level == r.effort:
                continue
            base[i] = replace(r, effort=level)
            changed.append(i)
            desired[i] = self.bank.resolve(r)
        values, rows = calibration.predict(self.bank, self.field, base, self.trust)
        if changed:
            x = np.stack([rows[i].features for i in changed])
            left = [base[i].effort for i in changed]
            right = [req[i].effort for i in changed]
            values[changed] = effort.shift(self.response, x, values[changed], left, right)
        return values, tuple(desired.get(i, r) for i, r in enumerate(rows))


def interpolate(a, b, amount):
    """Blend two synchronized note lanes without touching their pitch plan."""
    x, y = np.asarray(a), np.asarray(b)
    if x.shape != y.shape or x.ndim != 2 or x.shape[-1] != timbre.DIM:
        raise ValueError("Expected paired note targets")
    u = np.broadcast_to(np.asarray(amount, float), (len(x),))
    return mix(np.stack((x, y), 1), np.column_stack((1.0 - u, u)))
