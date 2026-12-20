"""Two independent editor passes. Changing a take cannot rerun the pitch expert."""

import hashlib
import json
from dataclasses import dataclass, replace

import numpy as np

from . import (
    calibration,
    completion,
    diction,
    effort,
    inflection,
    levels,
    performer,
    style,
    timbre,
)
from .bank import MissingVowel, mix


def retime(notes, marks, edits):
    """Apply explicit consonant durations and vowel landings before computing lead.

    Each edit names a zero-based note. landing_ms is relative to its written
    start. width_ms is the consonant duration. Unspecified values are kept.
    Never shorten another note or silently clip an out-of-range request.
    """
    seq = tuple(notes)
    raw = np.asarray(marks)
    if (
        not seq
        or any(not isinstance(n, diction.Syllable) for n in seq)
        or raw.shape != (len(seq), 2)
        or not np.issubdtype(raw.dtype, np.signedinteger)
        or not isinstance(edits, (list, tuple))
    ):
        raise ValueError("Expected syllables, integer marks and a list of timing edits")
    scale = performer.SR / 1000
    start = np.array([n.start for n in seq], dtype=np.int64)
    out = raw.astype(np.int64, copy=True)
    if not np.array_equal(diction.project(seq, (out.astype(float) - start[:, None]) / scale), out):
        raise ValueError("Invalid initial articulation marks")
    seen = set()
    for edit in edits:
        if (
            not isinstance(edit, dict)
            or set(edit) - {"note", "landing_ms", "width_ms"}
            or len(edit) < 2
            or type(edit.get("note")) is not int
            or not 0 <= edit["note"] < len(seq)
            or edit["note"] in seen
        ):
            raise ValueError("Name each edited note once and specify one or both timings")
        i = edit["note"]
        seen.add(i)
        for k in ("landing_ms", "width_ms"):
            if k in edit:
                value = edit[k]
                if (
                    type(value) not in (float, int)
                    or not (-220.0 if k == "landing_ms" else 0.0) <= value <= 240.0
                ):
                    raise ValueError("Invalid timing in milliseconds")
        onset, vowel = out[i]
        width = vowel - onset
        if "width_ms" in edit:
            width = round(edit["width_ms"] * scale)
            if not seq[i].initial and edit["width_ms"] != 0.0:
                raise ValueError("A plain vowel cannot acquire a consonant")
        if "landing_ms" in edit:
            vowel = start[i] + round(edit["landing_ms"] * scale)
        out[i] = (vowel - width, vowel)
    if not np.array_equal(diction.project(seq, (out - start[:, None]) / scale), out):
        raise ValueError("Requested timing conflicts with the available note span")
    return out


@dataclass(frozen=True)
class Proposal:
    score_id: str
    marks: np.ndarray
    lead: int
    performance: performer.Performance
    syllable_db: np.ndarray | None = None

    def accent(self, note, *, gain=0.0, slope=0.0):
        """Edit one five-point level target after planning, independently of pitch."""
        if self.syllable_db is None:
            raise ValueError("No note accents were requested")
        return replace(
            self, syllable_db=levels.edit(self.syllable_db, note, gain=gain, slope=slope)
        )

    def edited(self, pitch, lock):
        """Apply absolute, score-aligned user edits to a new proposal."""
        curve = self.performance.edit(pitch, lock)
        return replace(self, performance=replace(self.performance, pitch=curve))


class Expert:
    """Infer note timing, pitch and level from notation before choosing a voice."""

    def __init__(self, planner, timing, sustain=None, *, accents=None):
        self.planner = planner
        self.timing = timing
        self.sustain = sustain
        self.accents = accents

    def propose(self, notes, samples, *, example=None, shape=None, timing_edits=(), **controls):
        seq = tuple(notes)
        marks = diction.predict(self.timing, seq)
        if not isinstance(timing_edits, (list, tuple)) or timing_edits:
            marks = retime(seq, marks, timing_edits)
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
        if shape is not None:
            path = inflection.apply(path, grid, shape)
        key = [samples, [(n.start, n.end, n.midi, n.initial, n.nucleus) for n in seq]]
        digest = hashlib.sha256(json.dumps(key, separators=(",", ":")).encode()).hexdigest()
        target = None if self.accents is None else self.accents.predict(seq, marks)
        return Proposal(digest, marks, lead, path, target)

    def observe(self, notes, samples, at, cents):
        """Read an optional aligned demonstration on its own score clock.

        The returned summaries contain no absolute key, note times or recording.
        Accumulate the two independently across several examples if desired.
        """
        seq = tuple(notes)
        demo = self.propose(seq, samples, density=0.0)
        events = np.array([(n.start, n.end, n.midi) for n in seq], dtype=np.int64)
        holds = style.demonstration(events[:, :2], at, cents)
        bends = inflection.observe(events, at, cents, demo.performance.center, lead=demo.lead)
        return holds, bends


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

    def layers(self, requests):
        """Return onset and sustained-vowel targets with separate evidence IDs.

        A context match can describe articulation well but be an outlier in
        sustained color. With unlabelled effort, pool the same vowel at the
        written register and use only the *change* predicted for an effort edit.
        Keep an explicit source or layer intact. Evidence with known effort and
        inferred vowels retain the direct model path.
        """
        req = tuple(requests)
        y, evidence = self.predict(req)
        attacks = y.copy()
        nuclei = y.copy()
        rows = list(evidence)
        changed = []
        for i, (r, e) in enumerate(zip(req, evidence, strict=True)):
            if (
                r.uid is not None
                or r.layer is not None
                or not e.unknown_effort
                or e.match == "inferred_vowel"
            ):
                continue
            pool = self.bank.resolve(r, whole_vowel=True)
            if any(self.bank.takes[k].effort is not None for k in pool.ids):
                continue
            attacks[i] = timbre.normalize(e.features[: timbre.DIM])
            nuclei[i] = timbre.normalize(pool.features[: timbre.DIM])
            rows[i] = replace(e, nucleus_ids=pool.ids)
            if r.effort != 0.0:
                changed.append(i)
        if changed:
            neutral, _ = self.predict([replace(req[i], effort=0.0) for i in changed])
            displacement = y[changed] - neutral
            attacks[changed] = timbre.normalize(attacks[changed] + displacement)
            nuclei[changed] = timbre.normalize(nuclei[changed] + displacement)
        return attacks, nuclei, tuple(rows)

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
