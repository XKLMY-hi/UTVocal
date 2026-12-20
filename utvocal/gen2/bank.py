"""Stable voice, register, syllable and take selection on the written score."""

import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from types import MappingProxyType

import numpy as np

from . import timbre

FORMAT = "utvocal.gen2.bank.v1"
EFFORT = MappingProxyType({"Low": -1.0, "Medium": 0.0, "High": 1.0})


class MissingVowel(ValueError):
    """An automatic vowel request has no direct evidence in the selected layer."""


def _name(text):
    return (
        isinstance(text, str)
        and text.strip() == text
        and 0 < len(text) <= 256
        and text.isprintable()
    )


def _number(value, low, high):
    return type(value) in (float, int) and math.isfinite(value) and low <= value <= high


def _check(syllable, voice, context, layer, pitch, effort):
    if (
        not _name(syllable)
        or syllable[-1] not in timbre.VOWELS
        or not _name(voice)
        or (context is not None and context not in (*timbre.VOWELS, "n", "-"))
        or (layer is not None and not _name(layer))
        or not _number(pitch, 0, 127)
        or (effort is not None and not _number(effort, -1, 1))
    ):
        raise ValueError("Invalid syllable, voice, context, layer, pitch or effort")


@dataclass(frozen=True)
class Take:
    """One reviewed ordinary vowel segment. Multiple entries may share a clip.

    uid and clip are stable opaque IDs. layer is the mapped register name,
    pitch the measured MIDI value. None marks an unconfirmed source effort.
    """

    uid: str
    clip: str
    voice: str
    syllable: str
    pitch: float
    spectrum: tuple[float, ...]
    layer: str | None = None
    context: str | None = None
    effort: float | None = None

    def __post_init__(self):
        _check(self.syllable, self.voice, self.context, self.layer, self.pitch, self.effort)
        if not _name(self.uid) or not _name(self.clip):
            raise ValueError("Missing stable identity")
        if (
            not isinstance(self.spectrum, (list, tuple))
            or len(self.spectrum) != timbre.DIM
            or not all(_number(x, -16.0, 16.0) for x in self.spectrum)
        ):
            raise ValueError("Invalid spectral evidence")
        object.__setattr__(self, "spectrum", tuple(self.spectrum))


@dataclass(frozen=True)
class Request:
    """Choose once per written note. Continuous pitch edits are deliberately absent."""

    voice: str
    syllable: str
    midi: float
    effort: float = 0.0
    context: str | None = None
    layer: str | None = None
    uid: str | None = None

    def __post_init__(self):
        _check(self.syllable, self.voice, self.context, self.layer, self.midi, self.effort)
        if self.effort is None or (self.uid is not None and not _name(self.uid)):
            raise ValueError("Invalid source or target level")


@dataclass(frozen=True)
class Evidence:
    ids: tuple[str, ...]
    match: str
    unknown_effort: bool
    inferred_effort: bool
    outside_register: bool
    features: np.ndarray
    nucleus_ids: tuple[str, ...] = ()


class Bank:
    """One identity with author-defined voice groups. No cross-group fallback."""

    def __init__(self, takes):
        table = {}
        by_vowel = defaultdict(list)
        for take in takes:
            if not isinstance(take, Take) or take.uid in table:
                raise ValueError("Expected unique takes")
            table[take.uid] = take
            by_vowel[take.voice, take.syllable[-1]].append(take)
        if not table:
            raise ValueError("Empty bank")
        self.takes = MappingProxyType(table)
        self._index = {k: tuple(sorted(rows, key=lambda t: t.uid)) for k, rows in by_vowel.items()}
        self.revision = hashlib.sha256(self.dumps().encode("utf8")).hexdigest()

    def dumps(self):
        return json.dumps(
            dict(format=FORMAT, takes=[asdict(self.takes[k]) for k in sorted(self.takes)]),
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        )

    @classmethod
    def loads(cls, text):
        doc = json.loads(text)
        if (
            not isinstance(doc, dict)
            or set(doc) != {"format", "takes"}
            or doc["format"] != FORMAT
            or not isinstance(doc["takes"], list)
        ):
            raise ValueError("Unrecognized voice profile")
        try:
            return cls(Take(**row) for row in doc["takes"])
        except TypeError as exc:
            raise ValueError("Malformed take") from exc

    def _select(self, request, *, whole_vowel=False):
        if not isinstance(request, Request):
            raise ValueError("Expected a note request")
        vowel = request.syllable[-1]
        if request.uid is not None:
            take = self.takes.get(request.uid)
            if (
                take is None
                or take.voice != request.voice
                or take.syllable != request.syllable
                or (request.layer is not None and request.layer != take.layer)
            ):
                raise ValueError("Pinned take is missing or incompatible with the request")
            return (take,), "pinned"
        rows = self._index.get((request.voice, vowel), ())
        if request.layer is not None:
            rows = tuple(t for t in rows if t.layer == request.layer)
        if not rows:
            raise MissingVowel("No compatible vowel in the requested voice or register")
        if whole_vowel:
            return rows, "vowel"
        same = tuple(t for t in rows if t.syllable == request.syllable)
        if not same:
            return rows, "vowel"
        if request.context is not None:
            matched = tuple(t for t in same if t.context == request.context)
            if matched:
                return matched, "context"
        return same, "syllable"

    def resolve(self, request, *, whole_vowel=False):
        rows, match = self._select(request, whole_vowel=whole_vowel)
        counts = Counter(t.clip for t in rows)
        notes = [t.pitch for t in rows]
        efforts = [t.effort for t in rows]
        # Unknown evidence stays explicitly unlabelled. The numeric projection
        # uses the neutral point and never estimates source effort from pitch.
        z = timbre.describe(
            notes,
            [e if e is not None else 0.0 for e in efforts],
            timbre.normalize([t.spectrum for t in rows]),
            timbre.VOWELS.index(request.syllable[-1]),
            [request.midi],
            [request.effort],
            votes=[1.0 / counts[t.clip] for t in rows],
        )
        return Evidence(
            tuple(t.uid for t in rows),
            match,
            None in efforts,
            request.effort not in efforts,
            not min(notes) <= request.midi <= max(notes),
            z[0],
        )

    def predict(self, field, requests):
        """Resolve and batch independent note requests in score order."""
        rows = tuple(map(self.resolve, requests))
        if not rows:
            raise ValueError("Empty note list")
        return timbre.predict(field, np.stack([r.features for r in rows])), rows


def mix(spectra, shares):
    """Interpolate timbres with explicit relative shares and preserve total power."""
    v = np.asarray(spectra, float)
    w = np.asarray(shares, float)
    if (
        v.ndim < 2
        or v.shape[-1] != timbre.DIM
        or w.shape != v.shape[:-1]
        or not np.isfinite(w).all()
        or (w < 0.0).any()
        or (w.sum(-1) <= 0.0).any()
        or not np.isfinite(w.sum(-1)).all()
    ):
        raise ValueError("Expected one finite nonnegative share per spectral target")
    return timbre.normalize(
        (timbre.normalize(v) * (w / w.sum(-1, keepdims=True))[..., None]).sum(-2)
    )
