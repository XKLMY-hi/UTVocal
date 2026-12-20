"""Review ordinary and special OTO entries before extracting a single feature."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from types import MappingProxyType

from . import bank, events


def interval(samples, rate, offset_ms, cutoff_ms):
    """Convert UTAU timing to a nonempty half-open interval on the recording clock.

    Negative cutoff is length from the offset. Positive cutoff trims the end.
    OTO decimals may be rounded. Accept a nominal overrun only if the endpoint
    maps back to the last boundary, without truncating an extra sample.
    """
    if (
        type(samples) is not int
        or not 0 < samples < 2**53
        or type(rate) is not int
        or not 0 < rate < 2**53
        or any(
            type(v) not in (int, float) or not -(2**53) < v < 2**53 for v in (offset_ms, cutoff_ms)
        )
        or offset_ms < 0
    ):
        raise ValueError("Invalid recording clock or OTO times")
    end_ms = offset_ms - cutoff_ms if cutoff_ms < 0 else samples * 1000.0 / rate - cutoff_ms
    scale = rate / 1000.0
    first = round(offset_ms * scale)
    pos = end_ms * scale
    last = round(pos)
    if not 0 <= first < last <= samples or pos >= samples + 0.5:
        raise ValueError("Empty or out-of-range OTO interval")
    return first, last


@dataclass(frozen=True)
class Entry:
    """One OTO interval. Clip is a host-supplied stable recording identifier."""

    clip: str
    alias: str
    start: int
    stop: int
    consonant: float
    overlap: float
    preutterance: float

    def __post_init__(self):
        if (
            not bank._name(self.clip)
            or not bank._name(self.alias)
            or type(self.start) is not int
            or type(self.stop) is not int
            or not 0 <= self.start < self.stop
        ):
            raise ValueError("Invalid OTO interval or alias")
        for name in ("consonant", "overlap", "preutterance"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Expected finite OTO times in milliseconds")
            object.__setattr__(self, name, float(value))

    @classmethod
    def from_oto(cls, clip, row):
        """Read the host's resolved sample bounds and OTO times in milliseconds."""
        return cls(
            clip,
            row["alias"],
            row["start_sample"],
            row["end_sample"],
            row["consonant_ms"],
            row["overlap_ms"],
            row["preutterance_ms"],
        )

    @property
    def uid(self):
        raw = json.dumps(
            [
                self.clip,
                self.alias,
                self.start,
                self.stop,
                self.consonant,
                self.overlap,
                self.preutterance,
            ],
            ensure_ascii=False,
        )
        return hashlib.sha256(raw.encode("utf8")).hexdigest()


@dataclass(frozen=True)
class Assignment:
    """A reviewed role. The alias text never assigns a role on its own."""

    role: str
    voice: str | None = None
    syllable: str | None = None
    layer: str | None = None
    context: str | None = None
    effort: float | None = None
    variant: str | None = None

    def __post_init__(self):
        if self.role == "voice":
            bank._check(self.syllable, self.voice, self.context, self.layer, 60.0, self.effort)
            if self.variant is not None:
                raise ValueError("Use a take ID to select an ordinary sample")
            return
        if any(x is not None for x in (self.syllable, self.layer, self.context, self.effort)):
            raise ValueError("Only ordinary samples carry vowel information")
        if self.role == "exclude" and self.voice is None and self.variant is None:
            return
        if (
            self.role not in (events.Kind.INHALE.value, events.Kind.TAIL.value)
            or not bank._name(self.voice)
            or not bank._name(self.variant)
        ):
            raise ValueError("Choose a voice and variant for a special sample")


@dataclass(frozen=True)
class Group:
    """Strip literal affixes for a group of ordinary OTO aliases."""

    voice: str
    prefix: str = ""
    suffix: str = ""
    layer: str | None = None
    effort: float | None = None

    def __post_init__(self):
        bank._check("a", self.voice, None, self.layer, 60.0, self.effort)
        for part in (self.prefix, self.suffix):
            if not isinstance(part, str) or len(part) > 256 or not part.isprintable():
                raise ValueError("Expected a literal prefix and suffix")

    def strip(self, alias):
        if not bank._name(alias):
            raise ValueError("Invalid alias")
        if not alias.startswith(self.prefix) or not alias.endswith(self.suffix):
            return None
        i, j = len(self.prefix), len(alias) - len(self.suffix)
        return alias[i:j] if i < j else None


def suggest(alias, groups, parse):
    """Propose one ordinary assignment. Ambiguity requires manual review.

    The host parser returns (syllable, previous vowel) or None. Special
    events can only come from explicit decisions on the review sheet.
    """
    if not bank._name(alias) or not callable(parse):
        raise ValueError("Expected an alias and a phone parser")
    hits = []
    for group in groups:
        if not isinstance(group, Group):
            raise ValueError("Invalid ordinary group")
        text = group.strip(alias)
        if text is None:
            continue
        parts = parse(text)
        if parts is None:
            continue
        syllable, context = parts
        hits.append(Assignment("voice", group.voice, syllable, group.layer, context, group.effort))
    if len(hits) > 1:
        raise ValueError("More than one group matches the same alias")
    return hits[0] if hits else Assignment("exclude")


class Review:
    """A complete, explicit import decision. Stale and ambiguous mappings fail."""

    def __init__(self, entries, assignments):
        records = {}
        for entry in entries:
            if not isinstance(entry, Entry) or entry.uid in records:
                raise ValueError("Expected distinct OTO intervals")
            records[entry.uid] = entry
        if not records or not isinstance(assignments, dict) or records.keys() != assignments.keys():
            raise ValueError("Every entry requires a current decision, including exclusions")
        special = {}
        for key, decision in assignments.items():
            if not isinstance(decision, Assignment):
                raise ValueError("Unconfirmed OTO role")
            if decision.variant is not None:
                tag = (decision.voice, events.Kind(decision.role), decision.variant)
                if tag in special:
                    raise ValueError("Duplicate event variant within one voice and role")
                special[tag] = records[key]
        self.entries = MappingProxyType(records)
        self.assignments = MappingProxyType(assignments.copy())
        self.variants = MappingProxyType(special)
        text = json.dumps(
            {k: asdict(v) for k, v in assignments.items()},
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        self.revision = hashlib.sha256(text.encode("utf8")).hexdigest()

    def extract(self, analyze):
        """Analyze only approved vowel segments. Report unstable segments separately."""
        takes, rejected = [], []
        for key, row in self.entries.items():
            choice = self.assignments[key]
            if choice.role != "voice":
                continue
            result = analyze(row)
            if result is None:
                rejected.append(key)
                continue
            pitch, features = result
            takes.append(
                bank.Take(
                    key,
                    row.clip,
                    choice.voice,
                    choice.syllable,
                    float(pitch),
                    tuple(float(x) for x in features),
                    choice.layer,
                    choice.context,
                    choice.effort,
                )
            )
        return bank.Bank(takes), tuple(rejected)

    def special(self, voice, event):
        """Only an explicit event can request a variant. None means the built-in sound."""
        if not isinstance(event, events.Breath):
            raise ValueError("Expected an explicit event")
        if event.variant is None:
            return None
        key = (voice, event.kind, event.variant)
        if key not in self.variants:
            raise ValueError("Missing or incompatible special sample")
        return self.variants[key]
