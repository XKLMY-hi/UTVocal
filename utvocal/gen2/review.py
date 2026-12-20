"""Review ordinary and special OTO entries before extracting a single feature."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from types import MappingProxyType

from . import bank, events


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
