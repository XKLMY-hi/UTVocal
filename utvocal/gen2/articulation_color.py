"""Optional color of attacks and connected vowels, compiled on the enrollment side.

This layer carries no OTO fields, timing, pitch or per-take addresses into the
synthesizer. Anonymous clips can use the same code with zero articulation terms.
"""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np

from . import timbre, voiceprint

# Group only acoustically related sounds. No unrelated vowel fallback.
CLASSES = (
    ("s", "sh"),
    ("h", "hy", "f"),
    ("ts", "ch"),
    ("k", "ky"),
    ("p", "py", "t", "ty"),
)
ONSET = {v: i for i, group in enumerate(CLASSES) for v in group}
CONTEXT = ("-", *timbre.VOWELS, "n")
N = len(CLASSES)
ROWS = N + len(CONTEXT)
SHAPE = (ROWS, timbre.DIM)
MAGIC = b"UTVA\x02\x01"
SIZE = len(MAGIC) + voiceprint.SIZE + 4 * ROWS * timbre.DIM + 32


@dataclass(frozen=True, eq=False)
class Color:
    voice: voiceprint.Voiceprint
    articulation: np.ndarray

    def __post_init__(self):
        a = np.asarray(self.articulation)
        if (
            not isinstance(self.voice, voiceprint.Voiceprint)
            or a.shape != SHAPE
            or a.dtype.kind not in "fiu"
            or not (np.abs(a.astype(float)) <= 1.0).all()
        ):
            raise ValueError("Invalid articulation color")
        values = np.frombuffer(a.astype("<f4").tobytes(), dtype="<f4").reshape(SHAPE)
        object.__setattr__(self, "articulation", values)

    def dumps(self):
        data = MAGIC + self.voice.dumps() + self.articulation.tobytes()
        return data + sha256(data).digest()

    @classmethod
    def loads(cls, data):
        if (
            not isinstance(data, bytes)
            or len(data) != SIZE
            or not data.startswith(MAGIC)
            or sha256(data[:-32]).digest() != data[-32:]
        ):
            raise ValueError("Corrupt or unsupported color")
        i = len(MAGIC) + voiceprint.SIZE
        voice = voiceprint.Voiceprint.loads(data[len(MAGIC) : i])
        return cls(voice, np.frombuffer(data[i:-32], dtype="<f4").reshape(SHAPE))

    @classmethod
    def plain(cls, voice):
        return cls(voice, np.zeros(SHAPE, dtype="f"))


def compile_color(
    encoder,
    catalog,
    name,
    neutral,
    *,
    attacks=None,
    pin=None,
    layer=None,
    syllable=None,
):
    """Fit bounded offsets, with one vote per file in each articulation class."""
    voice = encoder.enroll(catalog, name, layer=layer, pin=pin, syllable=syllable)
    neutral = timbre.normalize(neutral)
    if neutral.shape != (N, timbre.DIM):
        raise ValueError("Expected one generic noise signature per class")
    groups = [{} for _ in range(ROWS)]
    for row in sorted(catalog.takes.values(), key=lambda t: t.uid):
        if row.voice != name or (layer is not None and row.layer != layer):
            continue
        if pin is not None and row.uid != pin:
            continue
        if attacks is not None and row.uid in attacks:
            group = ONSET.get(row.syllable[:-1])
            example = timbre.normalize(attacks[row.uid])
            if group is None or example.shape != (timbre.DIM,):
                raise ValueError("Malformed unvoiced signature")
            diff = example - neutral[group]
            groups[group].setdefault(row.clip, []).append(diff)
        if row.context in CONTEXT:
            j = N + CONTEXT.index(row.context)
            x = voiceprint.basis(
                timbre.VOWELS.index(row.syllable[-1]), row.pitch, row.effort or 0.0
            )
            expected = timbre.normalize(x @ (encoder.prior + voice.coefficients))
            diff = timbre.normalize(row.spectrum) - expected
            groups[j].setdefault(row.clip, []).append(diff)
    part = np.zeros(SHAPE)
    for j, group in enumerate(groups):
        if not group:
            continue
        features = [np.mean(rows, axis=0) for rows in group.values()]
        confidence = len(features) / (len(features) + (1.0 if j < N else 3.0))
        part[j] = confidence * np.median(features, axis=0)
    # Center contextual color only over observed contexts. A CV-only group
    # provides no evidence about relative VCV color.
    have = np.array([bool(g) for g in groups[N:]])
    if have.any():
        part[N:][have] -= part[N:][have].mean(0)
    return Color(voice, part.clip(-0.50, 0.50))


def factors(initials, contexts, frame_notes, onset, active, vowel_age):
    """Score-side phonetic features. All times originate in the performance plan."""
    j = np.asarray(frame_notes)
    if (
        not len(initials)
        or len(initials) != len(contexts)
        or j.ndim != 1
        or j.dtype.kind not in "iu"
        or not ((j >= 0) & (j < len(initials))).all()
        or any(np.shape(a) != j.shape for a in (onset, active, vowel_age))
        or any(np.asarray(a).dtype.kind != "b" for a in (onset, active))
        or not np.isfinite(vowel_age).all()
    ):
        raise ValueError("Invalid articulation grid")
    noise = np.array([ONSET.get(k, -1) for k in initials])[j]
    ctx = np.array([CONTEXT.index(k) if k in CONTEXT else -1 for k in contexts])[j]
    out = np.zeros((len(j), ROWS), "f")
    a = active & onset & (noise >= 0)
    out[a, noise[a]] = 0.48
    b = active & ~onset & (ctx >= 0)
    u = (np.asarray(vowel_age)[b] / 0.10).clip(0, 1)
    out[b, N + ctx[b]] = 0.65 * (1 - u * u * (3 - 2 * u))
    return out
