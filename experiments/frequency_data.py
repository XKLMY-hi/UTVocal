"""Training-only vowel measurements and grouped support/query panels."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from experiments import aligned_cache as cache, singer_data as ds
from utvocal import analysis_v2 as ac, bank_timbre
from utvocal.dsp import HOP
from utvocal.joint.tract import N, K, VOWELS
from utvocal.provenance import sha256


@dataclass(frozen=True)
class Grid:
    name: str
    # One cell per source register and vowel. Counts are distinct windows.
    values: np.ndarray
    pitch: np.ndarray
    count: np.ndarray

    def __post_init__(self):
        layout = (len(ds.ANCHORS), K)
        if (self.values.shape != (*layout, ds.WIDTH) or not np.isfinite(self.values).all()
                or self.pitch.shape != layout or not np.isfinite(self.pitch).all()
                or self.count.shape != layout or (self.count < 0).any()
                or not np.issubdtype(self.count.dtype, np.integer)):
            raise ValueError("Invalid singer measurements")
        live = self.count > 0
        if (abs(self.pitch-np.asarray(ds.ANCHORS)[:, None])[live] >= 1.5).any():
            raise ValueError("Mismatched pitch groups")

    @property
    def complete(self):
        return np.flatnonzero((self.count > 0).all(1))

    @property
    def env(self):
        return self.values[..., :N]


def read_vocal(path, split):
    info = ds.read(path)
    if info["script"] != sha256(Path(ds.__file__)):
        raise ValueError("Regenerate the VocalSet development panel")
    panel = ds.aggregate(info, split)
    return {name:tuple(Grid(name, panel.values[i, j, 0], panel.pitch[i, j, 0], panel.count[i, j, 0])
                       for j in range(2)) for i, name in enumerate(panel.names)}


@dataclass(frozen=True)
class Observation:
    singer: str
    song: str
    clip: str
    frame: int
    vowel: int
    note: float
    value: np.ndarray

    @property
    def anchor(self):
        return int(round((self.note-ds.ANCHORS[0])/3.))


def measurements(row):
    """Only stable independent references, never the query clip or test songs."""
    if row.split != "train":
        raise ValueError("Support may come from the designated training songs only")
    for phone in row.phones:
        if phone.symbol not in tuple(VOWELS):
            continue
        left = (phone.start+HOP-1)//HOP
        right = phone.stop//HOP
        if right-left < ds.WINDOW:
            continue
        offset = bank_timbre.stable(row.frames[left:right], 0.)
        if offset is None:
            continue
        start = left+offset
        x = row.frames[start:start+ds.WINDOW]
        note = float(69.+np.median(x[:, ac.PITCH])/100)
        if min(abs(np.asarray(ds.ANCHORS)-note)) >= 1.5:
            continue
        yield Observation(row.singer, row.song, row.key, start, VOWELS.index(phone.symbol), note, ds.summary(x))


def group(observations):
    grid = (len(ds.ANCHORS), K)
    values = np.zeros((*grid, ds.WIDTH))
    pitch = np.zeros(grid)
    count = np.zeros(grid, int)
    identities, unique = set(), set()
    for row in observations:
        i, v = row.anchor, row.vowel
        key = row.clip, row.frame
        if key in unique or not 0 <= v < K or not 0 <= i < grid[0]:
            raise ValueError("Invalid or repeated window")
        identities.add(row.singer)
        unique.add(key)
        values[i, v] += row.value
        pitch[i, v] += row.note
        count[i, v] += 1
    if len(identities) != 1:
        raise ValueError("Need observations from exactly one singer")
    den = np.maximum(count, 1)
    return Grid(identities.pop(), values/den[..., None], pitch/den, count)


def halves(root, singer):
    """Disjoint whole-song halves within the training split for timbre studies only."""
    rows = list(cache.read(root/singer, singer, "train"))
    songs = sorted({r.song for r in rows}, key=lambda s:hashlib.sha256(("utvocal.halves/"+s).encode()).digest())
    obs = [list(measurements(r)) for r in rows]
    return tuple(group(w for r, windows in zip(rows, obs) if r.song in songs[i::2] for w in windows)
                 for i in range(2))
