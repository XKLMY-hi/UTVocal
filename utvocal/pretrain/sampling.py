"""Stateless, performer-balanced crops for training and fixed evaluation panels."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from ..analysis_v2 import BANDS, LEVEL
from .corpus import BLOCK


def eligible(row, blocks):
    # Drop heavily clipped takes from optimization only. Keep evaluation denominators.
    return row["blocks"] >= blocks and (row["split"] != "train" or row["rail_fraction"] <= .001)


@dataclass(frozen=True)
class Crop:
    index: int
    start: int
    size: int
    gain_db: float = 0.


class Sampler:
    def __init__(self, meta, pcm, frames, *, seed, blocks, split):
        if split not in ("train", "valid", "test") or not 4 <= blocks <= 500:
            raise ValueError("Invalid split or crop duration")
        self.split, self.blocks, self.seed = split, blocks, seed
        self.items = meta["items"]
        self.pcm = pcm
        self.frames = frames
        self.groups = defaultdict(list)
        for i, row in enumerate(self.items):
            if row["split"] == split and eligible(row, self.blocks):
                self.groups[row["family"]].append(i)
        families = {row["family"] for row in self.items if row["split"] == split}
        if not families or set(self.groups) != families:
            raise ValueError(f"Insufficient length for one or more families in {split}")
        self.weights = {}
        for name, ids in self.groups.items():
            # Square-root weighting tempers the influence of very long takes.
            weight = np.sqrt([self.items[i]["blocks"]-blocks+1 for i in ids])
            self.weights[name] = np.cumsum(weight/weight.sum())
        self.names = sorted(self.groups)
        domains = [key.split("/")[0] for key in self.names]
        mix = (dict(vocalset=.69, lux=.10, generated=.13, nitech=.08) if "nitech" in domains
               else dict(vocalset=.75, lux=.12, generated=.13))
        prob = np.array([mix[s]/domains.count(s) for s in domains])
        self.cumulative = np.cumsum(prob/prob.sum())

    def _pick(self, rng, family, augment):
        ids = self.groups[family]
        idx = min(len(ids)-1, self.weights[family].searchsorted(rng.random()))
        i = int(ids[idx])
        row = self.items[i]
        start = row["start"] + int(rng.integers(row["blocks"]-self.blocks+1))
        gain = float(rng.uniform(-6., 1.5)) if augment else 0.
        return Crop(i, start, self.blocks, gain)

    def batch(self, step, n):
        if self.split != "train" or step < 1 or n < 1:
            raise ValueError("Random batches are training-only")
        rng = np.random.default_rng([self.seed, step])
        ids = self.cumulative.searchsorted(rng.random(n)).clip(max=len(self.names)-1)
        return [self._pick(rng, self.names[i], True) for i in ids]

    def panel(self, per_family):
        if self.split == "train" or per_family < 1:
            raise ValueError("Expected a fixed validation or test panel")
        rng = np.random.default_rng([self.seed, 0 if self.split == "valid" else 1, 7841])
        return [self._pick(rng, family, False) for family in self.names for _ in range(per_family)]

    def tensors(self, crops, device):
        xs, ps = [], []
        for crop in crops:
            row = self.items[crop.index]
            end = crop.start+crop.size
            if (row["split"] != self.split or not eligible(row, self.blocks)
                    or crop.size != self.blocks or crop.start < row["start"]
                    or end > row["start"]+row["blocks"]):
                raise ValueError("Crop escapes its source recording or role")
            xs.append(self.pcm[crop.start:end])
            ps.append(self.frames[crop.start:end])
        waves = np.stack(xs).reshape(len(xs), self.blocks*BLOCK)
        controls = np.stack(ps).reshape(len(ps), self.blocks*4, -1)
        db = np.array([c.gain_db for c in crops], dtype=np.float32)
        if db.any():
            waves *= 10**(db[:, None]/20)
            delta = (np.log(10)/100*db).astype(np.float32)
            controls[..., LEVEL] += delta[:, None]
            controls[..., BANDS] += delta[:, None, None]
        return torch.from_numpy(waves).to(device), torch.from_numpy(controls).to(device)
