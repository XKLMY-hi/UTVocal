"""Estimate temporal spectral covariances from NIT and PJS training songs only."""
import argparse
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import aligned_cache as cache, joint_panel as jp
from utvocal import analysis_v2 as ac
from utvocal.provenance import sha256
from utvocal.joint import variation as var


def sample(rows):
    buckets = {v:[] for v in var.tr.VOWELS}
    songs = set()
    for row in rows:
        if row.split!="train" or row.singer not in ("nit","pjs") or row.song in songs:
            raise ValueError("Use distinct training songs from NIT or PJS")
        songs.add(row.song)
        for v,a,b in jp.windows(row):
            if b-a>=var.N:
                i = (a+b-var.N)//2
                buckets[var.tr.VOWELS[v]].append(row.frames[i:i+var.N,ac.ENV])
    if any(not group for group in buckets.values()):
        raise ValueError("Need all vowels in training")
    return {k:np.stack(v) for k,v in buckets.items()},sorted(songs)


def fit(data):
    recordings,counts = {},{}
    for name in ("nit","pjs"):
        group,songs = sample(cache.read(data/name,name,"train"))
        recordings[name] = group
        counts[name] = dict(songs=songs,source=sha256(data/name/"index.json"),
                            windows={k:len(v) for k,v in group.items()})
    proof = dict(script=sha256(Path(__file__)),data=counts,split="train",shrinkage=.35,
                 code={m.__name__:sha256(Path(m.__file__)) for m in (cache,jp,ac,var)})
    return var.Model.fit(recordings,proof,share=proof["shrinkage"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    if a.out.exists() or a.out.suffix.lower()!=".npz" or a.out.resolve().is_relative_to(a.data.resolve()):
        p.error("Provide a new .npz file outside the data root")
    model = fit(a.data)
    model.save(a.out)
    check = var.Model.load(a.out)
    if not np.array_equal(check.roots,model.roots) or check.proof!=model.proof:
        raise ValueError("Failed to restore the learned motion statistics")
    for k,g in check.proof["data"].items():
        print(k,len(g["songs"]),g["windows"])
    print(sha256(a.out))
