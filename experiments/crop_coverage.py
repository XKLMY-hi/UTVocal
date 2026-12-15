"""Replay the stateless crop schedule. No audio, model, optimizer or test metrics."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import struct
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from utvocal.pretrain import corpus,sampling
from utvocal.pretrain.runner import Recipe
from utvocal.provenance import sha256


def plan(meta,cfg,steps):
    """Count distinct 20-ms positions with an interval difference array."""
    cfg.check_data(meta)
    sampler = sampling.Sampler(meta,None,None,seed=cfg.seed,blocks=cfg.blocks,split="train")
    groups = defaultdict(list)
    for key in sampler.names:
        ids = sampler.groups[key]
        groups[key].extend(ids)
        groups[key.split("/")[0]].extend(ids)
        groups["all"].extend(ids)
    schedule = hashlib.sha256()
    changes = np.zeros(meta["blocks"]+1,np.int64)
    starts = np.zeros(meta["blocks"],np.int64)
    counts = np.zeros(len(meta["items"]),np.int64)
    selected = set(steps)|{cfg.steps}
    if min(selected)<1 or max(selected)>cfg.steps:
        raise ValueError("Coverage steps outside schedule")
    def summary(step):
        visits = np.cumsum(changes)
        expected = step*cfg.accumulate*cfg.batch
        if (visits[-1]!=0 or visits.min()<0 or visits.sum()!=expected*cfg.blocks
                or starts.sum()!=expected or counts.sum()!=expected):
            raise ValueError("Inconsistent coverage")
        reports = {}
        for name,ids in groups.items():
            sl = [slice(row["start"],row["start"]+row["blocks"]) for row in (sampler.items[i] for i in ids)]
            volume = np.concatenate([visits[part] for part in sl])
            clips = int(counts[ids].sum())
            if volume.sum()!=clips*cfg.blocks:
                raise ValueError("A crop escaped its training intervals")
            reports[name] = dict(items=len(ids),selected=int(np.count_nonzero(counts[ids])),
                crops=clips,distinct_starts=sum(int(np.count_nonzero(starts[p])) for p in sl),
                eligible_seconds=len(volume)*.02,sampled_seconds=float(volume.sum()*.02),
                covered_seconds=float(np.count_nonzero(volume)*.02),coverage=float((volume>0).mean()),
                quantiles=np.percentile(volume,[0,5,25,50,75,95,100]).tolist())
        return dict(step=step,sha256=schedule.hexdigest(),groups=reports)
    for seq in range(1,cfg.steps*cfg.accumulate+1):
        for crop in sampler.batch(seq,cfg.batch):
            row = sampler.items[crop.index]
            lo,hi = crop.start,crop.start+crop.size
            if (row["split"]!="train" or not sampling.eligible(row,cfg.blocks) or
                    not row["start"]<=lo<hi<=row["start"]+row["blocks"] or crop.size!=cfg.blocks):
                raise ValueError("Invalid training crop")
            changes[lo] += 1
            changes[hi] -= 1
            counts[crop.index] += 1
            starts[lo] += 1
            schedule.update(struct.pack("<QQQd",crop.index,lo,crop.size,crop.gain_db))
        if seq%cfg.accumulate==0 and seq//cfg.accumulate in selected:
            yield summary(seq//cfg.accumulate)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--recipe",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--at",type=int,nargs="*",default=[])
    args = p.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.data.resolve()):
        p.error("Use a new report outside the corpus")
    cfg = Recipe.parse(json.loads(args.recipe.read_text(encoding="utf8")))
    meta = json.loads((args.data/"corpus.json").read_text(encoding="utf8"))
    corpus.validate(meta,full=cfg.purpose=="pretrain")
    rows = []
    for part in plan(meta,cfg,args.at):
        rows.append(part)
        stats = part["groups"]["all"]
        print(part["step"],stats["selected"],"/",stats["items"],"takes,",
              round(stats["sampled_seconds"]/3600,3),"sampled hours,",
              round(stats["coverage"]*100,4),"% material covered",flush=True)
    report = dict(corpus=sha256(args.data/"corpus.json"),recipe=sha256(args.recipe),
                  schedule_code=sha256(Path(sampling.__file__)),visits_percentiles=[0,5,25,50,75,95,100],
                  checkpoints=rows)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
