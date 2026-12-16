"""Learn relative intensity on independent singing scores. No support audio required."""
import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from utvocal.provenance import sha256
from utvocal.svs import accent as ac,checks,score_data as sd,storage,training


@dataclass(frozen=True)
class Song:
    split: str
    voice: str
    items: tuple
    marks: np.ndarray
    y: np.ndarray
    w: np.ndarray


def read(store):
    clock,_ = sd.timing([r for r in store.rows if r["split"]=="train" and r["notes"]])
    sets = dict(train=[],valid=[])
    for i,r in enumerate(store.rows):
        if not r["notes"]:
            continue
        items = sd.notes(r)
        marks = clock.predict(items)
        y,w = ac.measure(store.recording(i)[1],items,marks,0,target=True)
        if (w[:,ac.CENTER]>0.).sum()<2:
            raise ValueError("Insufficient voiced anchors")
        sets[r["split"]].append(Song(r["split"],r["voice"],items,marks,ac.relative(y,w),w))
    return sets,clock


def fit(rows,l2,register):
    if not rows or any(r.split!="train" for r in rows) or not .01<=l2<=1000.:
        raise ValueError("Fit a regularized predictor to training songs only")
    counts = Counter(r.voice for r in rows)
    matrices = []
    for r in rows:
        x = ac.design(r.items,r.marks,register=register).astype(float)
        # Each singer contributes equal total weight. Center the design by
        # song so arbitrary recording gains cannot teach a singer offset.
        x -= x.mean(axis=0)
        w = r.w/(np.maximum(1.,r.w.sum(0))*counts[r.voice])
        y = r.y-(r.y*w).sum(0)/np.maximum(1.e-8,w.sum(0))
        matrices.append((x,y,w))
    x,y,w = map(np.concatenate,zip(*matrices))
    w *= len(x)/len(counts)
    eye = np.eye(x.shape[1])*l2
    weights = []
    for target,prior in zip(y.T,w.T):
        beta = np.zeros(x.shape[1])
        for _ in range(5):
            a = x.T*(prior*np.minimum(1.,3./np.maximum(1.e-6,abs(x@beta-target))))
            beta = np.linalg.solve(a@x+eye,a@target)
        weights.append(beta)
    weights = np.stack(weights,axis=-1)
    # Recover the typical within-note shape; no song-wide offset is needed.
    shape = sum((r.w*r.y).sum(0)/np.maximum(1.,r.w.sum(0))/counts[r.voice]
                for r in rows)/len(counts)
    weights[0] = shape-shape[ac.CENTER]-weights.T@x_raw_mean(rows,counts,register)
    return ac.Linear(weights.astype(np.float32),register)


def x_raw_mean(rows,counts,register):
    return sum(ac.design(r.items,r.marks,register=register).astype(float).mean(0)
               /counts[r.voice] for r in rows)/len(counts)


def loss(pred,r):
    valid = r.w[:,ac.CENTER]>0.
    ref = r.y[:,ac.CENTER]
    est = pred[:,ac.CENTER]
    pair = valid[1:]&valid[:-1]
    delta = abs(np.diff(est-ref)[pair])
    corr = (np.corrcoef(est[valid],ref[valid])[0,1] if
            min(est[valid].std(),ref[valid].std())>1.e-5 else 0.)
    return np.array([abs(est-ref)[valid].mean(),delta.mean() if len(delta) else 0.,
                     (abs(pred-r.y)*r.w).sum()/r.w.sum(),corr])


def evaluate(rows,model):
    if not rows or any(r.split!="valid" for r in rows):
        raise ValueError("Tune on validation songs only")
    by = {}
    for r in rows:
        y = np.zeros_like(r.y) if model is None else model.predict(r.items,r.marks)
        by.setdefault(r.voice,[]).append(loss(y,r))
    center,delta,shape,corr = np.mean([np.mean(g,0) for g in by.values()],axis=0)
    return dict(score=float(center+.4*delta+.4*shape),center=float(center),
                delta=float(delta),shape=float(shape),correlation=float(corr))


def run(store):
    sets,clock = read(store)
    study = dict(flat=evaluate(sets["valid"],None))
    best = None
    for register in (False,True):
        for l2 in (3.,15.,60.,240.):
            tag = ("absolute" if register else "relative")+"-"+str(int(l2))
            model = fit(sets["train"],l2,register)
            s = study[tag] = evaluate(sets["valid"],model)
            print(tag,"loss, center, adjacent, contour, corr",*[round(v,4) for v in s.values()])
            if best is None or s["score"]<study[best]["score"]:
                best,chosen = tag,model
    if study[best]["score"]>=study["flat"]["score"]:
        raise ValueError("No improvement over flat relative gain")
    return dict(format=ac.FORMAT,data=store.sha,partition=storage.digest(storage.lineage(store.meta)),
                clock=ac.clock_id(clock),code=sha256(Path(ac.__file__)),script=sha256(Path(__file__)),
                counts={key:dict(songs=len(rows),notes=sum(len(r.items) for r in rows),
                                 centers=int(sum((r.w[:,ac.CENTER]>0).sum() for r in rows)))
                        for key,rows in sets.items()},
                study=study,selected=best,register=chosen.register,weights=chosen.weights.tolist())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/svs-A"))
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    if a.out.exists() or a.out.resolve().is_relative_to(a.data.resolve()) or a.out.suffix!=".json":
        p.error("Use a new JSON file outside the corpus")
    result = run(training.load_corpus(a.data,checks.recipe("pretrain"),controls_only=True))
    print(result["selected"],result["counts"])
    a.out.parent.mkdir(parents=True,exist_ok=True)
    training.atomic(a.out,result)
