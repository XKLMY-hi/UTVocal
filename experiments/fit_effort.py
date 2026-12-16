"""Fit a shared effort response, choosing complexity by leaving out singers."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import effort_pairs as ep
from utvocal.joint import effort as ef
from utvocal.provenance import sha256


FAMILIES = ("shared","register","vowel","additive","joint")
STEPS = (.25,.5,.75,1.)
PENALTY = .015
BAND_COST = .25


def design(note,vowel,kind):
    """One intercept, vowel offsets, smooth MIDI dependence and interactions."""
    if kind not in FAMILIES:
        raise ValueError("Unknown contrast family")
    h = np.asarray(note,dtype=float)[:,None]
    b = np.exp(-.5*((h-ef.REGISTERS[::2])/5.)**2)
    v = np.eye(ef.tr.K)[np.asarray(vowel,dtype=int)]-1./ef.tr.K
    cols = [np.ones_like(h)]
    if kind in ("vowel","additive","joint"):
        cols.append(v)
    if kind in ("register","additive","joint"):
        cols.append(b)
    if kind=="joint":
        cols.append((v[:,:,None]*b[:,None,:]).reshape(len(h),-1))
    return np.concatenate(cols,axis=-1)


def fit(rows,kind):
    n = Counter(p.singer for p in rows)
    if (not n or not set(n)<=ep.sd.allowed("train") or {p.vowel for p in rows}!=set(range(ef.tr.K))
            or any(p.soft.source==p.loud.source or abs(p.soft.midi-p.loud.midi)>.5 for p in rows)):
        raise ValueError("Require training singers with paired vowels and pitch")
    x = design([p.note for p in rows],[p.vowel for p in rows],kind)
    delta = np.stack([p.contrast for p in rows])
    base = np.array([1./(n[p.singer]*len(n)) for p in rows])
    reg = np.eye(x.shape[1])*PENALTY
    reg[0,0] = 0.
    w = base
    # A row receives one robust weight across all bins. The 6 dB threshold
    # downweights extreme differences without discarding an entire technique.
    for _ in range(5):
        op = x.T*w[None]
        params = np.linalg.solve(op@x+reg,op@delta)
        distance = np.sqrt(np.mean((delta-x@params)**2,axis=-1))*ef.tr.DB
        w = base/np.maximum(1.,distance/6.)
    z = design(np.repeat(ef.REGISTERS,ef.tr.K),np.tile(np.arange(ef.tr.K),len(ef.REGISTERS)),kind)
    table = (z@params).reshape(ef.SHAPE)
    table[...,:ef.N] = ef.tr.zero_gain(table[...,:ef.N])
    table *= np.minimum(1.,ef.LIMIT_DB/np.maximum(1.e-8,np.max(abs(table),axis=-1,keepdims=True)*ef.tr.DB))
    return table


def audit(data,table):
    p = np.stack([r.contrast for r in data])*ef.tr.DB
    index = np.array([r.note for r in data])
    v = np.array([r.vowel for r in data])
    estimate = ef.Model(table,{}).at(index,v)*ef.tr.DB
    n = ef.N
    error = abs(p-estimate)
    dot = (p[:,:n]*estimate[:,:n]).sum(-1)
    cos = dot/np.maximum(1.e-8,np.linalg.norm(p[:,:n],axis=-1)*np.linalg.norm(estimate[:,:n],axis=-1))
    return dict(env=float(error[:,:n].mean()),bands=float(error[:,n:].mean()),cos=float(cos.mean()),
                cost=float(error[:,:n].mean()+BAND_COST*error[:,n:].mean()),
                wins=float((error[:,:n].mean(1)<abs(p[:,:n]).mean(1)).mean()))


def crossfit(rows):
    all_singers = sorted({p.singer for p in rows})
    by_person = {}
    for name in all_singers:
        train = [r for r in rows if r.singer!=name]
        validation = [r for r in rows if r.singer==name]
        if not train or not validation:
            raise ValueError("Missing singer fold")
        details = {"none":audit(validation,np.zeros(ef.SHAPE))}
        for family in FAMILIES:
            matrix = fit(train,family)
            for gain in STEPS:
                details[f"{family}/{gain}"] = audit(validation,matrix*gain)
        by_person[name] = details
    def collect(arm):
        return {k:float(np.mean([d[arm][k] for d in by_person.values()])) for k in details[arm]}
    scores = {arm:collect(arm) for arm in details}
    return min(scores,key=lambda arm:scores[arm]["cost"]),scores,by_person


def run(data,dev,out):
    start = time.perf_counter()
    rows,info = ep.read(dev,data,"train")
    pick,table,each = crossfit(rows)
    if pick=="none":
        raise ValueError("Leave-person-out validation favored no learned response")
    kind,scale = pick.split("/")
    proof = dict(pairs=info,choice=pick,script=sha256(Path(__file__)),penalty=PENALTY,
                 code={m.__name__:sha256(Path(m.__file__)) for m in (ep,ef,ep.sd,ef.tr)})
    model = ef.Model(fit(rows,kind)*float(scale),proof)
    out.mkdir(parents=True,exist_ok=False)
    path = out/"effort.json"
    model.save(path)
    restored = ef.Model.load(path)
    if not np.array_equal(restored.table,model.table) or restored.proof!=model.proof:
        raise ValueError("Unexpected serialized response")
    result = dict(proof=proof,sha256=sha256(path),scores=table,per_person=each,seconds=time.perf_counter()-start)
    with (out/"selection.json").open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False)
    print(len(rows),pick,round(result["seconds"],2),result["sha256"])
    for k in ("none",pick):
        print(k,table[k])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data","dev","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a = p.parse_args()
    if a.out.exists() or a.out.resolve().is_relative_to(a.data.resolve()):
        p.error("Use a fresh directory outside the training data")
    run(a.data,a.dev,a.out)
