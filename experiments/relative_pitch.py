"""Predict relative onset and long-note movement from disjoint reference songs.

The source side sees vowel spans, as if given isolated excerpts. Target pitch
readings, waveform and timing labels never reach the score predictor. This
tests a proxy for long vowel references, not a paired UTAU and singing bank.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import held_pitch as hp
from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP, SR
from utvocal.joint import modulation as mod
from utvocal.provenance import sha256


def observed(r):
    result = []
    for i,e in enumerate(r.events):
        if not e.nucleus or e.nucleus[0] not in ("a","i","u","e","o"):
            continue
        attack = i == 0 or e.start-r.events[i-1].end >= .1*SR
        if not attack and e.nucleus[2]-e.nucleus[1] < mod.MIN_LENGTH:
            continue
        _,a,b = e.nucleus
        if a < 0 or b > len(r.frames)*HOP or b-a < .24*SR:
            continue
        result.append(mod.extract(r.frames,a,b,attack=attack))
    return result


def targets(r):
    """A separate reader. Use written time for the comparison with generated curves."""
    category = np.asarray([hp.kd.general.category(e) for e in r.events])
    s = hp.jp.tp.song(r.key,hp.kd.general.grid(r.events),r.f0,r.score_samples+HOP,category)
    t = (s.rows+1)*HOP
    first = np.zeros(len(t),bool)
    held = np.zeros(len(t),bool)
    motion = []
    for i,u in enumerate(s.units):
        a,b = u.note.start,u.note.end
        if b-a >= .24*SR and (i == 0 or a-s.units[i-1].note.end >= .1*SR):
            first |= (t >= a)&(t < a+.135*SR)
        if b-a < mod.MIN_LENGTH:
            continue
        held |= (t >= a+.160*SR)&(t < b)
        stop = int(np.ceil(b/HOP-.5))-20
        begin = stop-mod.SUSTAIN
        if begin < 0 or stop > len(r.frames):
            continue
        p = r.frames[begin:stop]
        if (p[:,ac.STRENGTH].min() < .75 or p[:,ac.ACTIVE].min() <= .5
                or p[:,ac.LEVEL].min() < np.log(.004)/5):
            continue
        ref = mod.measure(p[:,ac.PITCH])
        if ref is not None:
            motion.append((begin,stop,ref))
    return s,first,held,motion


def compare(s, first, held, motion, curve):
    err = abs(s.measure(curve)-s.target)
    def mae(mask):
        return float(err[mask].mean()) if mask.any() else None
    values = []
    for a,b,observed in motion:
        inferred = mod.measure(curve[a:b])
        depth = inferred.depth if inferred is not None else 0.
        rate = inferred.rate if inferred is not None else 0.
        values.append((abs(depth-observed.depth), int(bool(depth) == bool(observed.depth)),
                       int(depth > 0), int(depth > 0 and observed.depth > 0 and abs(rate-observed.rate) <= .5)))
    return dict(mae=float(err.mean()), attack=mae(first), held=mae(held),
                within_50=int((err<=50).sum()),
                depth_mae=float(np.mean(values,axis=0)[0]) if values else None,
                correct=sum(int(v[1]) for v in values), proposed=sum(int(v[2]) for v in values),
                rate_ok=sum(int(v[3]) for v in values))


def score(row, model, profiles):
    s,first,held,motion = row
    base = hp.jp.predict(model,s)
    proposals = dict(shared=base)
    for name, settings in profiles.items():
        proposals[name] = settings.apply(base,s.units,0,onset=True,sustain=True)
    return dict(key=s.name,singer=s.name.split("__")[0],n=len(s.rows),attacks=int(first.sum()),
                sustained=int(held.sum()),motions=len(motion),periodic=sum(m.depth>0. for a,b,m in motion),
                systems={k:compare(s,first,held,motion,y) for k,y in proposals.items()})


def infer(evidence,keys,limit):
    observations = [e for k in keys for e in evidence[k]]
    # The first five eligible examples by category. Do not select for strong vibrato.
    if limit:
        a = [mod.Evidence(x.attack,None) for x in observations if x.attack is not None][:limit]
        b = [mod.Evidence(None,x.motion) for x in observations if x.motion is not None][:limit]
        observations = a+b
    return mod.Style.from_evidence(observations)


def run(a):
    start = time.perf_counter()
    model = hp.jp.it.Model.load(a.model)
    evidence, questions = {}, {}
    for row in hp.kd.kd.read(a.held):
        evidence[row.key] = observed(row)
        questions[row.key] = targets(row)
    panels = list(hp.kd.partitions(evidence))
    rows = []
    counts = defaultdict(int)
    standard = mod.Style(0,0.,3,3,5.3,19.)
    for singer,fold,support,targets_ in panels:
        if set(support)&set(targets_) or not support or not targets_:
            raise ValueError("Invalid recording split")
        same = sorted((s,a) for s,f,a,b in panels if f == fold)
        ix = next(j for j,(s,k) in enumerate(same) if s == singer)
        rival, other = same[(ix+1)%len(same)]
        if rival == singer or set(other)&set(targets_):
            raise ValueError("Invalid swap")
        profiles = dict(short=infer(evidence,support,5),own=infer(evidence,support,None),
                        swapped=infer(evidence,other,None),fixed=standard)
        for tag,profile in profiles.items():
            counts[tag+"_attack"] += int(profile.attack_count>=3)
            counts[tag+"_long"] += int(profile.sustain_count>=3)
            counts[tag+"_suggest"] += int(profile.depth>0.)
        for key in targets_:
            rows.append(score(questions[key],model,profiles))
    if len(rows) != len(questions) or {r["key"] for r in rows} != questions.keys():
        raise ValueError("Missing query songs")
    checks = {}
    for metric in ("mae","attack","held","depth_mae"):
        def value(r,m):
            return r["systems"][m][metric]
        checks[metric] = [hp.kd.general.compare(rows,value,x,y) for x,y in (
            ("short","shared"), ("own","shared"), ("own","swapped"), ("own","fixed"), ("fixed","shared"))]
    proof = dict(script=sha256(Path(__file__)), model=sha256(a.model), extraction=sha256(Path(mod.__file__)),
                 input=sha256(a.held/"index.json"), split=sha256(Path(hp.kd.__file__)))
    return dict(credit=hp.kd.kd.CREDIT, proof=proof, comparisons=checks, cases=rows, folds=len(panels),
                coverage=counts, seconds=time.perf_counter()-start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("held","model","out"):
        p.add_argument("--"+name, type=Path, required=True)
    a = p.parse_args()
    if a.out.suffix.lower() != ".json" or a.out.exists() or a.out.resolve().is_relative_to(a.held.resolve()):
        p.error("Use a fresh local numerical report")
    result = run(a)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False)
    print(result["coverage"], result["seconds"])
