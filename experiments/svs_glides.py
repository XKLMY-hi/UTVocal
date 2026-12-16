"""Do predicted glides improve automatic singing over a learned pitch center?

The same score and performer predict the base center and vibrato exactly once.
No reference trajectory is used to choose an onset, width or bend at inference.
"""
from collections import defaultdict
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import svs_singing as pitch,svs_gestures as gestures,compare_svs_songs as paired
from utvocal import score_commands,tuning
from utvocal.provenance import sha256
from utvocal.svs import artifact,glide,runtime


def glissando(net,amount,units,lead,base,pitch,center):
    """Replace only part of the proposed center and retain the vibrato residual."""
    updated = glide.predict(net,units,lead,center,amount)
    def bounded(x):
        return np.clip(x,base-tuning.LIMIT,base+tuning.LIMIT).clip(-6900.,5800.).astype(np.float32)
    return bounded(pitch+(updated-center)),bounded(updated)


def run(a):
    if len(a.model)!=1 or a.performance or len(set(a.mix))!=len(a.mix):
        raise ValueError("Supply one standalone system and unique legato strengths")
    torch.set_num_threads(a.threads)
    engine = runtime.Engine(a.model[0],device=a.device)
    if engine.performance is None:
        raise ValueError("Use the original performance preview as an independent baseline")
    proof = {}
    models = {}
    for p in a.glide:
        weights,spec = glide.selected(p,1.)
        model = glide.checked(spec,weights,engine.metadata)
        if p.name in models:
            raise ValueError("Repeated glide candidate")
        models[p.name] = model
        proof[p.name] = spec
    groups = defaultdict(list)
    motions = defaultdict(list)
    seen = set()
    for sp,s in pitch.songs(a):
        if (sp,s.name) in seen:
            raise ValueError("Repeated song")
        seen.add((sp,s.name))
        contour,center,_ = engine.performance.curves(s.units,s.samples,0)
        curves = {"baseline":contour}
        for name,net in models.items():
            for mix in a.mix:
                p,_ = glissando(net,mix,s.units,0,s.a,contour,center)
                curves[name+"@"+str(mix)] = p
        groups[sp].append({k:pitch.assess(s,y) for k,y in curves.items()})
        motions[sp].append(gestures.gestures(s,curves))
    if (len(groups),len(seen))!={"valid":(2,19),"test":(2,21),"external":(22,109)}[a.split]:
        raise ValueError("Incomplete autonomous performance evaluation")
    balanced,expression,contrast = {},{},{}
    for k in curves:
        balanced[k] = pitch.macro([pitch.macro([v[k] for v in rows]) for rows in groups.values()])
        expression[k] = gestures.aggregate([gestures.aggregate([v[k] for v in rows]) for rows in motions.values()])
        if k!="baseline" and a.split!="external":
            changes = []
            for sp in ("nit","pjs"):
                def diff(r):
                    a,b = (r[n]["parts"] for n in ("baseline",k))
                    return {key+"_"+stat:u[stat]-b[key][stat] for key,u in a.items()
                            for stat in ("mae","capped")}
                changes.append([diff(r) for r in groups[sp]])
            contrast[k] = paired.paired(changes)
    if a.split=="external":
        from experiments import kodoku_data
        credit = [kodoku_data.CREDIT]
    else:
        credit = [pitch.jp.nit.CREDIT,pitch.jp.pjs.CREDIT]
    return dict(format="utvocal.svs.portamento.v1",split=a.split,script=sha256(Path(__file__)),
                model=sha256(a.model[0]/artifact.MANIFEST),credit=credit,
                singers=len(groups),songs=len(seen),glides=proof,balanced=balanced,
                expression=expression,improvement=contrast)


if __name__=="__main__":
    p = pitch.parser()
    p.add_argument("--glide",type=Path,action="append",required=True)
    p.add_argument("--mix",type=float,nargs="+",default=[.5,1.])
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json" or
            any(a.out.resolve().is_relative_to(v.resolve()) for v in
                (a.data,a.pjs,a.nit,a.held,*a.model,*a.glide))):
        p.error("Choose a fresh local report outside inputs")
    doc = run(a)
    score_commands.save_report(a.out,doc)
    for k,r in doc["balanced"].items():
        d = doc["expression"][k]
        print(k,*[round(r["parts"][m]["capped"],2) for m in ("all","legato","leap")],
              *[round(d[m]["change_error"],2) for m in ("connected","leap")],
              r["jumps"],round(r["maximum"],1))
