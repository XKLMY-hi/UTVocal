"""Compare score-only pitch prediction to flat notes and the existing rule on disjoint songs.

Training and selection use fixed song lists. Run --frozen separately to open
test targets after choosing a model, without refitting anything on those songs.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn

from experiments import prepare_pitch as prep
from utvocal import tuning
from utvocal.dsp import HOP, SR
from utvocal.pretrain import nitech
from utvocal.provenance import sha256
from utvocal.score import Note, Unit, pitch_plan


@dataclass
class Song:
    name: str
    units: tuple
    samples: int
    features: np.ndarray
    active: np.ndarray
    a: np.ndarray
    target: np.ndarray
    rows: np.ndarray
    edge: np.ndarray
    windows: int
    total: int

    def measure(self, curve):
        return .5*(curve[self.rows]+curve[self.rows+1])


def split():
    ids = np.array([s[-3:] for s in nitech.KEYS])
    order = np.random.default_rng(1821).permutation(ids)
    return dict(train=sorted(order[:19].tolist()),valid=sorted(order[19:25].tolist()),
                test=sorted(order[25:].tolist()))


def song(name, grid, f0, samples, categories):
    if categories.shape != (len(grid),) or not np.isin(categories,range(5)).all():
        raise ValueError("Invalid note onset labels")
    # Representative symbols preserve the same four broad onset classes as
    # written UTAU lyrics. The original lyrics are not passed through.
    markers = ("あ","ま","が","か","")
    units = tuple(Unit(Note(markers[c],int(m),int(a),int(b)),{},int(a),int(b),0,0)
                  for (a,b,m),c in zip(grid,categories))
    x,on = tuning.design(units,samples,0)
    a = pitch_plan(units,samples,0,vibrato=False)
    t = np.arange(len(f0))*prep.STEP+prep.WINDOW//2
    idx, note_on = prep.coordinates(grid,t)
    edge = np.minimum(t-grid[idx,0],grid[idx,1]-t)<.08*SR
    valid = (abs(f0[:,0]-f0[:,1]) <= 35.) & note_on
    y = f0[valid].mean(1)
    # Detector centers are 25+10*k ms. The engine uses 2.5+5*j ms.
    left = (t[valid]//HOP)-1
    if (not len(left) or (left<0).any() or (left+1>=len(a)).any()
            or not np.array_equal((left+1)*HOP,t[valid]) or not np.isfinite(y).all()):
        raise ValueError("Unaligned pitch supervision")
    return Song(name,units,samples,x,on,a,y,left,edge[valid],int(note_on.sum()),len(t))


def read(path, part):
    meta = json.loads((path/"pitch.json").read_text(encoding="utf8"))
    if (meta["format"]!=prep.FORMAT or meta["archive_sha256"]!=nitech.SHA
            or meta["window"]!=prep.WINDOW or meta["step"]!=prep.STEP or meta["credit"]!=nitech.CREDIT):
        raise ValueError("Unexpected pitch reference")
    groups = split()
    membership = {k:tag for tag,keys in groups.items() for k in keys}
    if (sorted(r["id"] for r in meta["songs"])!=sorted(membership)
            or len({r["source"] for r in meta["songs"]})!=len(membership)
            or any(membership[x["first"]]!=membership[x["second"]]
                   for x in meta["shared_eight_note_sequences"])):
        raise ValueError("Pitch splits or score identities inconsistent")
    results = []
    for row in meta["songs"]:
        if row["id"] not in groups[part]:
            continue
        f = path/(row["id"]+".npz")
        if sha256(f)!=row["file_sha256"]:
            raise ValueError("Corrupt pitch panel")
        with np.load(f,allow_pickle=False) as data:
            results.append(song(row["id"],data["grid"],data["curves"],row["samples"],data["categories"]))
    return results


def examples(songs):
    # Fit to the average of the two adjacent engine frames at each detector time.
    # Every song has the same weight in the loss irrespective of its duration.
    x = np.concatenate([s.measure(s.features) for s in songs])
    y = np.concatenate([s.target-s.measure(s.a) for s in songs])/100.
    weight = np.concatenate([np.full(len(s.target),1./len(s.target)) for s in songs])
    return x,y,weight/weight.sum()


def ridge(songs, reg, info, *, with_onsets=True):
    """Robust iteratively reweighted least squares. Use semitone units throughout."""
    x,y,w = examples(songs)
    x = x.astype(np.float64)
    if not with_onsets:
        x[:,tuning.CONTEXT:] = 0.
    eye = np.eye(x.shape[1])*reg
    eye[0,0] = 0.
    coef = np.zeros(x.shape[1])
    for _ in range(12):
        weights = w*np.minimum(1.,.35/np.maximum(abs(y-x@coef),1e-8))
        xw = x.T*weights
        coef = np.linalg.solve(xw@x+eye,xw@y)
    layers = ((coef.astype("float32")[:,None],np.zeros(1,np.float32)),)
    return tuning.Tuner(layers,dict(info,algorithm="huber_ridge",reg=reg,onsets=with_onsets))


def neural(songs, steps, seed, info):
    """Tiny shared MLP. As in deployment, evaluate before 10 ms interpolation."""
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(tuning.CHANNELS,48), nn.Tanh(), nn.Linear(48,24),
                        nn.Tanh(), nn.Linear(24,1))
    opt = torch.optim.AdamW(net.parameters(),lr=.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0002)
    x = np.concatenate([np.stack((s.features[s.rows],s.features[s.rows+1]),1) for s in songs])
    _,y,_ = examples(songs)
    x,y = torch.from_numpy(x),torch.from_numpy(y)
    rng = np.random.default_rng(seed)
    groups = np.cumsum([len(s.target) for s in songs])
    starts = np.r_[0,groups[:-1]]
    for _ in range(steps):
        # Select songs uniformly, then frames uniformly within each song.
        ids = rng.integers(len(songs),size=512)
        j = torch.from_numpy(rng.integers(starts[ids],groups[ids]))
        error = nn.functional.smooth_l1_loss(net(x[j]).squeeze(-1).mean(1),y[j],beta=.35)
        opt.zero_grad(set_to_none=True)
        error.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        scheduler.step()
    layers = tuple((m.weight.detach().T.contiguous().numpy(),m.bias.detach().numpy())
                   for m in net if isinstance(m,nn.Linear))
    model = tuning.Tuner(layers,dict(info,algorithm="huber_mlp",seed=seed,steps=steps))
    # The deployed tuner uses NumPy, so check the actual exported implementation.
    z = x[:1000,0]
    with torch.inference_mode():
        np.testing.assert_allclose(model.correction(z.numpy()),net(z)[:,0].numpy()*100,atol=.002,rtol=.0001)
    return model


def metrics(error):
    d = abs(error)
    return dict(frames=len(d), within50=int((d<=50).sum()), over200=int((d>200).sum()),
                mean_abs=float(d.mean()),median_abs=float(np.median(d)),bias=float(error.mean()),
                p95=float(np.percentile(d,95)),rmse=float(np.sqrt((d*d).mean())))


def evaluate(songs,models):
    rows = []
    for s in songs:
        outputs = dict(flat=pitch_plan(s.units,s.samples,0,flat=True),
                       rule=pitch_plan(s.units,s.samples,0), smooth=s.a)
        outputs.update({key:model.predict(s.units,s.samples,0) for key,model in models.items()})
        results = {}
        for k,v in outputs.items():
            err = s.measure(v)-s.target
            results[k] = dict(all=metrics(err),edge=metrics(err[s.edge]),center=metrics(err[~s.edge]),
                              max_jump=float(abs(np.diff(v)[s.active[1:] & s.active[:-1]]).max()))
        rows.append(dict(song=s.name,notated=s.windows,total=s.total,systems=results))
    summary = {}
    for k in rows[0]["systems"]:
        panels = {}
        for panel in ("all","edge","center"):
            stats = [r["systems"][k][panel] for r in rows]
            base = [r["systems"]["rule"][panel] for r in rows]
            delta = np.array([q["mean_abs"]-p["mean_abs"] for q,p in zip(stats,base)])
            totals = {key:sum(q[key] for q in stats) for key in ("frames","within50","over200")}
            other = {key:float(np.mean([q[key] for q in stats])) for key in stats[0] if key not in totals}
            panels[panel] = dict(**totals,**other,delta_mae=float(delta.mean()),better=int((delta<0).sum()))
        summary[k] = panels
    return dict(songs=len(rows),notated=sum(r["notated"] for r in rows),summary=summary,cases=rows)


def run(path,out,steps,seed,frozen):
    started = time.perf_counter()
    info = dict(panel=sha256(path/"pitch.json"),credit=nitech.CREDIT,splits=split(),
                features=sha256(Path(tuning.__file__)), sources="one performer, scores only at inference")
    if frozen:
        model = tuning.Tuner.load(frozen)
        if any(model.provenance.get(k)!=v for k,v in info.items()):
            raise ValueError("Frozen model does not belong to this panel and split")
        scores = evaluate(read(path,"test"),{"frozen":model})
        best = "frozen"
        metadata = dict(part="test",model_sha256=sha256(frozen))
    else:
        train = read(path,"train")
        valid = read(path,"valid")
        models = {"no_phones":ridge(train,.0001,info,with_onsets=False)}
        models.update({"ridge_"+str(r):ridge(train,r,info) for r in (.00001,.0001,.001)})
        models["mlp"] = neural(train,steps,seed,info)
        scores = evaluate(valid,models)
        best = min(models,key=lambda k:scores["summary"][k]["all"]["mean_abs"])
        model = models[best]
        metadata = dict(part="valid",chosen=best,train_songs=len(train),train_frames=sum(len(s.rows) for s in train))
    out.mkdir(parents=True)
    if not frozen:
        model.save(out/"tuner.json")
        restored = tuning.Tuner.load(out/"tuner.json")
        for s in valid:
            np.testing.assert_array_equal(model.predict(s.units,s.samples,0),restored.predict(s.units,s.samples,0))
        metadata["model_sha256"] = sha256(out/"tuner.json")
    metadata.update(info, seconds=time.perf_counter()-started, numpy=np.__version__,torch=str(torch.__version__),
                    parameters=sum(w.size+b.size for w,b in model.layers),scores=scores)
    with (out/"report.json").open("x",encoding="utf8") as f:
        json.dump(metadata,f,indent=2,allow_nan=False)
    for k,result in scores["summary"].items():
        print(k,"MAE cents",*(round(r["mean_abs"],2) for r in result.values()),
              "within",result["all"]["within50"],"/",result["all"]["frames"],"beats rule on",
              result["all"]["better"],"/",len(scores["cases"]))
    print("model",best,metadata["parameters"],"parameters", round(metadata["seconds"],1),"s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--seed", type=int, default=491)
    parser.add_argument("--steps", type=int, default=2400)
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.data.resolve()) or args.steps<1:
        parser.error("Use a fresh folder outside the pitch panel and a positive step count")
    torch.set_num_threads(1)
    run(args.data,args.out,args.steps,args.seed,args.frozen)
