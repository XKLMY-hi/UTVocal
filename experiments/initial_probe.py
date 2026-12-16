"""Independent audio-only Japanese onset test for 11 matched kana rows.

Fit only on NIT/PJS training songs. There are no score, lyric, pitch, time,
donor or speaker features. Inspecting the held waveform at the vowel
boundary requires a landmark, so a duration-only control is also reported.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn

from experiments import aligned_cache as cache
from utvocal import analysis_v2 as ac, japanese
from utvocal.dsp import HOP
from utvocal.provenance import sha256


ROWS = "ksnmthrgzbp"
VOWELS = "aiueo"
KANA = ("かきくけこ","さしすせそ","なにぬねの","まみむめも","たちつてと","はひふへほ",
        "らりるれろ","がぎぐげご","ざじずぜぞ","ばびぶべぼ","ぱぴぷぺぽ")
CANONICAL = {japanese.phones(k):i for i, row in enumerate(KANA) for k in row}
LEFT, RIGHT, JITTER = 28, 16, 4
OFFSETS = np.arange(-LEFT-JITTER, RIGHT+JITTER)
FORMAT = "utvocal.initial_probe.v1"


def events(phones):
    for x,y in zip(phones, phones[1:]):
        if x.stop != y.start:
            raise ValueError("Non-contiguous phones")
        key = (x.symbol,y.symbol)
        if key in CANONICAL:
            yield y.start, CANONICAL[key], y.symbol, (x.stop-x.start)/HOP


def cut(frames, samples):
    signals = np.asarray(frames)
    positions = np.asarray(samples)
    if (signals.ndim != 2 or signals.shape[1] != ac.CHANNELS or positions.ndim != 1
            or not np.issubdtype(positions.dtype, np.integer)):
        raise ValueError("Expected vowel landmarks in integer samples")
    index = np.rint(positions/HOP).astype(int)[:,None]+OFFSETS
    if index.min() < 0 or index.max() >= len(frames):
        raise ValueError("Provide sufficient context")
    return signals[index]


def features(x):
    """Relative log spectral shapes and local audibility, no pitch channel."""
    if x.ndim != 3 or x.shape[1:] != (len(OFFSETS), ac.CHANNELS) or not np.isfinite(x).all():
        raise ValueError("Expected finite acoustic windows")
    # Reference level is the loudest 20 ms in the whole region. This
    # avoids using the duration, peak position or a pitch-dependent gate.
    level = x[..., ac.LEVEL:ac.LEVEL+1]
    peak = np.sort(level, axis=1)[:, -4:].mean(1, keepdims=True)
    delta = (level-peak).clip(-1.2,.15)
    relative = (x[...,ac.BANDS][...,:9]-peak).clip(-1.5,.15)
    audible = np.clip(1.2+delta,0,.6)/.6
    other = np.concatenate(((x[..., ac.ENV]+.55)*audible, x[...,ac.STRENGTH:ac.STRENGTH+1],
                            x[...,ac.FLAT][...,:3]*audible), axis=-1)
    return np.concatenate((delta, relative, other), -1).astype(np.float32)


def source(rows):
    x, y, vowels, duration = [], [], [], []
    skipped = Counter()
    for r in rows:
        if r.singer not in ("nit","pjs","acv001"):
            raise ValueError("Unknown reference recordings")
        marks = []
        for a, v, letter, d in events(r.phones):
            if round(a/HOP) < -OFFSETS[0] or round(a/HOP)+OFFSETS[-1] >= len(r.frames):
                skipped[ROWS[v]] += 1
                continue
            marks.append(a)
            y.append(v)
            vowels.append(letter)
            duration.append(d)
        if marks:
            x.append(features(cut(r.frames, marks)))
    return np.concatenate(x), np.asarray(y), np.asarray(vowels), np.asarray(duration), dict(skipped)


def load(root, singers, split):
    if split == "train" and tuple(singers) != ("nit", "pjs"):
        raise ValueError("Train the probe only on the two authorized training partitions")
    return source(r for s in singers for r in cache.read(root/s,s,split))


class Net(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(dim,64,5,padding=2), nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64,64,5,padding=2), nn.BatchNorm1d(64), nn.GELU(), nn.AvgPool1d(2),
            nn.Dropout1d(.15), nn.Conv1d(64,80,5,padding=2), nn.BatchNorm1d(80), nn.GELU(),
            nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Dropout(.3), nn.Linear(320,len(ROWS)))

    def forward(self, x):
        return self.body(x.transpose(1,2))


def matrix(y, pred):
    c = np.zeros((len(ROWS),len(ROWS)), dtype=int)
    y, pred = np.asarray(y), np.asarray(pred)
    if (y.shape != pred.shape or y.ndim != 1 or not len(y)
            or min(y.min(), pred.min()) < 0 or max(y.max(),pred.max()) >= len(ROWS)):
        raise ValueError("Invalid class IDs")
    np.add.at(c,(y,pred),1)
    n = c.sum(1)
    return dict(n=len(y), correct=int(c.trace()), balanced=float((c.diagonal()[n>0]/n[n>0]).mean()),
                classes=int((n>0).sum()), confusion=c.tolist())


@torch.inference_mode()
def scores(net, x):
    net.eval()
    def window(d):
        return x[:, d:d+LEFT+RIGHT]
    return torch.stack([net(window(d)) for d in (0,2,4,6,8)]).mean(0)


class Probe:
    def __init__(self, doc, device):
        if (doc["format"] != FORMAT or doc["proof"]["script"] != sha256(Path(__file__))
                or doc["proof"]["analysis"] != sha256(Path(ac.__file__)) or doc["rows"] != ROWS):
            raise ValueError("Incompatible initial classifier")
        self.device = device
        self.mean = doc["mean"].numpy()
        self.scale = doc["scale"].numpy()
        self.net = Net(len(self.mean)).to(device)
        self.net.load_state_dict(doc["state"])
        self.duration = doc["duration"].numpy()
        self.spread = doc["spread"].numpy()

    @classmethod
    def read(cls, path, device):
        return cls(torch.load(path,map_location="cpu",weights_only=True),device)

    def classify(self, z):
        if (z.shape[1:] != (len(OFFSETS),len(self.mean)) or not np.isfinite(z).all()):
            raise ValueError("Invalid acoustic features")
        x = ((z-self.mean)/self.scale).clip(-5,5)
        out = torch.cat([scores(self.net,torch.from_numpy(b).to(self.device))
                         for b in np.array_split(x,1+len(x)//256)])
        return out.cpu().numpy()

    def timing(self, dur):
        x = np.log(np.maximum(.1, np.asarray(dur)))[:,None]
        return (-.5*((x-self.duration)/self.spread)**2-np.log(self.spread)).argmax(1)

    def report(self, batch):
        z, y, v, d, skipped = batch
        pred = self.classify(z).argmax(1)
        return dict(whole=matrix(y,pred), timing=matrix(y,self.timing(d)), skipped=skipped,
                    vowels={k:matrix(y[v == k],pred[v == k]) for k in VOWELS if (v == k).any()})


def fit(root, device, steps, seed):
    torch.manual_seed(seed)
    x,y,_,d,_ = load(root,("nit","pjs"),"train")
    vx,vy,_,_,_ = load(root,("nit","pjs"),"valid")
    mean = x.mean((0,1))
    scale = x.std((0,1)).clip(.08,None)
    prepare = lambda z:torch.from_numpy(((z-mean)/scale).clip(-5,5)).to(device)
    tr, valid = prepare(x), prepare(vx)
    t = torch.as_tensor(y,dtype=torch.long,device=device)
    n = np.bincount(y,minlength=len(ROWS))
    if not (n > 0).all() or steps < 1:
        raise ValueError("Training requires all 11 onset classes")
    rng = np.random.default_rng(seed)
    probs = 1./n[y]
    probs /= probs.sum()
    net = Net(len(mean)).to(device)
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.02)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
    best, state, summary = -1., None, []
    for step in range(1, steps+1):
        net.train()
        pick = torch.as_tensor(rng.choice(len(y),96,p=probs), device=device)
        offset = torch.randint(0,2*JITTER+1,(len(pick),1),device=device)
        ii = offset+torch.arange(LEFT+RIGHT,device=device)
        z = tr[pick[:,None],ii]
        z = z+.12*torch.randn_like(z[:,:1])+.035*torch.randn_like(z)
        z = nn.functional.dropout1d(z.transpose(1,2),.10).transpose(1,2)
        loss = nn.functional.cross_entropy(net(z),t[pick],label_smoothing=.04)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if step%100 == 0 or step == steps:
            metric = matrix(vy,scores(net,valid).argmax(1).cpu().numpy())
            accuracy = metric["balanced"]
            summary.append([step,accuracy])
            if accuracy > best:
                best = accuracy
                state = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
                chosen = step
            print(step,round(accuracy,4),flush=True)
    proof = dict(script=sha256(Path(__file__)), analysis=sha256(Path(ac.__file__)),
                 manifests={s:sha256(root/s/"index.json") for s in ("nit","pjs")})
    durations = [np.log(d[y == i]) for i in range(len(ROWS))]
    return dict(format=FORMAT, proof=proof, rows=ROWS, state=state, seed=seed, chosen=chosen,
                train=n.tolist(), validation=summary, mean=torch.from_numpy(mean),scale=torch.from_numpy(scale),
                duration=torch.tensor([float(a.mean()) for a in durations]),
                spread=torch.tensor([max(.1,float(a.std())) for a in durations]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=1900)
    p.add_argument("--seed",type=int,default=20261216)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    if a.out.exists() or a.out.resolve().is_relative_to(a.data.resolve()):
        p.error("Use a new experiment folder outside training data")
    torch.set_num_threads(1)
    tic = time.perf_counter()
    doc = fit(a.data,a.device,a.steps,a.seed)
    a.out.mkdir(parents=True,exist_ok=False)
    torch.save(doc,a.out/"probe.pt")
    meter = Probe.read(a.out/"probe.pt",a.device)
    report = {k:v for k,v in doc.items() if k not in ("state","mean","scale","duration","spread")}
    report["weights"] = sha256(a.out/"probe.pt")
    report["test"] = {}
    for s in ("nit","pjs","acv001"):
        report["test"][s] = r = meter.report(load(a.data,(s,),"test"))
        print(s,r["whole"]["n"],r["whole"]["balanced"],r["timing"]["balanced"],flush=True)
    report["seconds"] = time.perf_counter()-tic
    with (a.out/"probe.json").open("x",encoding="utf8") as f:
        json.dump(report,f,allow_nan=False)
