"""Check high-note profile rules against actual high-register *other* recordings.

The targets are human scales. Inputs are arpeggios one octave lower. There is
no time warping, neural residual, pitch-conditioned reclassifier, or audio export.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.sparse_carrier import SparseCarrier, projection
from experiments.timbre_panel import STYLES,TASKS,VOWELS,WINDOW
from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP,SR
from utvocal.pretrain import corpus,features
from utvocal.provenance import sha256


TARGET = (72,75,78)
NOTES = tuple(t-12 for t in TARGET)+TARGET
RULES = ("point","peak","cap","support","power","half","higher","all","full",*projection.RIDGE,"joint","gentle")
ADDITIONAL = ("straight","vibrato","breathy","belt")


@dataclass(frozen=True)
class Region:
    index: int
    hz: float
    controls: np.ndarray
    wave: np.ndarray
    source: str


def select(p):
    """One stable 80 ms window per recording and pitch bin; independent of errors."""
    if len(p)<WINDOW:
        return
    rows = np.lib.stride_tricks.sliding_window_view(p,WINDOW,axis=0)[::4].transpose(0,2,1)
    cents = rows[...,ac.PITCH]
    stable = ((rows[...,ac.STRENGTH].min(1)>=.9)&(rows[...,ac.LEVEL].min(1)>np.log(.015)/5)
              &(np.ptp(cents,1)<85))
    midi = 69+cents.mean(1)/100
    for note in NOTES:
        dev = abs(midi-note)
        ok = (dev<1.5)&stable
        if ok.any():
            i = int(np.argmin(np.where(ok,dev,np.inf)))
            yield note,i*4,440*2**(float(midi[i]-69)/12)


def inputs(data,folder,styles=STYLES):
    meta,pcm,frames = features.load(data,folder,verify=False,full=True)
    table = json.loads((folder/"features.json").read_text(encoding="utf8"))
    if sha256(folder/"frames.f32")!=table["features_sha256"]:
        raise ValueError("Cache hash mismatch")
    groups = defaultdict(list)
    recording_task = {}
    for item in meta["items"]:
        if item["split"]=="test" or not item["family"].startswith("vocalset/female"):
            continue
        if (item["task"] not in TASKS or item["style"] not in styles or item["rail_fraction"]>.001
                or item["vowel"] not in tuple(VOWELS)):
            continue
        singer = item["family"].split("/")[1]
        if singer in corpus.TEST:
            raise ValueError("Test singer in development set")
        key = item["source_sha256"]
        if recording_task.setdefault(key,item["task"])!=item["task"]:
            raise ValueError("Overlapping scale and arpeggio recordings")
        sl = slice(item["start"],item["start"]+item["blocks"])
        p = frames[sl].reshape(-1,ac.CHANNELS)
        selected = list(select(p))
        if not selected:
            continue
        x = pcm[sl].reshape(-1)
        if corpus.digest(x)!=item["pcm_sha256"]:
            raise ValueError("PCM mismatch")
        for note,index,hz in selected:
            cut = slice(index,index+WINDOW)
            region = Region(index,hz,p[cut].copy(),x[index*HOP:(index+WINDOW)*HOP].copy(),key)
            groups[item["task"],singer,item["vowel"],note].append(region)
    return groups


def amplitudes(wave,hz,n):
    """Integrate raw harmonic power in disjoint bands on the observed grid."""
    if len(wave)!=WINDOW*HOP or not np.isfinite(wave).all() or hz<=0 or n*hz>=SR/2:
        raise ValueError("Invalid stable region or harmonic grid")
    f = np.fft.rfftfreq(8192,1/SR)
    q = abs(np.fft.rfft(wave*np.hanning(len(wave)),n=8192))**2
    orders = f/hz
    bins = np.rint(orders).astype(int)
    keep = (abs(orders-bins)<.4)&(bins>=1)&(bins<=n)
    power = np.bincount(bins[keep],weights=q[keep],minlength=n+1)[1:]
    return normalize(power)


def normalize(power):
    db = 10*np.log10(power/np.maximum(power.max(-1,keepdims=True),1e-20)+1e-7)
    return db-db.mean(axis=-1,keepdims=True)


def reference(values,n):
    return np.mean([amplitudes(r.wave,r.hz,n) for r in values],0)


@torch.inference_mode()
def curves(carrier,values,n,hz):
    p = torch.tensor(np.stack([r.controls for r in values]))
    target = torch.full_like(p[...,:1],hz)
    result = {}
    for rule in RULES:
        carrier.rule = rule
        amplitude = carrier.profile(p,target)[...,:n]
        power = (2*amplitude).exp().mean(1).numpy()
        result[rule] = normalize(power).mean(0)
    return result


def compare(vector,refs,i):
    d = abs(vector-refs).mean(-1)
    return dict(hit=bool(d.argmin()==i and (d==d.min()).sum()==1),
                margin=float(np.delete(d,i).min()-d[i]))


def view(groups,note,*,require_natural=True):
    # Native arpeggios are an extra control in the standard set. Some of the
    # additional exercises have no high arpeggios at all.
    names = sorted({k[1] for k in groups})
    keys = [(TASKS[0],note-12),(TASKS[1],note)]
    if require_natural:
        keys.append((TASKS[0],note))
    singers = [s for s in names if all((t,s,v,k) in groups for v in VOWELS for t,k in keys)]
    if len(singers)<2:
        return []
    hz = 440.*2**((note-69)/12)
    # Even a +150 cent take stays below the upper correction transition at 3.8 kHz.
    n = int(3800/(hz*2**(1.5/12)))
    refs = np.array([[reference(groups[TASKS[1],s,v,note],n) for v in VOWELS] for s in singers])
    carrier = SparseCarrier(True)
    rows = []
    for i,s in enumerate(singers):
        for j,v in enumerate(VOWELS):
            low = groups[TASKS[0],s,v,note-12]
            native = groups[TASKS[0],s,v,note] if require_natural else []
            converted = curves(carrier,low,n,hz)
            if native:
                converted["natural"] = reference(native,n)
            scores = {}
            for key,x in converted.items():
                delta = x-refs[i,j]
                scores[key] = dict(mae_db=float(abs(delta).mean()),
                                   h1h2_bias_db=float(delta[0]-delta[1]),
                                   vowel=compare(x,refs[i],j),singer=compare(x,refs[:,j],i))
            def provenance(values):
                return [dict(source=r.source,index=r.index,hz=r.hz) for r in values]
            rows.append(dict(note=note,harmonics=n,singer=s,vowel=v,singers=singers,
                             input=provenance(low),natural=provenance(native),
                             reference=provenance(groups[TASKS[1],s,v,note]),scores=scores))
    return rows


def summarize(rows):
    def stats(key):
        a = np.array([r["scores"]["point"]["mae_db"] for r in rows])
        scores = [r["scores"][key] for r in rows]
        b = np.array([r["mae_db"] for r in scores])
        delta = [r["h1h2_bias_db"] for r in scores]
        return dict(mae_db=float(b.mean()),mean_delta_db=float((b-a).mean()),better=int((b<a).sum()),
                    h1h2_mae=float(np.mean(np.abs(delta))),h1h2_bias=float(np.mean(delta)),
                    vowel=sum(s["vowel"]["hit"] for s in scores),
                    singer=sum(s["singer"]["hit"] for s in scores))
    return dict(n=len(rows),singers=sorted({r["singer"] for r in rows}),
                systems={k:stats(k) for k in rows[0]["scores"]})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--features",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--additional-styles",action="store_true")
    args = parser.parse_args()
    if args.out.exists() or any(args.out.resolve().is_relative_to(p.resolve()) for p in (args.data,args.features)):
        parser.error("Use a fresh report outside both stores")
    torch.set_num_threads(1)
    styles = ADDITIONAL if args.additional_styles else STYLES
    panel = inputs(args.data,args.features,styles)
    cases = [r for t in TARGET for r in view(panel,t,require_natural=not args.additional_styles)]
    if not cases:
        raise ValueError("Incomplete reference grid")
    table = {"all":summarize(cases)}
    for t in TARGET:
        selected = [r for r in cases if r["note"]==t]
        table[str(t)] = summarize(selected) if selected else dict(n=0,singers=[],systems={})
    for k,stats in table.items():
        print(k,stats["n"],stats["singers"])
        for key,x in stats["systems"].items():
            print(key,round(x["mae_db"],3),round(x["h1h2_mae"],3),x["vowel"],x["singer"])
    report = dict(corpus=sha256(args.data/"corpus.json"),features=sha256(args.features/"features.json"),
                  script=sha256(Path(__file__)),carrier=sha256(Path(__file__).with_name("sparse_carrier.py")),
                  projection=sha256(Path(projection.__file__)),styles=styles,summary=table,cases=cases)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(report,f,allow_nan=False,indent=2)
