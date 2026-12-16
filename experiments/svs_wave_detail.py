"""Independent singing texture checks on 386 validation recordings.

Known held-out acoustic controls are supplied to the vocoder. This measures
how it transports a performance, never how well it can invent or interpret one.
Select a deterministic 1.2 s excerpt from each recording, with no reuse of
the official short validation window coordinates or training draws.
"""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import svs_ablation_panel as trials
from utvocal import analysis_v2 as ac,score_commands
from utvocal.dsp import HOP
from utvocal.provenance import sha256
from utvocal.svs import artifact,checks,storage,training


DB = 100./np.log(10.)
LENGTH = 240


def examples(data):
    store = training.load_corpus(data,checks.recipe("pretrain"),controls_only=True)
    if store.sha!=trials.study.INDEX:
        raise ValueError("Different validation corpus")
    path = data/storage.AUDIO
    if path.resolve(strict=True)!=data.resolve()/storage.AUDIO:
        raise ValueError("Use the original local PCM store")
    wave = np.memmap(path,dtype="<f4",mode="r",shape=(len(store.features),HOP))
    keys = set()
    rows = [r for r in store.rows if r["split"]=="valid" and r["domain"] in ("nit","pjs","vocalset")]
    if len(rows)!=386 or min(r["frames"] for r in rows)<LENGTH:
        raise ValueError("Missing validation examples")
    for i,r in enumerate(rows):
        a,b = r["start"],r["start"]+r["frames"]
        if r["pcm"] in keys or hashlib.sha256(wave[a:b]).hexdigest()!=r["pcm"]:
            raise ValueError("Repeated or changed waveform")
        keys.add(r["pcm"])
        rng = np.random.default_rng([8851,i])
        # Pick the first nonempty excerpt. Use neither a model output nor F0.
        choices = rng.integers(a,b-LENGTH+1,size=12)
        voiced = [np.mean(store.features[j:j+LENGTH,ac.LEVEL]>-1.15) for j in choices]
        k = next((m for m,u in enumerate(voiced) if u>=.65),int(np.argmax(voiced)))
        j = choices[k]
        label = r["style"].split("/")[-1] if r["domain"]=="vocalset" else r["domain"]
        yield (i,r["voice"],label,store.features[j:j+LENGTH],wave[j:j+LENGTH].reshape(-1))


def metric(x,y,truth,pred):
    """Keep weak, noisy and aperiodic singing, including missed detections."""
    if (x.shape!=y.shape or x.shape!=(LENGTH,ac.CHANNELS) or pred.shape!=truth.shape or
            not np.isfinite(pred).all() or not np.isfinite(y).all()):
        raise ValueError("Incomplete waveform")
    x,y = x[8:-8].astype(float),y[8:-8].astype(float)
    a = x[:,ac.LEVEL]>-1.15
    v = a&(x[:,ac.STRENGTH]>.8)
    ok = v&(y[:,ac.STRENGTH]>.6)&(y[:,ac.LEVEL]>-1.15)
    err = abs(x[:,ac.PITCH]-y[:,ac.PITCH])
    result = dict(samples=1,voiced=int(v.sum()),detected=int(ok.sum()),
                  hit=int((ok&(err<=50.)).sum()),over=int((abs(pred)>1.).sum()))
    if a.any():
        result["level_db"] = float(np.abs(x[a,ac.LEVEL]-y[a,ac.LEVEL]).mean()*DB)
        result["voicing"] = float(abs(x[a,ac.STRENGTH]-y[a,ac.STRENGTH]).mean())
        result["flatness"] = float(abs(x[a,ac.FLAT]-y[a,ac.FLAT]).mean())
        db = (x[a,ac.BANDS]-y[a,ac.BANDS])*DB
        result["bands_db"] = float(abs(db).mean())
        result["upper_db"] = float(abs(db[:,6:]).mean())
        # Relative short-time crest factor, insensitive to overall gain.
        def crest(signal):
            z = signal[8*HOP:-8*HOP].reshape(-1,8*HOP).astype(float)
            return 10.*np.log10((z*z).max(-1).clip(1.e-12)/(z*z).mean(-1).clip(1.e-12))
        result["crest_db"] = float(abs(crest(truth)-crest(pred)).mean())
    if v.any():
        d = x[v,ac.ENV]-y[v,ac.ENV]
        result["envelope_db"] = float(abs(d-d.mean(-1,keepdims=True)).mean()*DB)
    adjacent = v[2:]&v[:-2]
    if adjacent.sum()>=5:
        def motion(z):
            env = z[:,ac.ENV]
            diff = (env[2:]-env[:-2])[adjacent]
            return float(abs(diff-diff.mean(1,keepdims=True)).mean()*DB)
        result.update(actual=motion(x),movement=motion(y))
        result["motion_gap"] = abs(result["actual"]-result["movement"])
    return result


def summarize(rows):
    result = {}
    for key in sorted(set().union(*rows)):
        values = [r[key] for r in rows if key in r]
        result[key] = sum(values) if type(values[0]) is int else float(np.mean(values))
    return result


@torch.inference_mode()
def evaluate(a):
    torch.set_num_threads(2)
    start = time.perf_counter()
    device = torch.device(a.device)
    inputs = list(examples(a.data))
    by_name,proof = {},{}
    for f in a.probe:
        tag = f.parent.name+"/"+f.stem
        by_name[tag],proof[tag] = trials.load_probe(f,device)
    for f in a.model:
        pair = artifact.read(f)
        if pair.metadata["data"]!=trials.study.INDEX:
            raise ValueError("Different training set")
        tag = f.parent.name if f.name=="inference" else f.name
        by_name[tag] = pair.generator.eval().to(device)
        proof[tag] = dict(model=sha256(f/artifact.MANIFEST),selection=pair.metadata["selection"]["wave"])
    if len(by_name)!=len(a.model)+len(a.probe):
        raise ValueError("Non-unique labels")
    measurements = {}
    print("Validated",len(inputs),"excerpts",round(time.perf_counter()-start,2),flush=True)
    for k,model in by_name.items():
        by_voice,by_style = defaultdict(list),defaultdict(list)
        for i in range(0,len(inputs),8):
            samples = inputs[i:i+8]
            controls = torch.as_tensor(np.stack([r[3] for r in samples]),device=device)
            pitch = controls[...,ac.PITCH:ac.PITCH+1]
            result = model.synthesize_controls(controls,pitch,seed=8851+i).cpu().numpy()
            for (_,voice,style,x,wav),signal in zip(samples,result,strict=True):
                y = ac.analyze(signal,version=ac.REFINED)
                row = metric(x,y,wav,signal)
                by_voice[voice].append(row)
                by_style[style].append(row)
        voices = {s:summarize(v) for s,v in by_voice.items()}
        styles = {s:summarize(v) for s,v in by_style.items()}
        total = summarize(list(voices.values()))
        print(k,round(time.perf_counter()-start,1),{m:round(v,4) for m,v in total.items()},flush=True)
        measurements[k] = dict(total=total,voices=voices,styles=styles)
    return dict(format="utvocal.svs.wave_detail.v1",data=trials.study.INDEX,proof=proof,script=sha256(Path(__file__)),
                device=a.device,acoustics_supplied=True,samples=len(inputs),frames=LENGTH,measurements=measurements)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/svs-A"))
    p.add_argument("--probe",type=Path,action="append",default=[])
    p.add_argument("--model",type=Path,action="append",default=[])
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    if (not (a.model or a.probe) or a.out.exists() or a.out.suffix.lower()!=".json" or
            any(a.out.resolve().is_relative_to(s.resolve()) for s in (a.data,*a.model,*(f.parent for f in a.probe)))):
        p.error("Use distinct checkpoint labels and a new local aggregate report")
    score_commands.save_report(a.out,evaluate(a))
