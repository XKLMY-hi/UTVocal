"""Local audio-only consonant audit at written beats of complete Japanese songs.

The classifier was fitted once to two real training singers. It never sees
a score, F0 track, singer, duration or label. The location of its input window
is consequential, so show the same written beat for every system and report
the predicted nucleus separately. No training or fitting on a voicebank.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import initial_probe as ip,svs_score_audio as bench,svs_song_vowels as vowel
from utvocal import analysis_v2 as ac,score_commands
from utvocal.dsp import HOP
from utvocal.provenance import sha256
from utvocal.svs import runtime,artifact
from utvocal.voicebank import scan


def locations(items,marks):
    use = [(i,ip.CANONICAL[(m.initial,m.nucleus)]) for i,m in enumerate(items)
           if (m.initial,m.nucleus) in ip.CANONICAL]
    if not use:
        raise ValueError("No eligible written syllables")
    index,y = np.asarray(use).T
    beat = np.array([m.start for m in items])[index]
    return y,dict(beat=beat,nucleus=marks[index,1])


def windows(p,centers):
    # Constant silence is valid context at a file boundary. Never wrap.
    x = np.rint(centers/HOP).astype(int)[:,None]+ip.OFFSETS
    cut = p[x.clip(0,len(p)-1)].copy()
    mask = (x<0)|(x>=len(p))
    cut[mask] = 0.
    cut[mask,ac.LEVEL] = cut[mask,ac.BANDS] = np.log(1.e-6)/5.
    return cut


def summarize(segments):
    y,logits = map(np.concatenate,zip(*segments))
    rank = np.argsort(-logits,axis=-1)
    r = ip.matrix(y,rank[:,0])
    r.update(top3=int((rank[:,:3]==y[:,None]).any(1).sum()),accuracy=r["correct"]/len(y))
    c = np.asarray(r["confusion"])
    r["by_row"] = {k:[int(c[i,i]),int(c[i].sum())] for i,k in enumerate(ip.ROWS)}
    return r


@torch.inference_mode()
def run(a):
    torch.set_num_threads(2)
    v = runtime.Engine(a.model,device=a.device)
    meter = ip.Probe.read(a.probe,a.device)
    _,deny = bench.templates(a.archive)
    _,sources = bench.local.reference(a.baseline,a.support,a.archive)
    profiles = bench.local.profiles(v,a.tyc,sources,deny)
    if a.classic:
        inv = scan(a.tyc)
    records,totals,assets = {},defaultdict(list),set()
    start = time.perf_counter()
    for sp in ("nit","pjs"):
        scores,_ = getattr(bench.songs,sp+"_inputs")(getattr(a,sp),a.split)
        targets = {r.key:r for r in bench.cache.read(a.data/sp,sp,a.split)}
        if "known" in a.voices:
            profiles["known"],_ = vowel.reference(a.data,sp,v)
        for key,items in scores.items():
            s = bench.sheet(items)
            state = v.preview(s)
            if state["lead"] or (sp,key) in records:
                raise ValueError("Expected a unique score with room for consonants")
            y,marks = locations(items,v.timing.predict(items))
            voice_data = {}
            # Read the target frames only after generating the complete notes.
            for name in a.voices:
                v.set_profile(profiles[name])
                prediction = v.prepare(s,state)
                sound = v.synthesize(prediction)
                voice_data[name] = ac.analyze(np.pad(sound,(0,-len(sound)%(4*HOP))),version=ac.REFINED)
                if name=="all":
                    voice_data["controls"] = prediction.controls
            if a.classic:
                x,info = bench.classic(a,inv,s,np.asarray(state["cents_from_A4"],np.float32))
                assets.update(info["sources"])
                if assets&deny:
                    raise ValueError("Use disjoint support and evaluation material")
                voice_data["classic"] = ac.analyze(np.pad(x,(0,-len(x)%(4*HOP))),version=ac.REFINED)
            voice_data["human"] = targets[key].frames
            records[sp,key] = {}
            for name,p in voice_data.items():
                for center,t in marks.items():
                    label = name+"/"+center
                    logits = meter.classify(ip.features(windows(p,t)))
                    if not np.isfinite(logits).all() or logits.shape!=(len(y),len(ip.ROWS)):
                        raise ValueError("Unrecognized classifier output")
                    totals[label].append((y,logits))
                    records[sp,key][label] = dict(n=len(y),correct=int((logits.argmax(1)==y).sum()))
            print(sp,key,len(y),round(time.perf_counter()-start,2),flush=True)
    if len(records)!={"valid":19,"test":21}[a.split]:
        raise ValueError("Incomplete independent scores")
    return dict(format="utvocal.svs.diction.v1",split=a.split,script=sha256(Path(__file__)),
                probe=sha256(a.probe),measurement=sha256(Path(ip.__file__)),
                source={k:sha256(a.data/k/"index.json") for k in ("nit","pjs")},
                system=sha256(a.model/artifact.MANIFEST),bank_wavs=len(sources),classic_wavs=len(assets),
                classic_tools=[sha256(a.engine),sha256(a.wavtool)] if a.classic else None,
                credit=bench.paired_voice.CREDIT,rows=ip.ROWS,
                songs={sp+"/"+k:v for (sp,k),v in records.items()},
                summary={k:summarize(g) for k,g in totals.items()})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key,default in dict(data="data/joint-A",nit="data/performance23",pjs="data/raw/pjs",
            probe="outputs/initial/A/probe.pt",tyc="data/tyc",archive="data/raw/tyc-study/unofficial.zip",
            engine="D:/UTAU/resampler.exe",wavtool="D:/UTAU/wavtool.exe",
            baseline="outputs/initial/A/original-A.json",support="outputs/initial/A/paired-A.json").items():
        p.add_argument("--"+key,type=Path,default=Path(default))
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--split",choices=("valid","test"),default="valid")
    p.add_argument("--classic",action="store_true")
    p.add_argument("--voices",choices=("all","known","generic","single"),nargs="+",default=["all"])
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json" or len(a.voices)!=len(set(a.voices))
            or any(a.out.resolve().is_relative_to(z.resolve()) for z in (a.data,a.model,a.tyc,a.nit,a.pjs))):
        p.error("Use distinct conditions and a fresh local output")
    result = run(a)
    score_commands.save_report(a.out,result)
    for name,r in result["summary"].items():
        print(name,r["correct"],r["top3"],r["n"],round(r["balanced"],4))
