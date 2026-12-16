"""Matched pitch, brightness, H1-H2, air, level and resonance tests. No audio export."""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.check_pitch import track
from experiments.compare_vowels_v2 import GROUPS, results
from experiments.factorial_pitch import PEAKS,fixture,response
from experiments.numeric_audit import REST,descriptor,pitch_stats
from experiments.worldline_reference import verify_panel
from utvocal.dsp import HOP,SR
from utvocal.expression import Expression,NAMES,Gesture
from utvocal.inference import load_audio
from utvocal.phrase import PhraseRenderer
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.score import Note,Score
from utvocal.voicebank import resolve_entry


def arms():
    values = {"neutral":{}}
    for key in NAMES:
        for code in (-1,1):
            values[f"{key}/{code}"] = {key:code}
    for a in (-1,1):
        for b in (-1,1):
            values[f"pair/{a}/{b}"] = dict(tension=a,pressure=b)
    return values


def rms_db(x):
    return float(10*np.log10(np.mean(x.astype(float)**2)+1e-16))


def measures(y,hz):
    n = min(len(y)//2,SR//10)
    start = (len(y)-n)//2
    mid = y[start:start+n].astype(float)
    win = mid*np.hanning(n)
    fft = np.fft.rfft(win,n=8192)
    power = np.abs(fft)**2
    f = np.fft.rfftfreq(8192,1./SR)
    def db(sel):
        return float(10*np.log10(power[sel].sum()+1e-16))
    upper = (f>2300)&(f<5000)
    lower = (f>120)&(f<1200)
    valid = (f>800)&(f<5800)
    far = np.abs(f-np.rint(f/hz)*hz)>max(40.,hz*.15)
    first = np.arange(1,3)[:,None]
    h1,h2 = abs(np.exp(2j*np.pi*hz*np.arange(n)/SR*first)@win)
    return dict(rms=rms_db(mid),attack=rms_db(y[:SR//20])-rms_db(mid),
                bright=db(upper)-db(lower), h1h2=float(20*np.log10((h1+1e-9)/(h2+1e-9))),
                off_grid=db(far&valid)-db(valid),
                air=db((f>6800)&(f<16000))-db(f<6000),
                center=float((power[valid]*f[valid]).sum()/(power[valid].sum()+1e-16)))


def direction(rows):
    """First-order changes and cross-talk with all other values held at neutral."""
    metrics = rows[0]["scores"]["neutral"]["acoustic"].keys()
    out = {}
    for axis in NAMES:
        values = {}
        for measure in metrics:
            def col(name):
                return np.asarray([r["scores"][name]["acoustic"][measure] for r in rows])
            low,base,high = col(axis+"/-1"),col("neutral"),col(axis+"/1")
            delta = high-low
            values[measure] = dict(low=float(np.median(low-base)),high=float(np.median(high-base)),
                                   median=float(np.median(delta)),p10=float(np.percentile(delta,10)),
                                   p90=float(np.percentile(delta,90)),up=int((delta>0).sum()),
                                   down=int((delta<0).sum()),strict_up=int(((low<base)&(base<high)).sum()),
                                   strict_down=int(((low>base)&(base>high)).sum()))
        out[axis] = values
    return out


def factorial(rows):
    effect = {}
    for measure in ("bright","h1h2","rms"):
        def arm(a,b):
            return np.asarray([r["scores"][f"pair/{a}/{b}"]["acoustic"][measure] for r in rows])
        a,b,c,d = arm(-1,-1),arm(-1,1),arm(1,-1),arm(1,1)
        values = {}
        for name,change in (("tension",(c+d-a-b)/2),("pressure",(b+d-a-c)/2),("interaction",(a+d-b-c)/2)):
            values[name] = dict(median=float(np.median(change)),absolute=float(np.median(abs(change))),
                                abs_p95=float(np.percentile(abs(change),95)))
        effect[measure] = values
    return effect


def summarize(rows):
    out = {}
    for name in rows[0]["scores"]:
        panel = [r["scores"][name] for r in rows]
        counts = {key:sum(item["pitch"][key] for item in panel) for key in ("frames","within_50","octave_errors")}
        counts["peak"] = max(r["peak"] for r in panel)
        counts["over_one"] = sum(r["peak"]>1 for r in panel)
        counts["vowel"] = sum(v["retrieval"][name]["hit"] for v in rows)
        out[name] = counts
    return dict(n=len(rows),totals=out,effects=direction(rows),factorial=factorial(rows))


@torch.inference_mode()
def score_units(renderer,source,*,technique_cases=None,technique_models=None,technique_factory=None,
                template_keys=None):
    rows = list(verify_panel(source))
    if source["panel"]!="ksnm" and technique_cases is None:
        raise ValueError("Use only the vowel development panel")
    variants = arms() if technique_cases is None else technique_cases
    samples = []
    for layer in dict.fromkeys(r["layer"] for r in rows):
        groups = []
        vectors = defaultdict(lambda:defaultdict(list))
        for item in (r for r in rows if r["layer"]==layer):
            ctx = item["ctx"]
            entry = resolve_entry(renderer.report,item["alias"])
            path = renderer.bank/entry["wav"]
            if (sha256(path)!=item["sha256"] or entry["start_sample"]!=item["start"]
                    or entry["end_sample"]!=item["stop"]):
                raise ValueError("Source mismatch")
            raw = load_audio(path,start=item["start"],stop=item["stop"])
            pre,midi = item["pre"],item["midi"]
            if ctx=="V":
                vectors["raw"]["V"].append(descriptor(raw[pre:]))
                continue
            note = Note("?"+item["alias"],midi,REST+pre,REST+len(raw))
            score = Score((note,),note.end+REST)
            phrase = renderer.prepare(score,flat=True)
            if phrase.lead or phrase.units[0].start!=REST or phrase.units[0].entry!=entry:
                raise ValueError("Different source or timeline")
            if technique_cases is not None:
                # The audit forces a specific register via an exact alias.
                # Restore the verified lyric on the prepared unit so prompts
                # see the same CV as a normally resolved UST would supply.
                from utvocal.techniques import Techniques
                token = GROUPS[source["panel"]][ctx][item["label"]]
                if item["alias"] != f"- {token}{layer}":
                    raise ValueError("Unexpected explicit CV alias")
                note = replace(note, lyric=token)
                score = Score((note,), score.samples)
                phrase = replace(phrase, units=(replace(phrase.units[0], note=note),))
            expected = phrase.pitch.copy()
            hz = 440*2**((midi-69)/12)
            tests = {}
            for name,settings in variants.items():
                if technique_cases is None:
                    expr = Expression.compile(score,phrase.lead,settings)
                    y = renderer.render(phrase,expression=expr)
                else:
                    factory = technique_factory or Techniques
                    prompts = factory(score, phrase.lead, settings, **technique_models)
                    y = renderer.render(phrase, techniques=prompts)
                if not np.array_equal(expected,phrase.pitch) or len(y)!=phrase.samples or y[:REST].any() or y[-REST:].any():
                    raise ValueError("Unexpected pitch edit, length or rest leakage")
                active = y[note.start:note.end]
                tests[name] = dict(acoustic=measures(active,hz),pitch=pitch_stats(track(active,max_hz=1200),hz),
                                   peak=float(np.max(abs(y))))
                vectors[name][ctx].append(descriptor(active))
            groups.append(dict(**item,scores=tests))
        tables = {n:results(vectors["raw"]["V"],vectors[n]) for n in variants}
        for row in groups:
            row["retrieval"] = {k:v[row["ctx"]][row["label"]] for k,v in tables.items()}
        if technique_cases is not None:
            for context in vectors["neutral"]:
                by_style = {}
                against_neutral = {}
                reference = np.mean([matrix for k, matrix in vectors["neutral"].items() if k != context], axis=0)
                for name in variants:
                    # No query participates in its own reference. Templates
                    # are different from the original isolated-vowel test.
                    reference_key = template_keys[name] if template_keys else name
                    remaining = [matrix for k, matrix in vectors[reference_key].items() if k != context]
                    ref = np.mean(remaining, axis=0)
                    by_style[name] = results(ref, {context:vectors[name][context]})[context]
                    against_neutral[name] = results(reference, {context:vectors[name][context]})[context]
                for row in groups:
                    if row["ctx"] == context:
                        row["same_style"] = {k:v[row["label"]] for k,v in by_style.items()}
                        row["neutral_style"] = {k:v[row["label"]] for k,v in against_neutral.items()}
        samples.extend(groups)
        renderer.sources.clear()
        print(layer,len(samples),flush=True)
    return samples


@torch.inference_mode()
def resonances(codec):
    """Read commanded formant scale from the *waveform*, with F0 fixed."""
    cases = []
    for i,peaks in enumerate(PEAKS):
        for hz in (180,220,270,320,360):
            x = fixture(hz,peaks,-6,59)
            packet = codec.encode(x)
            p,r,q = codec.prepare(packet)
            target = torch.full_like(p[...,:1],1200*np.log2(hz/440))
            scales = np.linspace(-350.,350.,281)
            freq = np.arange(hz,4000,hz)
            expected = np.stack([response(freq/2**(d/1200),peaks,-6) for d in scales])
            expected -= expected.mean(1,keepdims=True)
            scores = {}
            for k in (-1,0,1):
                levels = torch.zeros(1,p.size(1),len(NAMES),device=p.device)
                levels[...,NAMES.index("gender")] = k
                cmd = Gesture(levels,levels[...,:1],tuple(n=="gender" for n in NAMES),0)
                signal = codec.render(r,p,target,q,codec.upper(packet),gesture=cmd)[0].cpu().numpy()
                mid = signal[len(signal)//2-SR//20:len(signal)//2+SR//20].astype(float)
                mag = abs(np.fft.rfft(mid*np.hanning(len(mid))))
                lines = 20*np.log10(mag[freq//10]+1e-12)
                lines -= lines.mean()
                error = np.mean((expected-lines)**2,axis=1)
                scores[str(k)] = float(scales[np.argmin(error)])
            cases.append(dict(filter=i,hz=hz,estimate=scores))
    values = np.array([[r["estimate"][str(k)] for k in (-1,0,1)] for r in cases])
    return dict(cases=cases,median=np.median(values,axis=0).tolist(),
                increasing=int((np.diff(values,axis=1)>0).all(1).sum()),n=len(cases))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank",type=Path,default=Path("data/tyc"))
    parser.add_argument("--vowels",type=Path)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--retune-upper",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.bank.resolve()):
        parser.error("Choose a new report outside the voicebank")
    torch.set_num_threads(2)
    codec = V2Codec(args.checkpoint,args.device,retune_upper=args.retune_upper)
    fit = resonances(codec)
    print("resonances",fit["median"],fit["increasing"],"/",fit["n"],flush=True)
    record = dict(checkpoint=codec.checkpoint,mode=codec.mode,retune_upper=args.retune_upper,
                  torch=str(torch.__version__),device=args.device,numpy=np.__version__,
                  resonances=fit,curves=arms())
    if args.vowels:
        panel = json.loads(args.vowels.read_text(encoding="utf8"))
        rows = score_units(PhraseRenderer(args.bank,codec),panel)
        summary = summarize(rows)
        record.update(panel_sha256=sha256(args.vowels),cases=rows,summary=summary)
        print(summary["factorial"],flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(record,f,ensure_ascii=False,indent=2,allow_nan=False)
