"""Waveform-level five-axis and pitch-separation checks for score synthesis.

Only static voice parameters, generated musical events and scalar expression
commands enter the score tests. Separate analytic filters provide known peaks
for measuring the resonance shift. No listening preference is inferred.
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

from experiments import expression_probe as axes,numeric_audit as audit
from utvocal import acoustic as am,analysis_v2 as ac,articulation as art,expression as expr
from utvocal import japanese,score,score_commands
from utvocal.dsp import SR
from utvocal.provenance import sha256
from utvocal.svs import artifact,balance,runtime


INITIALS = ("k","s","n","m")
PITCHES = (52,56,60,64,68,72,76,80)


def phrase(initial,midi):
    rows = []
    for j,vowel in enumerate("aiueo"):
        name = initial+vowel
        lyric = japanese.KANA["shi" if name=="si" else name]
        start = (5+j*17)*SR//20
        rows.append(score.Note(lyric,midi,start,start+3*SR//5))
    return score.Score(tuple(rows),rows[-1].end+SR//5)


@torch.inference_mode()
def resonances(v):
    """Infer effective resonance stretch from the generated harmonics."""
    rows = []
    for i,peaks in enumerate(axes.PEAKS):
        for hz in (180,220,270,320,360):
            signal = axes.fixture(hz,peaks,-6,59)
            p = ac.analyze(signal,version=ac.REFINED)
            p = torch.as_tensor(balance.match(p,v.balance),device=v.device)[None]
            cents = torch.full_like(p[...,:1],1200.*np.log2(hz/440.))
            grid = np.arange(-350.,350.1,2.5)
            freq = np.arange(hz,4000,hz)
            reference = np.stack([axes.response(freq/2**(d/1200),peaks,-6) for d in grid])
            reference -= reference.mean(1,keepdims=True)
            shifts = []
            for amount in (-1,0,1):
                levels = torch.zeros(1,p.size(1),len(expr.NAMES),device=p.device)
                levels[...,expr.GENDER] = amount
                prompt = expr.Gesture(levels,levels[...,:1],tuple(n=="gender" for n in expr.NAMES),0)
                y = v.wave.synthesize_controls(p,cents,gesture=prompt)[0].cpu().numpy()
                mid = y[len(y)//2-SR//20:len(y)//2+SR//20].astype(float)
                spectrum = np.abs(np.fft.rfft(mid*np.hanning(len(mid))))
                amplitudes = 20.*np.log10(spectrum[freq//10]+1.e-12)
                amplitudes -= amplitudes.mean()
                shifts.append(float(grid[np.argmin(np.mean((reference-amplitudes)**2,axis=1))]))
            rows.append(dict(filter=i,hz=hz,shifts=shifts))
    values = np.array([r["shifts"] for r in rows])
    return dict(cases=rows,n=len(rows),increasing=int((np.diff(values,axis=1)>0.).all(1).sum()),
                median=np.median(values,axis=0).tolist())


def flat(v,sheet):
    original = v.prepare(sheet)
    if original.plan.lead:
        raise ValueError("The isolated note fixture has leading silence")
    pitch = score.pitch_plan(am.units(art.from_score(sheet)),sheet.samples,0,flat=True)
    return original.with_pitch(pitch)


def measure(v,pitches=PITCHES):
    variants = axes.arms()
    result = []
    tic = time.perf_counter()
    for midi in pitches:
        hz = 440.*2**((midi-69.)/12.)
        observations,vectors = {},defaultdict(dict)
        for c in INITIALS:
            s = phrase(c,midi)
            pred = flat(v,s)
            unchanged = pred.controls.copy()
            curves = pred.plan.pitch.copy()
            for key,values in variants.items():
                state = expr.Expression.compile(s,0,values)
                y = v.synthesize(pred,expression=state)
                if (not np.array_equal(pred.controls,unchanged) or not np.array_equal(pred.plan.pitch,curves)
                        or y.shape!=(s.samples,) or not np.isfinite(y).all() or y[-SR//10:].any()):
                    raise ValueError("Expression editing changed the clock, controls or rests")
                cols = []
                for i,(onset,note) in enumerate(zip(pred.nuclei,s.notes,strict=True)):
                    # Match vowel interior positions for a given context and pitch.
                    right = min(note.end-SR//20,onset+2*SR//5)
                    if right-onset<SR//4:
                        raise ValueError("Short expression window")
                    active = y[onset:right]
                    region = active[SR//20:-SR//20]
                    stats = dict(acoustic=axes.measures(active,hz),
                                 pitch=audit.pitch_stats(axes.track(region,max_hz=1200),hz),
                                 peak=float(np.max(abs(active))))
                    observations.setdefault((c,i),{})[key] = stats
                    cols.append(audit.descriptor(active))
                vectors[key][c] = np.stack(cols)
        for c in INITIALS:
            gallery = np.mean([z for other,z in vectors["neutral"].items() if c!=other],0)
            choices = {key:audit.classify(gallery,cols[c]) for key,cols in vectors.items()}
            for i in range(5):
                hits = {key:dict(hit=bool(x[i]==i)) for key,x in choices.items()}
                result.append(dict(midi=midi,context=c,vowel=i,scores=observations[c,i],retrieval=hits))
        print(midi,len(result),round(time.perf_counter()-tic,2),flush=True)
    return result


def run(a):
    torch.set_num_threads(2)
    v = runtime.Engine(a.model,a.profile,device=a.device)
    fit = resonances(v)
    cases = measure(v)
    if len(cases)!=160:
        raise ValueError("Incomplete expression sweep")
    return dict(format="utvocal.svs.control_study.v1",pitches=PITCHES,initials=INITIALS,
                supplied_pitch="constant within written notes",templates="other neutral initials at same pitch",
                model=sha256(a.model/artifact.MANIFEST),profile=sha256(a.profile) if a.profile else None,
                script=sha256(Path(__file__)),metric=sha256(Path(axes.__file__)),arms=axes.arms(),
                resonance=fit,summary=axes.summarize(cases))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--profile",type=Path)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    if a.out.exists() or a.out.suffix.lower()!=".json" or a.out.resolve().is_relative_to(a.model.resolve()):
        p.error("Write a new local control report")
    doc = run(a)
    score_commands.save_report(a.out,doc)
    print("resonances",doc["resonance"]["median"],doc["resonance"]["increasing"])
    for k,m in [("tension","bright"),("pressure","h1h2"),("effort","rms"),("breath","off_grid")]:
        print(k,doc["summary"]["effects"][k][m])
