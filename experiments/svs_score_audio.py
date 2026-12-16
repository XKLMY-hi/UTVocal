"""Local-only waveform comparison from independently notated Japanese songs.

The source singer of the score and the synthesis bank are different. Evaluate
how notes are sung, never closeness to a target speaker. The UTAU executables
are invoked only for the explicit classic baseline. No target F0, voice or
recorded timing reaches the renderer. Neither audio nor curves are retained.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import json
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import aligned_cache as cache,joint_panel as panel,joint_scores as songs
from experiments import paired_original as original,paired_svs as local,paired_voice,prepare_pitch as meters
from experiments import svs_phrasing as phr,svs_singing as singing
from utvocal import acoustic as am,analysis_v2 as ac,articulation as art,japanese,phrase,score,score_commands,tuning
from utvocal.dsp import SR,HOP
from utvocal.joint import tract
from utvocal.provenance import sha256
from utvocal.svs import artifact,runtime
from utvocal.voicebank import scan


PAD = SR//2


def sheet(items):
    result = []
    for m in items:
        key = "n" if m.nucleus=="N" else m.initial+m.nucleus
        if key not in japanese.KANA:
            raise ValueError("Unrepresentable lyric "+key)
        result.append(score.Note(japanese.KANA[key],m.midi,m.start,m.end))
    s = score.Score(tuple(result),items[-1].end+PAD)
    if tuple(art.from_score(s))!=tuple(items):
        raise ValueError("Changed note, consonant or timing")
    return s


def sections(s):
    """Pad before/after long rests on the exact 5 ms grid for wavtool."""
    notes = s.notes
    stops = [i for i in range(1,len(notes)) if notes[i].start-notes[i-1].end>=4*SR]+[len(notes)]
    a = 0
    for b in stops:
        offset = (notes[a].start-PAD)//HOP*HOP
        rows = tuple(replace(n,start=n.start-offset,end=n.end-offset) for n in notes[a:b])
        yield offset,score.Score(rows,rows[-1].end+PAD)
        a = b


def classic(a,inv,s,pitch):
    original.check_executables(a.engine,a.wavtool)
    out = np.zeros(s.samples,np.float32)
    calls,linked,rounding = 0,0,0
    sources = []
    for offset,segment in sections(s):
        units = score.layout(segment,inv)
        if units[0].start<0 or units[-1].end>=segment.samples:
            raise ValueError("Pre-roll error")
        grid = np.arange((segment.samples+HOP-1)//HOP)+offset//HOP
        curve = pitch[grid.clip(0,len(pitch)-1)]
        track = phrase.Phrase(units,(),0,segment.samples,curve)
        audio,_,stats = original.original(a.tyc,track,curve,a.engine,a.wavtool,set())
        calls += stats["calls"]
        linked += stats["linked"]
        rounding = max(rounding,abs(stats["error_44100"]))
        sources.extend(stats["sources"])
        start = max(0,offset)
        end = min(s.samples,offset+len(audio))
        out[start:end] = audio[start-offset:end-offset]
    if calls!=len(s.notes):
        raise ValueError("Dropped note")
    return out,dict(notes=calls,links=linked,max_rounding=rounding,sources=sorted(set(sources)))


def templates(archive):
    """Templates for measurement only, built from nine separate performances."""
    refs = paired_voice.read(archive)
    tabs = [paired_voice.prepare(r) for r in refs]
    labels = np.concatenate([r["labels"] for r in tabs])
    midi = np.concatenate([r["midi"] for r in tabs])
    truth = np.concatenate([r["truth"] for r in tabs])
    if len(labels)!=152:
        raise ValueError("Changed measurement reference")
    keys = np.arange(128)
    values = []
    for k in range(tract.K):
        use = labels==k
        weights = np.exp(-.5*((keys[:,None]-midi[use])/2.)**2)+.003
        values.append((weights@truth[use])/weights.sum(1,keepdims=True))
    return np.stack(values,1),{r.source for r in refs}


def sung_vowels(frames,items,gallery):
    """Five-way retrieval at the middle of every written vowel, without target labels for timing."""
    windows,notes = [],[]
    centers = (np.arange(len(frames))+.5)*HOP
    for m in items:
        if m.nucleus not in tuple(tract.VOWELS):
            continue
        mid = .5*(m.start+m.end)
        radius = min(.05*SR,.25*(m.end-m.start))
        a,b = centers.searchsorted([mid-radius,mid+radius])
        if b<=a:
            raise ValueError("No predicted samples in a written vowel")
        windows.append((tract.VOWELS.index(m.nucleus),a,b))
        notes.append(m.midi)
    shapes,valid = panel.diag.features(frames,windows)
    predicted = panel.diag.retrieve(shapes,valid,gallery[notes])
    labels = np.asarray([r[0] for r in windows])
    matrix = np.zeros((tract.K,tract.K+1),int)
    np.add.at(matrix,(labels,predicted),1)
    return vowel_report(matrix)


def vowel_report(matrix):
    counts = matrix.sum(1)
    use = counts>0
    return dict(total=int(counts.sum()),hit=int(matrix.diagonal().sum()),rejected=int(matrix[:,-1].sum()),
                matrix=matrix.tolist(),macro=float(np.mean(matrix.diagonal()[use]/counts[use])))


def distances(y,target,condition):
    hit = np.isfinite(y)&condition
    d = abs(y[hit]-target[hit])
    n = int(condition.sum())
    if not n:
        return None
    return dict(n=n,measured=int(hit.sum()),within50=int((d<=50.).sum()),
                over200=int((d>200.).sum()),octave=int((abs(d-1200.)<=50.).sum()),
                penalty=float((np.minimum(d,200.).sum()+200.*(n-len(d)))/n))


def analyze(row,song,x,proposal,items,gallery):
    if not np.isfinite(x).all() or x.ndim!=1 or not 1.e-5<float(np.max(abs(x)))<20.:
        raise ValueError("Empty or nonfinite complete song")
    # Keep all detector windows of the reference, including lost tails.
    y = np.pad(x[:row.samples],(0,max(0,row.samples-len(x))))
    freq = meters.meters(y)
    target = song.target
    indices = ((song.rows+1)*HOP-meters.WINDOW//2)//meters.STEP
    if np.min(indices)<0 or np.max(indices)>=len(freq):
        raise ValueError("Incorrect detector centers")
    f = freq[indices]
    seen = np.where(abs(f[:,0]-f[:,1])<=35.,f.mean(1),np.nan)
    masks,t,k,start,end = singing.regions(song)
    reference = {key:d for key,m in masks.items() if (d:=distances(seen,target,m)) is not None}
    intended = song.measure(proposal)
    adherence = {key:d for key,m in masks.items() if (d:=distances(seen,intended,m)) is not None}
    # Magnitude over 80 ms within a written note, without a phase target.
    later = t+round(.08*SR)
    j = np.minimum(np.searchsorted(t,later),len(t)-1)
    stable = ((t[j]==later)&(k==k[j])&(end[k]-start[k]>=.50*SR)
              &(t-start[k]>=.15*SR)&(end[k]-t[j]>=.09*SR))
    ok = stable&np.isfinite(seen)&np.isfinite(seen[j])
    held = dict(eligible=int(stable.sum()),observed=int(ok.sum()))
    if ok.any():
        def change(u):
            return float(np.median(abs(u[j[ok]]-u[ok])))
        held.update(real=change(target),planned=change(intended),sung=change(seen))
        held.update(gap=abs(held["real"]-held["sung"]))
    w = panel.windows(row)
    # Same 5 ms Hann level estimator on each side. Include missed tails.
    audio = ac.analyze(np.pad(x,(0,-len(x)%(4*HOP))),version=ac.REFINED)
    output = songs.match(audio,0,len(row.frames))
    strength = phr.energy(phr.level(output,w),phr.level(row.frames,w))
    return dict(reference=reference,adherence=adherence,held=held,strength=strength,
                vowels=sung_vowels(audio,items,gallery))


def reduce(rows):
    result = {}
    for mode in ("reference","adherence"):
        groups = {}
        for key in sorted({k for r in rows for k in r[mode]}):
            values = [r[mode][key] for r in rows if key in r[mode]]
            groups[key] = {k:sum(row[k] for row in values) for k in ("n","measured","within50","over200","octave")}
            groups[key]["penalty"] = float(np.mean([v["penalty"] for v in values]))
        result[mode] = groups
    continuous = [r["held"] for r in rows if "gap" in r["held"]]
    held = {k:sum(r["held"][k] for r in rows) for k in ("eligible","observed")}
    if continuous:
        held.update({k:float(np.mean([r[k] for r in continuous])) for k in ("real","planned","sung","gap")})
    matrix = np.sum([r["vowels"]["matrix"] for r in rows],axis=0)
    return dict(result,held=held,strength=phr.combine([r["strength"] for r in rows]),vowels=vowel_report(matrix))


def score_case(row,items):
    grid = np.asarray([(m.start,m.end,m.midi) for m in items])
    units = am.units(items)
    cat = np.asarray([tuning.onset_class(u.note.lyric) for u in units])
    return singing.jp.tp.song(row.key,grid,row.f0,items[-1].end+PAD,cat)


def evaluate(a):
    torch.set_num_threads(2)
    start = time.perf_counter()
    classic_mode = a.renderer=="classic"
    if classic_mode:
        original.check_executables(a.engine,a.wavtool)
    if not classic_mode or a.pitch=="model":
        engine = runtime.Engine(a.model,device=a.device)
        meta = sha256(a.model/artifact.MANIFEST)
    else:
        meta = None
    gallery,deny = templates(a.archive)
    if classic_mode:
        inv = scan(a.tyc)
    else:
        _,sources = local.reference(a.baseline,a.support,a.archive)
        engine.set_profile(local.profiles(engine,a.tyc,sources,deny)["all"])
    results,bank_files = {},set()
    for singer in ("nit","pjs"):
        scores,_ = getattr(songs,singer+"_inputs")(getattr(a,singer),a.split)
        targets = {r.key:r for r in cache.read(a.data/singer,singer,a.split)}
        rows = []
        for key,items in scores.items():
            # Generate only from the score and the selected bank.
            s = sheet(items)
            if a.pitch=="model":
                state = engine.preview(s)
                if state["lead"]:
                    raise ValueError("This panel needs original detector positions without a pickup")
                pitch = np.asarray(state["cents_from_A4"],np.float32)
            else:
                pitch = score.pitch_plan(am.units(items),s.samples,0,flat=a.pitch=="flat")
            if classic_mode:
                sound,stats = classic(a,inv,s,pitch)
                bank_files.update(stats.pop("sources"))
                if deny&bank_files:
                    raise ValueError("A reference performance was used as a wavtool source")
            else:
                if a.pitch!="model":
                    state = dict(engine.preview(s),cents_from_A4=pitch.tolist())
                prediction = engine.prepare(s,state)
                if prediction.plan.lead or not np.array_equal(prediction.plan.pitch,pitch):
                    raise ValueError("Changed supplied pitch")
                sound = engine.synthesize(prediction)
                stats = dict(notes=len(items))
            if sound.shape!=(s.samples,):
                raise ValueError("Incorrect output length")
            row = targets[key]
            song = score_case(row,items)
            metrics = analyze(row,song,sound,pitch,items,gallery)
            rows.append(dict(key=key,score=score.score_key(s),**stats,**metrics))
            print(singer,key,len(items),round(time.perf_counter()-start,2),flush=True)
        results[singer] = dict(songs=rows,summary=reduce(rows))
    rows = [r for group in results.values() for r in group["songs"]]
    if len(rows)!={"valid":19,"test":21}[a.split] or len(set(r["score"] for r in rows))!=len(rows):
        raise ValueError("Incomplete score coverage")
    return dict(format="utvocal.svs.score_audio.v2",split=a.split,renderer=a.renderer,pitch=a.pitch,
                independent_score=True,reference_pitch_supplied=False,model=meta,
                same_singer_as_reference=False,script=sha256(Path(__file__)),
                source={k:sha256(a.data/k/"index.json") for k in results},
                tools=[sha256(a.engine),sha256(a.wavtool)] if classic_mode else None,
                bank_wavs=len(bank_files) if classic_mode else len(sources),credit=paired_voice.CREDIT,
                gallery=paired_voice.ARCHIVE,shared_artist_for_vowels=True,
                original_script=sha256(Path(original.__file__)),notes=sum(r["notes"] for r in rows),
                seconds=time.perf_counter()-start,results=results,
                balanced=reduce([v["summary"] for v in results.values()]))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name,default in dict(data="data/joint-A",nit="data/performance23",pjs="data/raw/pjs",
         tyc="data/tyc",archive="data/raw/tyc-study/unofficial.zip",engine="D:/UTAU/resampler.exe",
         wavtool="D:/UTAU/wavtool.exe",baseline="outputs/initial/A/original-A.json",
         support="outputs/initial/A/paired-A.json").items():
        p.add_argument("--"+name,type=Path,default=Path(default))
    p.add_argument("--model",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--split",choices=("valid","test"),default="valid")
    p.add_argument("--renderer",choices=("classic","svs"),required=True)
    p.add_argument("--pitch",choices=("rule","flat","model"),required=True)
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json" or
            any(a.out.resolve().is_relative_to(k.resolve()) for k in
                (a.tyc,a.nit,a.pjs,a.data,a.engine.parent,a.wavtool.parent,a.model) if k is not None)
            or not a.model and (a.pitch=="model" or a.renderer=="svs")):
        p.error("Provide a new local report and a model for neural predictions")
    y = evaluate(a)
    score_commands.save_report(a.out,y)
    print("notes",y["notes"],y["balanced"]["reference"]["all"],y["balanced"]["strength"])
