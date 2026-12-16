"""Private numerical study of UTAU references against two same-source performances.

No independent score is available. Real phone labels, rounded registers and
the observed pitch trajectory are supplied explicitly to all systems. Never
use these measurements to claim score prediction accuracy. No model fitting,
individual spectra, per-frame data, voicebank or audio leaves this process.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import time
import zipfile

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import initial_probe as ip, joint_panel as jp
from utvocal import analysis_v2 as ac, bank_timbre as bt, code_texture, performance as perf, resampling
from utvocal.dsp import HOP,SR
from utvocal.joint import energy, recordings as rd, recenter, render, scaling, sequence as seq, tract as tr
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.voicebank import scan


ARCHIVE = "ebe32382429df987aa13d8ac09cd82c38024be2a70a7091e3ba43bb33437f51e"
CREDIT = ("つくよみちゃん UTAU Database Unofficial Research Corpus by IrunaBara. "
          "Rei Yumesaki (夢前黎) provided the voice material free of charge for research and development. "
          "Model outputs are synthesized. Private numerical evaluation only.")
TAKES = {"kagome":3,"improvised":6}
ORDINARY = ("_B3","_D#4","_G4","_B4")


@dataclass(frozen=True)
class Performance:
    name: str
    song: str
    phones: tuple
    frames: np.ndarray
    source: str
    pcm: str


def clip(song,name,wav,lab):
    labels = rd.htk(lab.decode("utf-8-sig").splitlines())
    raw = rd.decode(wav,44100,"PCM_16")
    audio = resampling.to_48k(raw,44100)
    if (not SR <= len(audio) <= 30*SR or abs(labels[-1].stop-len(audio)) > HOP
            or not np.isfinite(audio).all() or not .001 < abs(audio).max() <= 1
            or any(seq.symbol(p.symbol) == seq.UNKNOWN for p in labels)):
        raise ValueError("Review performance timing or encoding")
    x = np.asarray(audio*min(10.,.80/float(abs(audio).max())),np.float32)
    frames = ac.analyze(np.pad(x,(0,-len(x)%(4*HOP))),version=ac.REFINED)
    return Performance(name,song,labels,frames,hashlib.sha256(wav).hexdigest(),hashlib.sha256(raw).hexdigest())


def read(path):
    if sha256(path) != ARCHIVE:
        raise ValueError("Use the verified public research archive")
    result = []
    with zipfile.ZipFile(path) as z:
        members = Counter(z.namelist())
        # Do not touch any of the other 1,240 clips derived from the voicebank.
        for song,n in TAKES.items():
            for i in range(1,n+1):
                key = f"{song}{i}"
                files = ["Normal/"+key+end for end in (".wav",".lab")]
                if any(members[k] != 1 for k in files):
                    raise ValueError("Expected a unique recording and phone labels for every excerpt")
                result.append(clip(song,key,*(z.read(k) for k in files)))
    if len({r.source for r in result}) != len(result) or len({r.pcm for r in result}) != len(result):
        raise ValueError("Repeated recording")
    return result


def references(tyc,cv):
    groups = {}
    for bank,keys in ((tyc,ORDINARY),(cv,("",))):
        report = scan(bank)
        for k in keys:
            refs,skip = bt.collect(bank,report,suffix=k)
            if skip or tuple(x.vowel for x in refs) != tuple(tr.VOWELS):
                raise ValueError("Incomplete independent references")
            groups[k or "CV"] = tuple(refs)
    if len({r.source for refs in groups.values() for r in refs}) != tr.K*len(groups):
        raise ValueError("Duplicate UTAU evidence")
    return groups


def profiles(voice,atlas,groups,query_sources):
    evidence = {r.source for group in groups.values() for r in group}
    if evidence & set(query_sources):
        raise ValueError("Shared query and reference recording")
    estimator = scaling.Estimator(voice.prior.projection.field,atlas)
    banks = dict(population=voice.prior.projection.bank())
    choices = {}
    support = {**groups,"all":sum((groups[k] for k in ORDINARY),())}
    for key,refs in support.items():
        selection,info = estimator.choose(refs,voice.proof["field"])
        banks[key] = selection.bank(voice)
        choices[key] = dict(n=len(refs),scaled=info["scaled"],sources=[r.source for r in refs])
    return banks,choices


@dataclass(frozen=True)
class Clock:
    pitch: np.ndarray
    samples: int
    lead: int = 0


def condition(phones, measured_pitch, valid):
    """Only the real time labels and F0 survive. Drop spectral and amplitude information."""
    if (measured_pitch.ndim != 1 or valid.shape != measured_pitch.shape
            or valid.dtype != np.bool_ or not valid.any() or not np.isfinite(measured_pitch[valid]).all()):
        raise ValueError("Need a valid measured F0 curve")
    n = len(valid)
    center = (np.arange(n)+.5)*HOP
    notes = np.flatnonzero(valid)
    pitch = np.interp(np.arange(n),notes,measured_pitch[valid]).astype(np.float32)
    # Give each phone a constant register. Unvoiced phones take the nearest
    # measured F0 at their midpoint. No event boundaries are inferred from it.
    midi = []
    for p in phones:
        ids = valid & (center >= p.start) & (center < p.stop)
        if ids.any():
            value = np.median(measured_pitch[ids])
        else:
            value = pitch[min(n-1,(p.start+p.stop)//(2*HOP))]
        midi.append(int(np.clip(69+round(float(value)/100),0,127)))
    sequence = seq.encode(phones,midi,n)
    return sequence,Clock(pitch,n*HOP)


def prepare(row):
    valid = ((row.frames[:,ac.STRENGTH] >= .80) & (row.frames[:,ac.LEVEL] >= np.log(.008)/5))
    script,plan = condition(row.phones,row.frames[:,ac.PITCH],valid)
    windows = jp.windows(row)
    labels = np.array([v for v,_,_ in windows])
    truth,ok = jp.diag.features(row.frames,windows)
    if not ok.all() or len(set((a,b) for _,a,b in windows)) != len(labels):
        raise ValueError("Invalid real reference windows")
    register = np.array([script.midi[(a+b)//2] for _,a,b in windows])
    return dict(script=script,plan=plan,windows=windows,truth=truth,labels=labels,midi=register)


def analyze(rows):
    tables = [prepare(row) for row in rows]
    all_y = np.vstack([t["truth"] for t in tables])
    all_midi = np.concatenate([t["midi"] for t in tables])
    labels = np.concatenate([t["labels"] for t in tables])
    song = np.concatenate([np.repeat(r.song,len(t["labels"])) for r,t in zip(rows,tables,strict=True)])
    # Leave the entire *other performance* for retrieval. Never allow a
    # neighboring segment of the same recording to contribute a template.
    gallery = jp.gallery(song,labels,all_midi,all_y)
    pos = 0
    for tab in tables:
        v = tab["labels"]
        tab["templates"] = gallery[pos:pos+len(v)]
        tab["real"] = jp.diag.retrieve(tab["truth"],np.ones(len(v),bool),tab["templates"])
        pos += len(v)
    return tables


def prediction(voice,script,plan,bank,amount):
    y = voice.prior.predict(script,bank)
    controls = recenter.adjust(y,script,bank,amount)
    # Use predicted voicing and only the common measured continuous pitch.
    spans = np.array([[0,plan.samples]],int)
    p = perf.Prediction(None,plan,controls,spans,np.empty(0))
    return p.with_pitch(plan.pitch)


def features(x,tab):
    y,active = jp.diag.features(x,tab["windows"])
    pred = jp.diag.retrieve(y,active,tab["templates"])
    error = abs(y-tab["truth"]).mean(-1)*tr.DB
    return pred,error


def summarize(y,real,est,error,reference):
    return dict(**jp.diag.compare_labels(y,real,est),db=float(error.mean()),
                macro_db=float(np.mean([error[y==i].mean() for i in np.unique(y)])),
                vs_population=int((error<reference["population"]).sum()),
                vs_cv=int((error<reference["CV"]).sum()))


def onsets(meter,rows,features):
    clips,ids,letters,durations = [],[],[],[]
    excluded = Counter()
    for row,frames in zip(rows,features,strict=True):
        anchors = []
        if len(frames) != len(row.frames):
            raise ValueError("Mismatched reference clock")
        for a,y,v,d in ip.events(row.phones):
            if round(a/HOP)+ip.OFFSETS[0] < 0 or round(a/HOP)+ip.OFFSETS[-1] >= len(frames):
                excluded[ip.ROWS[y]] += 1
                continue
            anchors.append(a)
            ids.append(y)
            letters.append(v)
            durations.append(d)
        if anchors:
            clips.append(ip.features(ip.cut(frames,anchors)))
    return meter.report((np.concatenate(clips),np.asarray(ids),np.asarray(letters),
                         np.asarray(durations),dict(excluded)))


def render_all(rows,tables,banks,models,meter):
    voice,codec,texture,upper = models
    values = defaultdict(list)
    attacks = defaultdict(list)
    for row,tab in zip(rows,tables,strict=True):
        # Decoder and residual randomness start afresh for every arm.
        for key,bank in banks.items():
            pred = prediction(voice,tab["script"],tab["plan"],bank,.75)
            y = perf.synthesize(codec,pred,kind=texture,upper=upper)
            if len(y) != len(row.frames)*HOP or not np.isfinite(y).all():
                raise ValueError("Waveform clock changed")
            z = ac.analyze(y,version=ac.REFINED)
            attacks[key].append(z)
            values["control",key].append(features(pred.controls,tab))
            values["pcm",key].append(features(z,tab))
        print(row.name,len(tab["windows"]),flush=True)
    tests = {k:onsets(meter,rows,z)["whole"] for k,z in attacks.items()}
    return {k:tuple(np.concatenate(a) for a in zip(*v,strict=True)) for k,v in values.items()},tests


def group_scores(rows,tables,values):
    y = np.concatenate([t["labels"] for t in tables])
    real = np.concatenate([t["real"] for t in tables])
    sources = np.concatenate([np.repeat(r.song,len(t["labels"])) for r,t in zip(rows,tables,strict=True)])
    masks = {"both":np.ones(len(y),bool),**{k:sources==k for k in TAKES},
             **{"vowel/"+v:y==i for i,v in enumerate(tr.VOWELS)}}
    report = {}
    for group,pick in masks.items():
        summary = {}
        for view,key in values:
            pred,delta = values[view,key]
            baseline = {ref:values[view,ref][1][pick] for ref in ("population","CV")}
            summary[view+"/"+key] = summarize(y[pick],real[pick],pred[pick],delta[pick],baseline)
        report[group] = summary
    return report


def run(a):
    tic = time.perf_counter()
    rows = read(a.archive)
    voice = render.Engine(a.joint_model,a.field,a.timing,a.tuner,device=a.device)
    banks,choices = profiles(voice,scaling.Atlas.load(a.atlas),references(a.tyc,a.cv),[r.source for r in rows])
    tables = analyze(rows)
    meter = ip.Probe.read(a.probe,a.device)
    observed = onsets(meter,rows,[r.frames for r in rows])
    codec = V2Codec(a.checkpoint,a.device)
    texture = code_texture.load(codec,"flow8",a.code_model)
    upper = code_texture.Upper.load(codec,a.upper_model)
    energy.configure(codec,"limit")
    values,tests = render_all(rows,tables,banks,(voice,codec,texture,upper),meter)
    proof = dict(inputs={k:sha256(p) for k,p in vars(a).items() if isinstance(p,Path) and p.is_file()},
                 script=sha256(Path(__file__)),code={m.__name__:sha256(Path(m.__file__)) for m in
                 (ip,jp,ac,bt,seq,rd,perf,recenter,render,energy,scaling)})
    details = {song:dict(parts=sum(r.song==song for r in rows),
                         seconds=sum(r.phones[-1].stop for r in rows if r.song==song)/SR,
                         total_vowels=sum(p.symbol in tuple(tr.VOWELS) for r in rows if r.song==song for p in r.phones))
               for song in TAKES}
    return dict(credit=CREDIT,proof=proof,device=a.device,reference=choices,real=details,
                observed=observed,onsets=tests,seconds=time.perf_counter()-tic,
                summary=group_scores(rows,tables,values))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive","tyc","cv","probe","joint-model","field","timing","tuner","checkpoint",
              "code-model","upper-model","atlas","out"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower() != ".json"
            or any(a.out.resolve().is_relative_to(x.resolve()) for x in (a.tyc,a.cv,a.archive.parent))):
        p.error("Choose a new report outside all sources")
    torch.set_num_threads(1)
    result = run(a)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False,ensure_ascii=False)
