"""Render a local, sample-aligned demo and independently check the score path.

Requires preprocessed private TYC profiles and trained checkpoints. Classic
UTAU and unit-based rendering are separate optional reference branches.
"""
import argparse
import base64
import json
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
from experiments import score_isolation as iso
from utvocal import __main__ as cli, score


SR = 48000
PREVIEW = Path("outputs/joint/bankB/preview-mem.json")
REFERENCE = "つくよみちゃんUTAU音源（CV.夢前黎）"
SOURCE = "https://tyc.rei-yumesaki.net/material/utau/"
SAMPLES = SR*5


def wave(path,x):
    if not np.isfinite(x).all() or np.max(abs(x))>=1:
        raise ValueError("Non-finite output or clipping")
    with path.open("xb") as f:
        sf.write(f,x,SR,format="WAV",subtype="PCM_16")
    decoded,sr = sf.read(path)
    if sr!=SR or decoded.shape!=x.shape or np.max(abs(x-decoded))>1./32768:
        raise ValueError("Unexpected integer export")


def medley(signals):
    gap = np.zeros(round(.6*SR))
    if not signals or any(x.shape!=(SAMPLES,) for x in signals):
        raise ValueError("Use five-second mono signals")
    return np.concatenate([segment for x in signals for segment in (x,gap)][:-1])


def levels(signals):
    if not signals or any(x.shape!=(SAMPLES,) for x in signals):
        raise ValueError("Expected one or more five-second clips")
    y = np.stack(signals).astype(float)
    rms = np.sqrt((y**2).mean(1))
    if not np.isfinite(y).all() or np.any(rms<1.e-7):
        raise ValueError("Expected audible finite signals")
    unit = y/rms[:,None]
    target = min(rms[0],10.**(-1./20.)/abs(unit).max())
    return unit*target,20*np.log10(target/rms)


def generate(folder,source,preview):
    paths = iso.FILES
    def args(names):
        return [v for k in names.split() for v in ("--"+k,paths[k])]
    absolute = np.asarray(preview["cents_from_A4"],dtype=np.float32)
    if (source.samples!=SAMPLES or len(source.notes)!=8 or preview["score_sha256"]!=score.score_key(source)
            or preview["lead"]!=0 or preview["hop"]!=240 or len(absolute)!=1000):
        raise ValueError("Use the Sora fixture and its automatic pitch preview")
    t = (np.arange(len(absolute))+.5)*preview["hop"]
    index = np.maximum(0,np.searchsorted([n.start for n in source.notes],t,side="right")-1)
    straight = np.array([100.*(n.midi-69) for n in source.notes])[index]
    with (folder/"flat.json").open("x",encoding="utf8") as f:
        json.dump(dict(preview,cents_from_A4=straight.tolist()),f)
    for k,path in iso.NAMES.items():
        plan = (folder/"flat.json") if k=="flat" else PREVIEW
        fx = args("singer-prior rough-model expressions techniques effort-model") if k=="expression" else []
        cli.main(["score-render",paths["score"],str(folder/path),*args("timing tuner field joint-model"),
                  "--anchor","mean100",*args("checkpoint profile"),"--texture","flow8",
                  *args("code-model upper-model"),*fx,"--device","cpu","--bound-energy",
                  *args("onset-profile"),"--onset-strength","0.8","--pitch",str(plan),"--peak-dbfs","-1"])
    signals = {k:iso.read(folder/file) for k,file in iso.NAMES.items()}
    if len({x.tobytes() for x in signals.values()})!=len(iso.NAMES):
        raise ValueError("Pitch or expression control has no effect")
    wave(folder/"sora-ABC.wav",medley(list(signals.values())))
    iso.run(folder,folder/"isolated.json")
    signals["vowels"] = iso.read(folder/"isolated-five-vowels.wav")
    return signals


def references(a,s,preview):
    import torch
    from experiments import original_phrase as op
    from utvocal.phrase import PhraseRenderer
    from utvocal.runtime_v2 import V2Codec
    torch.set_num_threads(1)
    codec = V2Codec(Path(iso.FILES["checkpoint"]),"cpu",retune_upper=True)
    renderer = PhraseRenderer(a.tyc,codec)
    p = renderer.prepare(s,flat=True)
    if p.lead!=0 or p.samples!=SAMPLES:
        raise ValueError("Unexpected VCV leading duration")
    pitch = np.asarray(preview["cents_from_A4"],np.float32)
    curves = dict(flat=p.pitch,auto=pitch,edit=pitch)
    outputs,timing = op.classics(renderer.bank,p,curves,a.engine,a.wavtool)
    return dict(original=outputs["utau"]["auto"],units=renderer.render(p,pitch)),dict(
        samples=p.samples,layout=[u.entry["alias"] for u in p.units],
        classic_end_rounding=timing["auto"]["final_sample_error_44100"],
        resampler=op.original.ORIGINAL,wavtool=op.WAVTOOL)


def player(path,s,preview,signals):
    # One common energy reference. All tracks start on the same sample grid.
    order = ["auto","expression","flat","vowels"]
    if "original" in signals or "units" in signals:
        order.extend(("units","original"))
    if set(signals) != set(order) or len(preview["cents_from_A4"]) != SAMPLES//240:
        raise ValueError("Use all four score outputs and, optionally, both reference outputs")
    tracks,gains = levels([signals[key] for key in order])
    def encode(x):
        return base64.b64encode(np.rint(x*32768.).astype("<i2").tobytes()).decode("ascii")
    payload = dict(rate=SR,reference=REFERENCE,source=SOURCE,
                   pitch=np.round(preview["cents_from_A4"],1).tolist(),
                   notes=[[n.lyric,n.midi,n.start/SR,n.end/SR] for n in s.notes],
                   tracks=[dict(id=k,gain=round(float(g),3),pcm=encode(x)) for k,g,x in zip(order,gains,tracks)])
    template = Path(__file__).with_name("sora_player.html").read_text("utf8")
    if template.count("__SORA_DATA__")!=1:
        raise ValueError("Missing local player payload slot")
    serialized = json.dumps(payload,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    with path.open("x",encoding="utf8") as f:
        f.write(template.replace("__SORA_DATA__",serialized))


def run(a):
    if Path.cwd().resolve()!=iso.ROOT:
        raise ValueError("Run from the repository root")
    if a.out.exists() or a.out.resolve().is_relative_to(iso.ROOT/"data"):
        raise ValueError("Use a new directory outside the corpus")
    if any((a.engine,a.wavtool,a.tyc)) and not all((a.engine,a.wavtool,a.tyc)):
        raise ValueError("Specify the original UTAU tools and TYC bank together")
    if any(a.out.resolve().is_relative_to(d.resolve()) for d in (a.tyc,a.engine and a.engine.parent,
                                                               a.wavtool and a.wavtool.parent) if d):
        raise ValueError("Keep outputs separate from installed software and the voicebank")
    s = score.read_ust(Path(iso.FILES["score"]))
    preview = json.loads(PREVIEW.read_text("utf8"))
    a.out.mkdir(parents=True)
    signals = generate(a.out,s,preview)
    if a.tyc:
        refs,comparison = references(a,s,preview)
        signals.update(refs)
        names = ("auto","original","units")
        normalized,gains = levels([signals[k] for k in names])
        wave(a.out/"same-pitch.wav",medley([normalized[i] for i in (1,2,0)]))
        comparison.update(order=["original","units","auto"],gain_db=dict(zip(names,gains.tolist())),
                          pitch=iso.digest(PREVIEW),reference=REFERENCE,source=SOURCE)
        with (a.out/"comparison.json").open("x",encoding="utf8") as f:
            json.dump(comparison,f,ensure_ascii=False,allow_nan=False,indent=2)
    player(a.out/"sora.html",s,preview,signals)
    print(a.out/"sora.html")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    for name in ("tyc","engine","wavtool"):
        p.add_argument("--"+name,type=Path)
    run(p.parse_args())
