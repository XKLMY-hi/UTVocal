"""Reproduce the local Sora demo with a new process, code and explicit parameters.

This checks the actual score renderer, without staging the audio examples,
raw recordings, cached analysis packets, vocoder executables or data trees.
Reference PCM is inspected by the parent only after the child has exited.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf


FILES = dict(line.split() for line in """score examples/sora.ust
expressions examples/sora.expression.json
techniques examples/sora.techniques.json
timing outputs/initial/timing-B/timing.json
tuner outputs/pitch/nit2/tuner.json
field outputs/joint/jpB/harmonic-0.5.json
joint-model outputs/joint/clockB/best.pt
checkpoint outputs/v2/continued/best.pt
profile outputs/joint/bankB/known.json
onset-profile outputs/joint/bankB/heads-tyc.json
pitch-profile outputs/joint/bankB/perf-tyc.json
intonation outputs/pitch/jointA/pooled.json
code-model outputs/latent/main/flow/predictor.pt
upper-model outputs/latent/main/power/upper.pt
singer-prior outputs/singer/chosen/singer.pt
rough-model outputs/texture/dev2/local_shelf.json
effort-model outputs/effort/curve-B.json""".splitlines())
NAMES = {"flat":"sora-01-flat.wav","auto":"sora-02-auto.wav","expression":"sora-03-expression.wav"}
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(folder):
    for file in (ROOT/"utvocal").rglob("*.py"):
        if not file.resolve().is_relative_to(ROOT/"utvocal"):
            raise ValueError("Code outside the score package")
        new = folder/file.relative_to(ROOT)
        new.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(file,new)
    shutil.copyfile(ROOT/"experiments"/"isolated_child.py",folder/"child.py")
    files,hashes = {},{}
    for key,source in FILES.items():
        file = ROOT/source
        if file.suffix not in (".json",".pt",".ust") or not file.resolve().is_relative_to(ROOT):
            raise ValueError("Use only the explicit configuration, score and model files")
        new = folder/(key+file.suffix)
        shutil.copyfile(file,new)
        files[key] = new.name
        hashes[key] = digest(new)
        if hashes[key]!=digest(file):
            raise ValueError("Model changed during staging")
    (folder/"inputs.json").write_text(json.dumps(files),"utf8")
    return hashes


def compare(a,b):
    if not (a.shape==b.shape==(240000,) and a.dtype==b.dtype==np.float32
            and np.isfinite(a).all() and np.isfinite(b).all()
            and 0.<abs(a).max()<1. and 0.<abs(b).max()<1.):
        raise ValueError("Require a complete five-second mono waveform with headroom")
    indices = np.flatnonzero(a.view(np.uint32)!=b.view(np.uint32))
    return dict(samples=len(a),different=len(indices),first=int(indices[0]) if len(indices) else None,
                last=int(indices[-1]) if len(indices) else None,max_delta=float(abs(a-b).max()),
                pcm_sha256=hashlib.sha256(a.astype("<f4").tobytes()).hexdigest())


def read(path):
    x,sr = sf.read(path,dtype="float32")
    if sr!=48000 or sf.info(path).subtype!="FLOAT":
        raise ValueError("Use 48 kHz float PCM")
    return x


def run(directory,destination):
    with tempfile.TemporaryDirectory(dir=destination.parent.resolve(),prefix="sora-isolation-") as name:
        folder = Path(name).resolve()
        proof = stage(folder)
        if any(p.is_file() and p.suffix not in (".json",".ust",".pt",".py") for p in folder.rglob("*")):
            raise ValueError("Unexpected file in temporary inputs")
        subprocess.run([sys.executable,"-I","-B","-X","utf8","child.py"],cwd=folder,check=True,
                       stdin=subprocess.DEVNULL,timeout=300)
        report = json.loads((folder/"audit.json").read_text("utf8"))
        original = json.loads((ROOT/"outputs/joint/bankB/preview-mem.json").read_text("utf8"))
        result = json.loads((folder/"auto.json").read_text("utf8"))
        if result!=original:
            raise ValueError("Automatic tuning changed")
        pcm = {key:read(folder/(key+".wav")) for key in (*NAMES,"without-heads")}
        checks = {k:compare(pcm[k],read(directory/file)) for k,file in NAMES.items()}
        if any(q["different"] for q in checks.values()):
            raise ValueError("Original and isolated audio differ")
        ablation = compare(pcm["without-heads"],pcm["auto"])
        if not ablation["different"]:
            raise ValueError("Expected a measurable effect from the initial consonant profile")
        code = {p.relative_to(folder).as_posix():digest(p) for p in sorted((folder/"utvocal").rglob("*.py"))}
        document = dict(sha256=proof,cli=report,checks=checks,without_heads=ablation,code=code,
                        pitch_frames=len(result["cents_from_A4"]),script=digest(Path(__file__)),
                        child=digest(folder/"child.py"))
        with destination.open("x",encoding="utf8") as f:
            json.dump(document,f,allow_nan=False,indent=2)
        # Also make the optional five-vowel-only version available for local listening.
        extra = destination.with_name(destination.stem+"-five-vowels.wav")
        with extra.open("xb") as f:
            f.write((folder/"without-heads.wav").read_bytes())
        print({k:r["different"] for k,r in checks.items()},ablation)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--listen",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    if (a.out.suffix.lower()!=".json" or a.out.exists()
            or a.out.with_name(a.out.stem+"-five-vowels.wav").exists()
            or a.out.resolve().is_relative_to(ROOT/"data")):
        p.error("Use a fresh report name outside the corpus")
    a.out.parent.mkdir(exist_ok=True,parents=True)
    run(a.listen,a.out)
