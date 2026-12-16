"""Five-second phrase comparison with original UTAU resampler.exe and wavtool.exe.

Control timing and pitch in an independent harness. No editor launch, UST
commands, file names from lyrics, external plugins or exported waveforms.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
import torch

from experiments import original_reference as original
from experiments.check_pitch import track
from utvocal import phrase, score, tuning
from utvocal.dsp import HOP, SR
from utvocal.provenance import sha256
from utvocal.resampling import to_48k
from utvocal.runtime_v2 import V2Codec


WAVTOOL = "3717891b7cbc788731bbf7459d724283923b4642ba687ca269ee81bd18370cb0"
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
R = original.RATE
MODES = ("flat", "auto", "edit")


def encode_pitch(cents):
    """Two radix-64 digits per signed 12-bit value. No run compression."""
    x = np.asarray(cents)
    if x.ndim != 1 or not 0 < len(x) <= 1600 or not np.isfinite(x).all():
        raise ValueError("Expected a short finite one-dimensional bend")
    delta = np.rint(x)
    if delta.min() < -2048 or delta.max() > 2047:
        raise ValueError("Original pitch bend exceeds signed 12-bit range")
    return "".join(ALPHABET[(n >> 6) & 63]+ALPHABET[n & 63] for n in delta.astype(int))


def ms(samples):
    return f"{samples*1000/SR:.9f}"


def invoke(exe, params, root):
    proc = subprocess.run([str(exe), *params], cwd=root, shell=False, timeout=60, capture_output=True,
                          stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
    if proc.returncode:
        raise RuntimeError(f"Nonzero exit code from {exe.name}")


def automation(s, inventory, tuner):
    if s.samples != 5*SR or len(s.notes) != 8:
        raise ValueError("This benchmark requires the five-second eight-note fixture")
    units = score.layout(s, inventory)
    if units[0].start < .04*SR or units[-1].end > s.samples-.04*SR:
        raise ValueError("Expected silence on both sides of the test phrase")
    flat = score.pitch_plan(units, s.samples, 0, flat=True)
    learned = tuner.predict(units, s.samples, 0)
    t = ((np.arange(len(learned))+.5)*HOP-units[-1].note.start)/SR
    ramp = np.clip(np.minimum((t-.12)/.1, (1.13-t)/.1), 0., 1.)
    edit = learned+(ramp*(100.+55.*np.sin(2*np.pi*5.*t))).astype(np.float32)
    return phrase.Phrase(units, (), 0, s.samples, learned), dict(flat=flat, auto=learned, edit=edit)


def command(unit, pitch, i, mode):
    """Original 5-tick pitch grid at 125 BPM has a 5 ms period."""
    e = unit.entry
    pre = round(e["preutterance_ms"]*SR/1000)
    skip = max(0, pre-(unit.note.start-unit.start))
    need = unit.end-unit.start+skip
    fixed = round(e["consonant_ms"]*SR/1000)
    size = int(np.ceil(max(need, fixed)/(.050*SR)+.5)*round(.050*SR))
    params = original.arguments(e, R, unit.note.midi, size)
    params[:2] = [f"source{i}.wav", f"out{mode}_{i}.wav"]
    grid = (unit.start-skip+np.arange(0, size+HOP, HOP))/HOP-.5
    values = np.interp(grid, np.arange(len(pitch)), pitch)-100*(unit.note.midi-69)
    params[-2:] = ["!125", encode_pitch(values)]
    return params, skip, size


def spans(p):
    """Return gaps and real units for one sample-clock-aligned wavtool invocation list."""
    result = []
    end = 0
    for i, u in enumerate(p.units):
        if u.start > end:
            result.append((None, u.start-end, 0, 0, 0))
        overlap = max(0, end-u.start)
        length = u.end-u.start
        if (length <= overlap or overlap > u.fade_in or u.fade_in+u.fade_out > length
                or overlap and overlap != p.units[i-1].fade_out):
            raise ValueError("Invalid overlap or envelope")
        result.append((i, length, u.fade_in, u.fade_out, overlap))
        end = u.end
    if end < p.samples:
        result.append((None, p.samples-end, 0, 0, 0))
    if sum(row[1]-row[-1] for row in result) != p.samples:
        raise ValueError("Wrong phrase clock")
    return result


def merge(wavtool, root, p, mode, files):
    name = f"phrase{mode}.wav"
    for i, n, attack, release, overlap in spans(p):
        source, skip = ("rest.wav", 0) if i is None else files[i]
        args = [name, source, ms(skip), ms(n), "0", ms(attack), ms(release), "0", "100", "100", "0",
                ms(overlap), "0"]
        invoke(wavtool, args, root)
    header = (root/(name+".whd")).read_bytes()
    data = (root/(name+".dat")).read_bytes()
    x, sr = sf.read(io.BytesIO(header+data), dtype="float32")
    # Roundoff happens in 44.1 kHz samples at each join. Never realign a note.
    delta = len(x)-round(p.samples*R/SR)
    if sr != R or x.ndim != 1 or abs(delta) > len(spans(p)) or np.any(x[-512:]):
        raise ValueError("Unexpected wavtool length, sample rate or non-silent tail")
    y = to_48k(x, sr)
    return np.pad(y[:p.samples], (0, max(0, p.samples-len(y)))), delta


def common_mix(p, notes):
    """The same overlap envelope and 48 kHz note layout as PhraseRenderer."""
    y = np.zeros(p.samples, np.float32)
    for unit, x in zip(p.units, notes, strict=True):
        n = unit.end-unit.start
        if x.shape != (n,):
            raise ValueError("Note length differs from the frozen layout")
        z = x.copy()
        if unit.fade_in:
            z[:unit.fade_in] *= np.sin(np.linspace(0., np.pi/2, unit.fade_in))
        if unit.fade_out:
            z[-unit.fade_out:] *= np.cos(np.linspace(0., np.pi/2, unit.fade_out))
        y[unit.start:unit.end] += z
    return y


def classics(bank, p, curves, exe, tool):
    if sha256(exe) != original.ORIGINAL or sha256(tool) != WAVTOOL:
        raise ValueError("Expected the pinned pair of installed UTAU tools")
    waveforms, timing = {}, {}
    with TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        if any(root.is_relative_to(path.resolve()) for path in (bank, exe.parent, tool.parent)):
            raise ValueError("Configure scratch space outside banks and programs")
        sf.write(root/"rest.wav", np.zeros(R*5, np.float32), R)
        for i, u in enumerate(p.units):
            src = (bank/u.entry["wav"]).resolve(strict=True)
            if not src.is_relative_to(bank.resolve()) or sf.info(src).samplerate != R:
                raise ValueError("Only verified local 44.1 kHz sources")
            dest = root/f"source{i}.wav"
            shutil.copyfile(src, dest)
            if sha256(dest) != sha256(src):
                raise ValueError("Source changed during staging")
        for mode, label in enumerate(MODES):
            files, notes = [], []
            calls = []
            start = time.perf_counter()
            for i, u in enumerate(p.units):
                params, skip, request = command(u, curves[label], i, mode)
                invoke(exe, params, root)
                files.append((params[1], skip))
                calls.append((request, skip))
            y, delta = merge(tool, root, p, mode, files)
            timing[label] = dict(ms=1000*(time.perf_counter()-start), final_sample_error_44100=delta,
                                 frq=sum((root/f"source{i}_wav.frq").exists() for i in range(len(files))))
            for i, (size, skip) in enumerate(calls):
                x, sr = sf.read(root/files[i][0], dtype="float32")
                u = p.units[i]
                z = original.align(x, sr, size)
                notes.append(z[skip:skip+u.end-u.start])
            waveforms[label] = (y, common_mix(p, notes))
    return (dict(utau={k:t[0] for k,t in waveforms.items()},
                 common={k:t[1] for k,t in waveforms.items()}), timing)


def measure(p, curves, outputs):
    """Compare on one clock without correcting lag or dropping failed estimates."""
    target = {}
    tracks = {}
    for name, versions in outputs.items():
        tracks[name] = {}
        for key, y in versions.items():
            if (y.shape != (p.samples,) or not np.isfinite(y).all() or not np.any(y)
                    or np.any(y[:480]) or np.any(y[-480:])):
                raise ValueError("Bad output length, samples, or outer silence")
            actual = 1200*np.log2(track(y, max_hz=1200)/440.)
            t = np.arange(len(actual))*2*HOP+SR//40
            target[key] = np.interp(t/HOP-.5, np.arange(len(curves[key])), curves[key])
            tracks[name][key] = actual
    inside = np.zeros(len(t), bool)
    for u in p.units:
        inside |= (t >= u.note.start+SR//40) & (t < u.end-SR//40)
    edited = inside & (abs(target["edit"]-target["auto"]) >= 35.)
    results = {}
    def report(x, wanted, mask, common):
        err = abs(x-wanted)
        both = err[mask & common]
        return dict(total=int(mask.sum()), within_50=int(((err <= 50.) & mask).sum()),
                    detected=int((np.isfinite(x) & mask).sum()), common=len(both),
                    common_mae=float(both.mean()) if len(both) else None,
                    common_p95=float(np.percentile(both, 95)) if len(both) else None)
    for k in (*MODES, "response"):
        actual = {n:(q["edit"]-q["auto"] if k == "response" else q[k]) for n,q in tracks.items()}
        wanted = target["edit"]-target["auto"] if k == "response" else target[k]
        mask = edited if k == "response" else inside
        same = np.isfinite(list(actual.values())).all(0)
        results[k] = {n:report(x, wanted, mask, same) for n,x in actual.items()}
        if k != "response":
            for n in tracks:
                results[k][n]["peak"] = float(abs(outputs[n][k]).max())
    return results


def run(args):
    s = score.read_ust(args.score)
    v = V2Codec(args.checkpoint, args.device, retune_upper=True)
    tune = tuning.Tuner.load(args.tuner)
    docs = {}
    for key, root in (("cv", args.cv), ("vcv", args.tyc)):
        renderer = phrase.PhraseRenderer(root, v)
        base, curves = automation(s, renderer.report, tune)
        p = renderer.prepare(s, tuner=tune)
        if base.units != p.units or not np.array_equal(base.pitch, p.pitch):
            raise ValueError("Layout or pitch mismatch")
        outputs, timing = classics(root, p, curves, args.engine, args.wavtool)
        outputs["neural"] = {name:renderer.render(p, values) for name, values in curves.items()}
        docs[key] = dict(summary=measure(p, curves, outputs), original_timing=timing,
                         command_sha256={k:hashlib.sha256(x.tobytes()).hexdigest() for k,x in curves.items()},
                         sources=[sha256(root/u.entry["wav"]) for u in p.units],
                         skip_ms=[command(u, base.pitch, i, 0)[1]*1000/SR for i,u in enumerate(p.units)])
        print(key, docs[key]["summary"]["auto"], flush=True)
    return dict(original=original.ORIGINAL, wavtool=WAVTOOL, network=v.checkpoint, script=sha256(Path(__file__)),
                tuner=sha256(args.tuner), score=sha256(args.score), device=args.device, banks=docs,
                source={m.__name__:sha256(Path(m.__file__)) for m in (score, phrase, original)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("engine", "wavtool", "cv", "tyc", "checkpoint", "tuner", "score", "out"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if (args.out.exists() or args.out.suffix.lower() != ".json"
            or any(args.out.resolve().is_relative_to(x.resolve())
                   for x in (args.cv, args.tyc, args.engine.parent, args.wavtool.parent))):
        parser.error("Use a fresh report outside the banks and installation")
    torch.set_num_threads(1)
    doc = run(args)
    data = json.dumps(doc, allow_nan=False, indent=2)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf8") as stream:
        stream.write(data)
