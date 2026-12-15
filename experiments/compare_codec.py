"""Controlled, offline evaluation on fresh segments of the two reserved songs."""
import argparse
import io
import json
from pathlib import Path
import sys
import zipfile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.signal import stft
import soundfile as sf
import torch

from experiments.prepare_phase0 import EXPECTED, SR
from utvocal.inference import LocalCodec
from utvocal.provenance import check_manifest, sha256


def probes(archive):
    if sha256(archive) != EXPECTED:
        raise ValueError("Expected the verified OJaMa-Song take1 archive")
    with zipfile.ZipFile(archive) as z:
        for song in ("harugakita", "hato"):
            x, rate = sf.read(io.BytesIO(z.read(f"take1/{song}.wav")), always_2d=True)
            x = x.mean(1)
            if rate != SR or len(x) < SR * 18:
                raise ValueError(f"Check segment range for {song}")
            for start in (8, 13):
                y = x[start*SR:(start+5)*SR]
                yield f"{song}_{start}", (y*(.66/np.max(np.abs(y)))).astype("float32")
    # New synthetic attack and inharmonic resonance. Silence on both sides.
    t = np.arange(SR*2) / SR
    x = sum(np.sin(2*np.pi*f*t)*np.exp(-d*t) for f, d in
            ((413, 4), (1152, 3), (4721, 6), (7925, 11), (12018, 18)))
    x += np.random.default_rng(81).normal(size=t.size)*np.exp(-70*t)
    yield "metal", np.pad(.66*x/np.max(np.abs(x)), SR//2).astype("float32")


def measure(x, y):
    f, _, z = stft(np.stack((x, y)), SR, nperseg=1024, noverlap=784)
    power = np.abs(z)**2
    result = {"snr_db": float(10*np.log10(np.mean(x*x)/max(np.mean((x-y)**2), 1e-12)))}
    for lo, hi in [(0, 4), (4, 10), (10, 16), (16, 24)]:
        e = power[:, (f >= lo*1000) & (f < hi*1000)].sum(1)
        # Compare active frames of the reference band; measure leakage separately.
        valid = e[0] > max(e[0].max()*1e-4, 1e-10)
        db = 10*np.log10(e + 1e-12)
        result[f"{lo}_{hi}_mae_db"] = (float(np.abs(db[1, valid]-db[0, valid]).mean())
                                        if valid.any() else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/ojama-take1.zip"))
    parser.add_argument("--root", type=Path, default=Path("outputs/foundation"))
    parser.add_argument("--data", type=Path, default=Path("data/multi"))
    parser.add_argument("--out", type=Path, help="New audit directory (default ROOT/audit)")
    parser.add_argument("--runs", nargs="+", default=["control", "light", "band"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = args.out or args.root / "audit"
    if out.exists():
        parser.error("Choose a new audit directory with --out")
    if len(set(args.runs)) != len(args.runs):
        parser.error("Duplicate run names")
    manifest_path = args.data / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf8"))
    check_manifest(manifest)
    fingerprint = sha256(manifest_path)
    if manifest.get("archive_sha256") != EXPECTED:
        raise ValueError("Expected OJaMa-Song take1 manifest")
    for song in ("harugakita", "hato"):
        items = [i for i in manifest["clips"] if i["source"] == f"take1/{song}.wav"]
        if not items or any(i["role"] not in ("holdout", "blind")
                            or i["start"] + i["samples"] > 8*SR for i in items):
            raise ValueError(f"Expected reserved early clip for {song}")
    clips = dict(probes(args.archive))
    report, comparison = {}, {}
    shared = None
    for name in args.runs:
        folder = args.root / name
        settings = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
        keys = ("parent", "steps", "manifest", "wave_weight", "lr", "device", "torch")
        spec = {k: settings[k] for k in keys}
        if spec["manifest"] != fingerprint or not spec["parent"]:
            raise ValueError("Expected a controlled fork of the specified dataset")
        if shared is not None and shared != spec:
            raise ValueError("Run provenance differs")
        shared = spec
        codec = LocalCodec(folder / "checkpoint.pt", args.device)
        expected = {k: settings[k] for k in ("parent", "manifest", "wave_weight", "lr", "band_weight")}
        expected.update(step=settings["steps"], resonance=settings.get("resonance", False))
        if {"resonance": False, **codec.training_info} != expected:
            raise ValueError(f"Checkpoint metadata disagrees with metrics in {folder}")
        scores = {}
        for key, audio in clips.items():
            packet = codec.encode(audio)
            pred = codec.decode(packet)
            scores[key] = measure(audio, pred)
            if key == "metal":
                raw = codec.decode(packet, silence_guard=False)
                rest = np.r_[0:SR//3, len(audio)-SR//3:len(audio)]
                for field, signal in [("raw", raw), ("guard", pred)]:
                    scores[key][field+"_silence_rms"] = float(np.sqrt(np.mean(signal[rest]**2)))
            comparison.setdefault(key, [audio]).append(pred)
        mean = {k: float(np.mean([s[k] for key, s in scores.items() if key != "metal"]))
                for k in scores["hato_8"]}
        report[name] = dict(checkpoint=codec.checkpoint, band_weight=settings["band_weight"],
                            resonance=settings.get("resonance", False),
                            scores=scores, singing_mean=mean)
        print(name, "singing", mean, "metal", scores["metal"])
    out.mkdir(parents=True)
    for key, signals in comparison.items():
        scale = .90 / max(.90, max(np.max(np.abs(x)) for x in signals))
        joined = np.concatenate([np.r_[x, np.zeros(SR//2)] for x in signals])[:-SR//2]
        sf.write(out/f"{key}.wav", joined*scale, SR, subtype="PCM_24")
    record = dict(training=shared, playback_order=["source", *args.runs], runs=report,
                  evaluation=dict(device=args.device, seed=421, torch=str(torch.__version__)))
    (out / "report.json").write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
