"""Fixed-denominator pitch and spectrum audit against held-out recordings."""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.signal import stft
import soundfile as sf
import torch

from experiments.check_pitch import edited_audio, measure, track
from experiments.compare_codec import measure as bands, probes
from utvocal.dsp import HOP, SR
from utvocal.inference import LocalCodec
from utvocal.provenance import check_manifest, sha256


def curves(samples):
    t = (np.arange((samples + HOP-1)//HOP) + .5) * HOP / SR
    return {"zero": np.zeros_like(t), "down": np.full_like(t, -200),
            "up": np.full_like(t, 200),
            "glide": 270*np.sin(2*np.pi*.7*t) + 42*np.sin(2*np.pi*5*t)}


def envelope(audio):
    """Relative energy of broad overlapping bands; diagnostic, not an identity score."""
    freq, _, spec = stft(audio, SR, nperseg=2400, noverlap=1920, boundary=None, padded=False)
    centers = np.arange(200, 4001, 200)
    filters = np.exp(-.5*((centers[:, None] - freq)/180)**2)
    power = filters @ np.abs(spec)**2
    return 10*np.log10(power / np.maximum(power.sum(axis=0), 1e-12) + 1e-6)


def audit(codec, packet, audio, ref, deltas):
    result, versions = {}, []
    centers = np.arange(len(ref))*2 + 5
    voiced = np.ones_like(ref, dtype=bool)
    reference_env = envelope(audio)
    for key, delta in deltas.items():
        pred = edited_audio(codec, packet, delta)
        expected = (delta[centers-1]+delta[centers])*.5
        score = measure(ref, track(pred), voiced, expected)
        score["level_db"] = float(20*np.log10(np.linalg.norm(pred)/np.linalg.norm(audio)))
        score["peak"] = float(np.max(abs(pred)))
        score["envelope_mae_db"] = float(np.abs(reference_env-envelope(pred))[:, np.isfinite(ref)].mean())
        if key == "zero":
            score["bands"] = bands(audio, pred)
        result[key] = score
        versions.append(pred)
    return result, versions


def summarize(results):
    summary = {}
    for edit in next(iter(results.values())):
        scores = [clip[edit] for clip in results.values()]
        total = sum(s["base_frames"] for s in scores)
        summary[edit] = dict(frames=total, detected=sum(s["matched_frames"] for s in scores),
                             within_50=sum(s["within_50"] for s in scores),
                             envelope_mae_db=float(np.mean([s["envelope_mae_db"] for s in scores])),
                             mean_level_db=float(np.mean([s["level_db"] for s in scores])),
                             max_peak=max(s["peak"] for s in scores))
        if edit == "zero":
            summary[edit]["bands"] = {
                k: float(np.mean([s["bands"][k] for s in scores])) for k in scores[0]["bands"]}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/ojama-take1.zip"))
    parser.add_argument("--manifest", type=Path, default=Path("data/multi/manifest.json"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--heads", type=Path, required=True, help="Contains paired/ and unshifted/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    manifest = json.loads(args.manifest.read_text(encoding="utf8"))
    check_manifest(manifest)
    models = {"pilot": LocalCodec(args.checkpoint, args.device)}
    if models["pilot"].training_info["manifest"] != sha256(args.manifest):
        raise ValueError("Incorrect dataset manifest")
    for song in ("harugakita", "hato"):
        reserved = [i for i in manifest["clips"] if i["source"] == f"take1/{song}.wav"]
        if not reserved or any(i["role"] not in ("holdout", "blind") for i in reserved):
            raise ValueError(f"Expected reserved song: {song}")
    paths = {n: args.heads/n/"head.pt" for n in ("unshifted", "paired")}
    settings = []
    for name, path in paths.items():
        head = torch.load(path, map_location="cpu", weights_only=True)
        settings.append({k: head[k] for k in ("step", "manifest", "seed", "device", "torch", "songs")})
        if head["unshifted"] != (name == "unshifted") or head["manifest"] != sha256(args.manifest):
            raise ValueError("Incorrect training arm or manifest")
        models[name] = LocalCodec(args.checkpoint, args.device, pitch_head=path, lock_phase=False)
    models["locked"] = LocalCodec(args.checkpoint, args.device, pitch_head=paths["paired"], lock_phase=True)
    if settings[0] != settings[1]:
        raise ValueError("Training settings differ")
    report = dict(checkpoint=models["pilot"].checkpoint, heads={n: sha256(p) for n,p in paths.items()},
                  training=settings[0], device=args.device, seed=421,
                  playback=["source", "pilot_zero", "unshifted_zero", "paired_zero",
                            "locked_zero", "locked_down", "locked_up", "locked_glide"])
    results = {name: {} for name in models}
    args.out.mkdir(parents=True)
    for key, audio in probes(args.archive):
        if key == "metal":
            continue
        packet = models["pilot"].encode(audio)
        ref = track(audio)
        playback = [audio]
        for name, codec in models.items():
            scores, versions = audit(codec, packet, audio, ref, curves(len(audio)))
            results[name][key] = scores
            playback.extend(versions if name == "locked" else versions[:1])
        joined = np.concatenate([np.r_[x, np.zeros(SR//2)] for x in playback])[:-SR//2]
        sf.write(args.out/(key+".wav"), joined*(.9/max(.9, abs(joined).max())), SR, subtype="PCM_24")
    report["scores"] = results
    report["summary"] = {n: summarize(s) for n,s in results.items()}
    print(json.dumps(report["summary"], indent=2))
    (args.out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
