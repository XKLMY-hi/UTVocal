"""Counterfactual test: change only voiced pitch controls, remeasure the waveform."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
import torch

from utvocal.dsp import SR, HOP
from utvocal.inference import LocalCodec, load_audio
from utvocal.provenance import sha256


def track(audio, *, max_hz=800):
    """Independent detector: 50 ms windows at 10 ms intervals, default 80 to 800 Hz."""
    if not 80 < max_hz < SR//2:
        raise ValueError("Invalid detector range")
    size = SR // 20
    frames = np.lib.stride_tricks.sliding_window_view(audio, size)[::2*HOP].astype(float)
    frames -= frames.mean(1, keepdims=True)
    # Normalize each overlapping pair by the sum of its own two energies.
    corr = np.fft.irfft(abs(np.fft.rfft(frames, n=2*size))**2)
    energy = np.pad(np.cumsum(frames**2, axis=1), ((0, 0), (1, 0)))
    lag = np.arange(int(SR/max_hz)-1, SR//80+2)
    denom = energy[:, size-lag] + energy[:, -1:] - energy[:, lag]
    n = 2*corr[:, lag] / np.maximum(denom, 1e-12)
    local = np.where((n[:, 1:-1] > n[:, :-2]) & (n[:, 1:-1] >= n[:, 2:]), n[:, 1:-1], 0)
    index = 1 + np.argmax(local >= .95*local.max(1, keepdims=True), axis=1)
    a, b, c = (n[np.arange(len(n)), index+i] for i in (-1, 0, 1))
    dx = .5*(c-a) / np.maximum(2*b-a-c, 1e-12)
    valid = (local.max(1) >= .75) & (energy[:, -1] > size*.004**2)
    hz = SR / (lag[index] + dx.clip(-.5, .5))
    return np.where(valid, hz, np.nan)


def measure(base, edited, voiced, target):
    diff = 1200*np.log2(edited/base)
    usable = voiced & np.isfinite(base)
    selected = usable & np.isfinite(diff)
    matched = diff[selected]
    error = np.abs(matched - np.broadcast_to(target, diff.shape)[selected])
    return dict(base_frames=int(usable.sum()), matched_frames=len(matched),
                median_cents=float(np.median(matched)) if len(matched) else None,
                median_abs_error=float(np.median(error)) if len(error) else None,
                within_50=int((error <= 50).sum()))


def edited_audio(codec, packet, cents):
    if codec.head is not None:
        return codec.decode(packet, shift_cents=cents)
    # Old model: change only the pitch column, as in the original probe.
    frames = packet.frames.copy()
    delta = np.asarray(cents)
    if delta.ndim:
        delta = np.pad(delta, (0, len(frames)-len(delta)), mode="edge")
    frames[:, 23] += delta*frames[:, 24]
    return codec.decode(replace(packet, frames=frames))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--pitch-head", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists() or len({s.stem.casefold() for s in args.sources}) != len(args.sources):
        parser.error("Use a new output folder and distinct source names")
    torch.set_num_threads(4)
    codec = LocalCodec(args.checkpoint, pitch_head=args.pitch_head)
    report = dict(checkpoint=codec.checkpoint, seed=421, clips={}, lock_phase=bool(codec.head and codec.lock_phase),
                  pitch_head=sha256(args.pitch_head) if args.pitch_head else None)
    args.out.mkdir(parents=True)
    for source in args.sources:
        audio = load_audio(source)
        if len(audio) < SR//20:
            parser.error("Expected at least 50 ms")
        packet = codec.encode(audio)
        baseline = codec.decode(packet)
        reference = track(baseline)
        voiced = packet.frames[5::2, 24][:len(reference)] > 0
        scores = {}
        versions = [baseline]
        for cents in (-200, 200):
            edited = edited_audio(codec, packet, cents)
            scores[str(cents)] = measure(reference, track(edited), voiced, cents)
            versions.append(edited)
        report["clips"][source.stem] = scores
        joined = np.concatenate([np.r_[x, np.zeros(SR//2)] for x in versions])[:-SR//2]
        sf.write(args.out / (source.stem + ".wav"), joined*(.9/max(.9, abs(joined).max())),
                 SR, subtype="PCM_24")
    result = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "report.json").write_text(result, encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
