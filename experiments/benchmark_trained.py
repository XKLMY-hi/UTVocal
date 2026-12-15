"""Warm latency of the trained pilot on a short local WAV, including host transfers."""
import argparse
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from utvocal.dsp import SR
from utvocal.inference import LocalCodec, load_audio
from utvocal.provenance import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--pitch-head", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.runs, args.threads) <= 0:
        parser.error("Use positive runs and thread count")
    torch.set_num_threads(args.threads)
    codec = LocalCodec(args.checkpoint, args.device, pitch_head=args.pitch_head)
    x = load_audio(args.source)
    print(args.device, torch.__version__, args.threads, "threads", len(x)/SR, "seconds",
          "checkpoint", codec.checkpoint)
    if args.pitch_head:
        print("head", sha256(args.pitch_head), "phase lock", codec.lock_phase)
    times = []
    for i in range(args.runs + 5):
        # Both API methods return CPU arrays and synchronize before returning.
        start = time.perf_counter()
        packet = codec.encode(x)
        middle = time.perf_counter()
        audio = codec.decode(packet)
        end = time.perf_counter()
        if audio.shape != x.shape:
            raise RuntimeError("Invalid reconstruction length")
        if i >= 5:
            times.append([middle-start, end-middle, end-start])
    for label, measurements in zip(("encode", "decode", "roundtrip"), np.array(times).T):
        p50, p95 = np.percentile(measurements*1000, [50, 95])
        print(f"{label} {len(times)} runs p50={p50:.2f} ms p95={p95:.2f} ms")


if __name__ == "__main__":
    main()
