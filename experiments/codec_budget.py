"""Shape and latency probe for the proposed UTVocal decoder, without trained weights.

Run with python experiments/codec_budget.py. No audio is read, saved or played.
"""
import argparse
import platform
import time
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from utvocal.dsp import DecoderProbe, SR, HOP


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    device = torch.device(args.device)
    model = DecoderProbe().eval().to(device)
    print(platform.platform(), torch.__version__, device, torch.get_num_threads(), "threads")
    print("params", sum(p.numel() for p in model.parameters()))
    ref = torch.randn(1, 5 * SR, device=device)
    error = (model.synthesize(model.spectrum(ref)) - ref).abs().max().item()
    assert error < 1e-5, error
    frames = ref.size(1) // HOP
    a = torch.randn(1, frames, 23, device=device)
    a[..., 1] = 0.8
    p = torch.linspace(-1200, 1200, frames, device=device).view(1, -1, 1)
    assert model.excite(p, torch.zeros_like(p)).abs().max().item() == 0
    inputs = (torch.randn(1, frames // 4, 32, device=device), a, p,
              torch.ones_like(p), torch.randn(1, 256, device=device))
    times = []
    for i in range(5 + args.runs):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        out = model(*inputs)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - start) * 1000
        if i >= 5:
            times.append(ms)
        assert out.shape == ref.shape and torch.isfinite(out).all()
    q = torch.tensor(times).quantile(torch.tensor([0.50, 0.95]))
    print("FFT roundtrip max error", error, "shape", list(out.shape))
    print(f"decoder only, random FP32 weights, {len(times)} runs: "
          f"p50={q[0]:.2f}ms p95={q[1]:.2f}ms")


if __name__ == "__main__":
    main()
