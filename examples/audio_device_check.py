"""Offline audio backend check. Only PyTorch, the vendor extension and generated signals.
Example: python -I -B audio_device_check.py --device musa
Choose --device npu, musa, cuda or cpu. No credentials, files, network or model weights needed.
This checks operator behavior, not training quality or a guarantee of device residency.
"""

from __future__ import annotations
import argparse
from functools import lru_cache
import importlib
import io
import json
import math
import os
import statistics
import sys
import time
import torch
from torch.nn import functional as F

RATE = 48000
BLOCK = 1024
STEP = 240
PADDING = (BLOCK - STEP) // 2
RADIX = {256: 16, 512: 16, 1024: 32, 2048: 32, 3072: 48, 4096: 64}


def backend(tag):
    info = {"torch": str(torch.__version__), "device": tag}
    if tag == "cpu":
        return torch.device("cpu"), info
    if tag in ("npu", "musa"):
        pkg = importlib.import_module("torch_" + tag)
        info["extension"] = str(getattr(pkg, "__version__", "unknown"))
    ctx = getattr(torch, tag)
    if not ctx.is_available():
        raise RuntimeError("Requested device is unavailable")
    ctx.set_device(0)
    if tag == "npu":
        for op in ("matmul", "conv"):
            config = getattr(ctx, op, None)
            if hasattr(config, "allow_hf32"):
                config.allow_hf32 = False
                info[op + "_hf32"] = bool(config.allow_hf32)
    d = torch.device(tag, 0)
    if hasattr(ctx, "get_device_name"):
        info["model"] = str(ctx.get_device_name(0))
    t = torch.ones(2, device=d)
    if t.device != d or t.sum().item() != 2:
        raise RuntimeError("Device initialization failed")
    return d, info


def sync(dev):
    if dev.type != "cpu":
        getattr(torch, dev.type).synchronize()


def stats(dev):
    if dev.type == "cpu":
        return {}
    ctx = getattr(torch, dev.type)
    out = {}
    for key in ("max_memory_allocated", "max_memory_reserved"):
        fn = getattr(ctx, key, None)
        if fn is not None:
            try:
                out[key + "_MiB"] = round(float(fn()) / 2**20, 1)
            except (AttributeError, RuntimeError, TypeError, NotImplementedError):
                pass
    return out


class Spectrum:
    """Real and imaginary components, FP32 tensors with ordinary autograd."""

    def __init__(self, r, i):
        self.real = r
        self.imag = i
        self.shape = r.shape

    def __add__(self, other):
        return Spectrum(self.real + other.real, self.imag + other.imag)

    def __mul__(self, other):
        a, b = self.real, self.imag
        if isinstance(other, Spectrum):
            c, d = other.real, other.imag
            return Spectrum(a * c - b * d, a * d + b * c)
        return Spectrum(a * other, b * other)

    def abs(self):
        s = self.real.square() + self.imag.square()
        return torch.where(s > 0, s.clamp_min(1.0e-30).sqrt(), 0.0)


@lru_cache(maxsize=32)
def tables(n, device):
    # x[a,b] -> X[v*A+u]. Precompute only small, signal-independent real bases on the CPU.
    a = RADIX[n]
    b = n // a

    def grid(rows, cols, size):
        q = torch.arange(rows, dtype=torch.float64, device="cpu")[:, None]
        p = torch.arange(cols, dtype=torch.float64, device="cpu")[None]
        angle = 2 * math.pi * (q * p % size) / size
        return angle.cos().float(), angle.sin().float()

    def matrix(width):
        c, s = grid(width, width, width)
        return torch.cat((torch.cat((c, -s), 1), torch.cat((s, c), 1)), 0)

    with torch.inference_mode(False), torch.no_grad():
        return tuple(x.to(device) for x in (matrix(a), matrix(b), *grid(b, a, n)))


def transform(r, i=None):
    n = r.shape[-1]
    a = RADIX[n]
    b = n // a
    first, second, c, s = tables(n, r.device)

    def arrange(x):
        return x.reshape(-1, a, b).transpose(1, 2)

    x = arrange(r)
    z = x @ first[:a] if i is None else torch.cat((x, arrange(i)), -1) @ first
    re, im = z.chunk(2, -1)
    left, right = re * c + im * s, im * c - re * s
    y = torch.cat((left.transpose(1, 2), right.transpose(1, 2)), -1) @ second
    return tuple(part.transpose(1, 2).reshape(r.shape) for part in y.chunk(2, -1))


def rfft(x, n=None, norm=None):
    n = x.shape[-1] if n is None else n
    if (
        n not in RADIX
        or norm not in (None, "ortho", "backward")
        or x.dtype != torch.float32
    ):
        raise ValueError("Unexpected real FFT")
    if x.shape[-1] != n:
        x = F.pad(x[..., :n], (0, max(0, n - x.shape[-1])))
    u, v = transform(x)
    h = n // 2
    scale = n**-0.5 if norm == "ortho" else 1.0
    # Force the mathematically real end bins to have exactly zero imaginary part.
    return Spectrum(u[..., : h + 1] * scale, F.pad(v[..., 1:h], (1, 1)) * scale)


def irfft(z, n, norm=None):
    if (
        n not in RADIX
        or norm not in (None, "ortho", "backward")
        or z.shape[-1] != n // 2 + 1
    ):
        raise ValueError("Unexpected inverse FFT")
    r, j = (z.real, z.imag) if isinstance(z, Spectrum) else (z, None)
    full = torch.cat((r, r[..., 1:-1].flip(-1)), -1)
    imag = None
    if j is not None:
        i = j[..., 1:-1]
        imag = torch.cat((F.pad(-i, (1, 1)), i.flip(-1)), -1)
    x, _ = transform(full, imag)
    return x * (n**-0.5 if norm == "ortho" else 1.0 / n)


def stft(x, n, hop_length, *, window, normalized, pad_mode, return_complex):
    if (
        not normalized
        or pad_mode != "constant"
        or not return_complex
        or hop_length != n // 4
    ):
        raise ValueError("Unexpected STFT")
    frame = F.pad(x, (n // 2, n // 2)).unfold(1, n, hop_length)
    z = rfft(frame * window, n, "ortho")
    return Spectrum(z.real.transpose(1, 2), z.imag.transpose(1, 2))


def polar(gain, angle):
    return Spectrum(gain * angle.cos(), gain * angle.sin())


def overlap(blocks, hop=STEP):
    # Polyphase overlap-add. Avoid the col2im scatter while retaining its adjoint.
    b, t, n = blocks.shape
    k = (n + hop - 1) // hop
    parts = F.pad(blocks, (0, k * hop - n)).reshape(b, t, k, hop)
    z = F.pad(parts[:, :, 0, :], (0, 0, 0, k - 1))
    for j in range(1, k):
        z = z + F.pad(parts[:, :, j, :], (0, 0, j, k - 1 - j))
    return z.reshape(b, -1)[:, : (t - 1) * hop + n]


def reference_overlap(blocks):
    b, t, n = blocks.shape
    return F.fold(
        blocks.transpose(1, 2), (1, (t - 1) * STEP + n), (1, n), stride=(1, STEP)
    )[:, 0, 0]


def check_close(value, ref, device, tol):
    if value.device != device:
        raise RuntimeError("An operator returned its output to another device")
    v = value.detach().cpu().double()
    t = ref.detach().cpu().double()
    if v.shape != t.shape or not torch.isfinite(v).all():
        raise ValueError("Nonfinite result or wrong dimensions")
    ratio = float((v - t).norm() / t.norm().clamp_min(1e-10))
    if ratio > tol:
        raise ValueError(f"Relative error {ratio:.4g} exceeds {tol:.4g}")
    return ratio


def phase(device):
    hz = torch.linspace(147, 880, 76800, dtype=torch.float32)
    z = hz.double().cumsum(0) / RATE
    got = hz.to(device).double().cumsum(0) / RATE
    err = float((z - got.detach().cpu().double()).abs().max())
    if got.dtype != torch.float64 or err > 1.0e-7:
        raise ValueError(f"Phase accumulation lost precision, error {err:.5g} cycles")
    return dict(max_cycle_error=err)


def learn(device):
    # An unrelated small convolution and a differentiable period/energy readout.
    g = torch.Generator(device="cpu").manual_seed(722)
    model = torch.nn.Sequential(
        torch.nn.Conv1d(8, 8, 7, dilation=4, padding=12, groups=8),
        torch.nn.SiLU(),
        torch.nn.Conv1d(8, 8, 1),
    ).to(device)
    critic = torch.nn.utils.parametrizations.weight_norm(
        torch.nn.Conv2d(1, 4, (5, 3), stride=(2, 2), padding=(2, 1))
    ).to(device)
    params = list(model.parameters()) + list(critic.parameters())
    opt = torch.optim.AdamW(params, lr=0.001, foreach=False)
    original = [p.detach().cpu().clone() for p in params]
    x = torch.randn((2, 8, 128), generator=g).to(device)
    y = model(x)
    loss = critic(y[:, None]).square().mean() + y.abs().mean()
    loss.backward()
    if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in params):
        raise ValueError("Invalid convolution gradients")
    opt.step()
    if not all(p.isfinite().all() for p in params) or not any(
        not torch.equal(p.detach().cpu(), old) for p, old in zip(params, original)
    ):
        raise ValueError("No finite optimizer update")
    blob = io.BytesIO()
    torch.save(
        {
            "model": model.state_dict(),
            "critic": critic.state_dict(),
            "opt": opt.state_dict(),
        },
        blob,
    )
    blob.seek(0)
    data = torch.load(blob, map_location="cpu", weights_only=True)
    model.load_state_dict(data["model"])
    critic.load_state_dict(data["critic"])
    opt.load_state_dict(data["opt"])
    with torch.no_grad():
        out = critic(model(x)[:, None])
    if out.device != device or not out.isfinite().all():
        raise ValueError("Invalid restored output")
    return dict(optimizer=True, serialized=True)


def numerical(device, portable):
    g = torch.Generator(device="cpu").manual_seed(147)
    worst = {}

    def test(key, fn, t, deriv_tol=0.002):
        def sample(dev, real):
            x = t.to(dev).detach().requires_grad_(True)
            z = fn(x, real)
            weights = (
                torch.linspace(0.1, 1, z.numel(), device="cpu").reshape(z.shape).to(dev)
            )
            grad = torch.autograd.grad((weights * z.square()).mean(), x)[0]
            return z.detach(), grad.detach()

        ref, ref_grad = sample(torch.device("cpu"), False)
        z, grad = sample(device, portable)
        worst[key] = [
            check_close(z, ref, device, 0.0005),
            check_close(grad, ref_grad, device, deriv_tol),
        ]

    for n in RADIX:
        x = torch.randn((2, 3, n), generator=g)

        def fn(t, p):
            v = (rfft if p else torch.fft.rfft)(t, n=n, norm="ortho")
            return torch.cat((v.real, v.imag), -1)

        test("fft" + str(n), fn, x)

    def inverse(x, p):
        if p:
            a = irfft(x, 1024)
            b = irfft(polar(x.exp(), x), 1024, "ortho")
        else:
            a = torch.fft.irfft(x, n=1024)
            b = torch.fft.irfft(torch.polar(x.exp(), x), n=1024, norm="ortho")
        return torch.cat((a, b), -1)

    test("phase_and_inverse", inverse, torch.randn((2, 7, 513), generator=g) * 0.4)
    test(
        "overlap",
        lambda x, p: (overlap if p else reference_overlap)(x),
        torch.randn((2, 31, 1024), generator=g),
    )
    for n in (256, 512, 1024, 2048, 4096):

        def energy(x, p):
            w = torch.hann_window(n, device="cpu").to(x.device)
            z = (stft if p else torch.stft)(
                x,
                n,
                n // 4,
                window=w,
                normalized=True,
                pad_mode="constant",
                return_complex=True,
            )
            return (z.abs() * 1000.0).log1p()

        test("stft" + str(n), energy, torch.randn((2, 9600), generator=g), 0.015)
    return dict(relative_l2=worst)


def speed(device, portable, reps):
    g = torch.Generator(device="cpu").manual_seed(928)
    b = 2
    frames = 100
    x = torch.randn((b, frames * STEP), generator=g).to(device) * 0.08
    x.requires_grad_(True)
    windows = {
        n: torch.hann_window(n, device="cpu").to(device) for n in (256, 1024, 4096)
    }
    win = windows[BLOCK]
    fft = rfft if portable else torch.fft.rfft
    ifft = irfft if portable else torch.fft.irfft
    analysis = stft if portable else torch.stft
    add = overlap if portable else reference_overlap

    def once():
        f = F.pad(x, (PADDING, PADDING)).unfold(1, BLOCK, STEP)
        z = fft(f * win, n=BLOCK, norm="ortho")
        u = (z.abs() + 0.01).log()
        h = ifft(u, n=BLOCK)
        rotation = fft(F.pad(h[..., : BLOCK // 2], (0, BLOCK // 2))).imag
        tmp = z * (polar if portable else torch.polar)(
            1 + 0.1 * torch.tanh(u), rotation
        )
        w = ifft(tmp, n=BLOCK, norm="ortho") * win
        y = add(w)[:, PADDING:-PADDING]
        loss = 0.0
        for n, window in windows.items():
            band = analysis(
                y,
                n,
                n // 4,
                window=window,
                normalized=True,
                pad_mode="constant",
                return_complex=True,
            )
            loss = loss + (1000 * band.abs()).log1p().mean()
        grad = torch.autograd.grad(loss, x)[0]
        return loss.detach(), grad.detach()

    once()
    sync(device)
    clocks = []
    for _ in range(reps):
        start = time.perf_counter()
        loss, grad = once()
        sync(device)
        clocks.append(time.perf_counter() - start)
    if (
        loss.device != device
        or grad.device != device
        or not torch.isfinite(grad).all()
        or not torch.isfinite(loss)
        or not grad.abs().max() > 0
    ):
        raise ValueError("Invalid audio gradient")
    return dict(
        median_ms=round(1000 * statistics.median(clocks), 3),
        audio_seconds=1.0,
        runs=reps,
        loss=float(loss),
        grad_rms=float(grad.square().mean().sqrt()),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", required=True, choices=("cpu", "cuda", "npu", "musa"))
    ap.add_argument("--path", choices=("native", "real", "both"), default="both")
    ap.add_argument("--repeats", type=int, default=3, choices=range(1, 51))
    args = ap.parse_args()
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    dev, info = backend(args.device)
    torch.manual_seed(47)
    torch.use_deterministic_algorithms(True)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    report = {"environment": info, "checks": {}}

    def show(data):
        print(json.dumps(data, allow_nan=False, ensure_ascii=False), flush=True)

    def attempt(key, fn):
        try:
            t = time.monotonic()
            results = fn()
            sync(dev)
            v = dict(ok=True, seconds=round(time.monotonic() - t, 3), **results)
        except Exception as e:
            v = dict(
                ok=False,
                error=type(e).__name__,
                reason=str(e).splitlines()[0][:320] if str(e) else "",
            )
        report["checks"][key] = v
        show({key: v})
        return v["ok"]

    show(info)
    shared = attempt("optimizer", lambda: learn(dev))
    paths = []
    for mode in ("real", "native"):
        if args.path not in (mode, "both"):
            continue
        if mode == "native":
            phase_ok = attempt("phase64", lambda: phase(dev))
        else:
            phase_ok = True
        forward = attempt(mode + "_dsp", lambda: numerical(dev, mode == "real"))
        bench = (
            attempt(mode + "_timing", lambda: speed(dev, mode == "real", args.repeats))
            if forward
            else False
        )
        if shared and phase_ok and forward and bench:
            paths.append(mode)
    show(
        dict(
            passed_paths=paths,
            memory=stats(dev),
            benchmark="audio operators only, not an entire training step",
        )
    )
    return 0 if paths else 2


if __name__ == "__main__":
    sys.exit(main())
