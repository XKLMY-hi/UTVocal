"""Small end-to-end conditional autoencoder for local overfit and holdout checks."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from scipy.fft import dct
from torch import nn

from codec_budget import BINS, HOP, SR, DecoderProbe
from prepare_phase0 import sha256


def analyze(x):
    """Prototype 200 Hz controls. Each window is centered 120 samples into a hop."""
    if x.ndim != 1 or len(x) % (4 * HOP):
        raise ValueError("Input must be mono and padded to 960 samples")
    win = 2048
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(x, (win-HOP)//2), win)[::HOP]
    rms = np.sqrt(np.mean(frames[:, 784:1264]**2, axis=1) + 1e-12)
    mag = np.abs(np.fft.rfft(frames * np.hanning(win), axis=1))[:, :-1]
    bands = np.log(mag.reshape(len(frames), 64, 16).mean(2) + 1e-5)
    envelope = dct(bands, norm="ortho")[:, 1:17] / 16
    power = mag**2 + 1e-10
    flatness = []
    for b in np.split(power, [43, 171, 427], axis=1):
        flatness.append(np.exp(np.log(b).mean(1)) / b.mean(1))
    onset = np.maximum(np.diff(bands, axis=0, prepend=bands[:1]), 0).mean(1)
    # Rough normalized autocorrelation. No supervised or score F0 in this pilot.
    centered = frames - frames.mean(1, keepdims=True)
    ac = np.fft.irfft(np.abs(np.fft.rfft(centered, n=4096))**2)
    ac = ac[:, 48:686] / (ac[:, :1] + 1e-8)
    lag = 48 + ac.argmax(1)
    periodicity = np.clip(ac.max(1), 0, 1)
    voiced = (periodicity > .35) & (rms > .004)
    cents = np.where(voiced, 1200 * np.log2(SR / lag / 440), 0)
    features = np.column_stack([np.log(rms)/5, periodicity, onset, envelope, *flatness])
    return np.column_stack([features, cents, voiced]).astype("float32")


class Pilot(DecoderProbe):
    """Reduced decoder, 4-frame packing, no per-voice reference G yet."""
    def __init__(self):
        super().__init__(width=128, depth=3)
        # No unused identity projection in the single-voice pilot.
        del self.identity
        self.encode_frames = nn.Sequential(nn.Linear(2*BINS+25, 96), nn.GELU())
        self.pack = nn.Sequential(nn.Linear(384, 128), nn.GELU(), nn.Linear(128, 32))
        self.unpack = nn.Sequential(nn.Linear(32, 192), nn.GELU(), nn.Linear(192, 128))
        # Smooth spectral preconditioning, independent of the input and the test set.
        self.register_buffer("scale", (1 + torch.arange(BINS)/12).float().pow(-1.25) * .32)

    def encode(self, wav, controls):
        spec = self.spectrum(wav) / self.scale
        inputs = torch.cat((spec.real, spec.imag, controls), -1)
        h = self.encode_frames(inputs)
        return self.pack(h.reshape(h.size(0), -1, 384))

    def decode(self, z, controls, periodic, noise):
        b, n, _ = controls.shape
        latent = self.unpack(z).reshape(b, n, 32)
        h = self.blocks(self.stem(torch.cat((latent, controls), -1)))
        hr, hi, fr, fi, ng = self.head(h).chunk(5, -1)
        # Gate the harmonic source only. The other paths can operate with no F0.
        spec = (torch.complex(fr, fi) + torch.complex(hr, hi) * periodic
                + F.softplus(ng - 4) * noise) * self.scale
        return self.synthesize(spec)

    @torch.no_grad()
    def prepare(self, wav, params):
        active = params[..., 24:]
        pitch = params[..., 23:24]
        gate = active * params[..., 1:2]
        tone = self.excite(pitch, gate)
        controls = torch.cat((params[..., :23], pitch/1200, active), -1)
        return controls, self.spectrum(tone), self.spectrum(torch.randn_like(wav))


def loss_fn(output, target):
    # Time-domain supervision is intentionally limited to this aligned pilot.
    loss = 0.35 * (output-target).abs().mean() / target.abs().mean().clamp_min(1e-3)
    for size in (256, 1024, 4096):
        w = torch.hann_window(size, device=target.device)
        mag = torch.stft(torch.cat((output, target)), size, size//4, window=w,
                         return_complex=True, normalized=True).abs()
        pred, truth = mag.chunk(2, 0)
        spectral = (pred-truth).square().mean().clamp_min(1e-12).sqrt()
        ref = truth.square().mean().clamp_min(1e-8).sqrt()
        log_diff = (torch.log1p(300*pred)-torch.log1p(300*truth)).abs().mean()
        loss = loss + (spectral/ref + log_diff) / 3
    return loss


def read_set(folder, device):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    examples = []
    for item in manifest["clips"]:
        path = folder / item["file"]
        if sha256(path) != item["sha256"]:
            raise ValueError(f"Changed input: {path}")
        x, rate = sf.read(path, dtype="float32")
        if rate != SR or x.ndim != 1 or not np.isfinite(x).all() or len(x) != item["samples"]:
            raise ValueError(path)
        controls = analyze(x)
        examples.append((item, torch.from_numpy(x)[None].to(device),
                         torch.from_numpy(controls)[None].to(device)))
    return examples


@torch.no_grad()
def evaluate(model, examples, folder=None):
    metrics = {}
    # Don't make training depend on how often or on which files evaluation runs.
    with torch.random.fork_rng(devices=[0] if examples[0][1].is_cuda else []):
        torch.manual_seed(421)
        for item, x, p in examples:
            controls, tone, noise = model.prepare(x, p)
            z = model.encode(x, controls)
            y = model.decode(z, controls, tone, noise)
            muted = model.decode(torch.zeros_like(z), controls, tone, noise)
            if not torch.isfinite(y).all() or y.shape != x.shape:
                raise RuntimeError("Invalid output")
            snr = 10 * torch.log10(x.square().mean() / (x-y).square().mean().clamp_min(1e-12))
            key = Path(item["file"]).stem
            metrics[key] = dict(role=item["role"], loss=loss_fn(y, x).item(),
                                snr_db=snr.item(), zero_z_loss=loss_fn(muted, x).item(),
                                peak=y.abs().max().item())
            if folder:
                # Single common scale for both clips preserves relative loudness.
                gain = .9 / max(.9, x.abs().max().item(), y.abs().max().item())
                a, b = [v[0].cpu().numpy() * gain for v in (x, y)]
                pair = np.concatenate((a, np.zeros(SR//2), b))
                for suffix, signal in (("original", a), ("recon", b), ("ab", pair)):
                    sf.write(folder/f"{key}_{suffix}.wav", signal, SR, subtype="PCM_24")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--data", type=Path, default=Path("data/phase0"))
    parser.add_argument("--out", type=Path, default=Path("outputs/phase0"))
    parser.add_argument("--steps", type=int, default=500, help="Total optimizer steps including resume")
    parser.add_argument("--wave-weight", type=float, default=0.,
                        help="Extra relative waveform RMS loss during training only")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.steps < 1 or not np.isfinite(args.wave_weight) or args.wave_weight < 0:
        parser.error("Use positive --steps and nonnegative --wave-weight")
    torch.set_num_threads(4)
    torch.manual_seed(42)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    examples = read_set(args.data, args.device)
    train = [(x,p) for item,x,p in examples if item["role"] in ("train", "extra")]
    monitoring = [e for e in examples if e[0]["role"] in ("train", "holdout")]
    final = [e for e in examples if e[0]["role"] != "extra"]
    model = Pilot().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015)
    fingerprint = sha256(args.data / "manifest.json")
    step, history = 0, []
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if fingerprint != state["manifest"]:
            raise ValueError("Input manifest changed since checkpoint")
        if state.get("wave_weight", 0.) != args.wave_weight:
            raise ValueError("Use the checkpoint's original --wave-weight")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        step, history = state["step"], state["history"]
        if args.steps < step:
            parser.error("--steps precedes checkpoint")
    else:
        history.append(dict(step=0, scores=evaluate(model, monitoring)))
    print(args.device, "parameters", sum(t.numel() for t in model.parameters()),
          "train", len(train), "holdout", len(examples)-len(train), flush=True)
    start = time.perf_counter()
    while step < args.steps:
        # Equal exposure per clip. Use reproducible 1 s crops in the multi-song run.
        torch.manual_seed(10000 + step)
        x, p = train[step % len(train)]
        if len(train) > 2:
            start_frame = int(np.random.default_rng(step).integers(0, p.size(1)-199))
            x = x[:, start_frame*HOP:(start_frame+200)*HOP]
            p = p[:, start_frame:start_frame+200]
            opt.param_groups[0]["lr"] = .001 if step < 1800 else .0003
        controls, tone, noise = model.prepare(x, p)
        z = model.encode(x, controls)
        y = model.decode(z, controls, tone, noise)
        loss = loss_fn(y, x)
        if args.wave_weight:
            loss = loss + args.wave_weight * (y-x).norm() / x.norm().clamp_min(1e-5)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        step += 1
        if step % 100 == 0 or step == args.steps or step == 1:
            scores = evaluate(model, monitoring)
            history.append(dict(step=step, scores=scores))
            print(step, round(time.perf_counter()-start, 1),
                  {k:round(v["loss"], 4) for k,v in scores.items()}, flush=True)
            tmp = out / "checkpoint.tmp"
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(),
                            step=step, history=history, manifest=fingerprint,
                            wave_weight=args.wave_weight), tmp)
            tmp.replace(out / "checkpoint.pt")
    result = dict(device=args.device, torch=str(torch.__version__), steps=step,
                  wave_weight=args.wave_weight,
                  seconds_this_run=time.perf_counter()-start, manifest=fingerprint,
                  history=history, scores=evaluate(model, final, out))
    if args.device == "cuda":
        result["peak_allocated_mib"] = torch.cuda.max_memory_allocated()/2**20
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["scores"]), flush=True)


if __name__ == "__main__":
    main()
