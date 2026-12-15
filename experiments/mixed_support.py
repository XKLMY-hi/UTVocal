"""Separate low-band periodic confidence from the amount of diffuse sound.

This is a front-end ablation on frozen weights. Only signal-derived inputs may
reach the renderers. True source and destination values are reserved for scoring.
"""
import argparse
import json
import math
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy import fft
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, sosfilt, sosfiltfilt
import torch

from experiments.factorial_pitch import PEAKS
from experiments.melody_leakage import source
from experiments.noise_floor_probe import TARGET, measurements, summarize
from utvocal import analysis_v2 as ac
from utvocal import mixed as adaptive
from utvocal.dsp import SR, HOP, FFT
from utvocal.runtime_v2 import V2Codec


LP = butter(6, 3500, fs=SR, output="sos")


def centered(x):
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(x, (ac.WINDOW-HOP)//2), ac.WINDOW)[::HOP]


def difference_power(frames, hz):
    # Subtract two windows a period apart. Retain the resulting band energies,
    # not the phase or the samples. Interpolate where the delay is fractional.
    positions = np.arange(FFT)+(ac.WINDOW-FFT)//2
    half = SR/(2*hz[:,None])
    pairs = ac.at(frames, positions+half)-ac.at(frames, positions-half)
    w = np.hanning(FFT+1)[:-1]
    energy = abs(fft.rfft(pairs*w))**2/(FFT*(w@w))
    energy[:,[0,-1]] *= .5
    bands = np.add.reduceat(energy, ac.LIMITS[:-1], axis=1)
    return uniform_filter1d(bands, 5, axis=0, mode="nearest")


def estimate(x, p):
    # Shape correction never consults the requested pitch. It is frozen once per take.
    low = sosfiltfilt(LP, x).astype("float32")
    hz, confidence = ac.periodic(centered(low))
    cents = 1200*np.log2(hz/440)
    diff = abs(cents-p[:,ac.PITCH])
    consistency = abs(cents-median_filter(cents, size=7, mode="nearest"))
    reliable = (diff < 80) & (consistency < 80) & (p[:,ac.ACTIVE] == 1)
    score = ((confidence-.65)/.18).clip(0,1)*reliable
    score = np.minimum(score, median_filter(score, size=7, mode="nearest"))
    weight = score**2*(3-2*score)
    lifted = p.copy()
    lifted[:,ac.STRENGTH] = np.maximum(weight, p[:,ac.STRENGTH])
    # Use the low-band estimate only where supported by both pitch trackers.
    lifted[:,ac.PITCH] += weight*(cents-lifted[:,ac.PITCH])
    powers = np.exp(10*p[:,ac.BANDS])
    noise = difference_power(centered(x), hz)
    # Attenuate spurious high-order differences during a fast change of pitch.
    # Use a smooth floor instead of classifying a near-clean frame as noisy.
    total = noise[:, :6].sum(1)/np.maximum(powers[:, :6].sum(1), 1e-9)
    scale = ((total-.001)/.006).clip(0,1)*weight
    floor = np.minimum(noise, powers*.98)*scale[:,None]
    return lifted, floor.astype(np.float32)


@torch.inference_mode()
def render(codec, x, target_hz=TARGET, *, refined=False):
    packet = codec.encode(x)
    x = np.pad(x, (0, len(packet.frames)*HOP-len(x)))
    model = codec.model
    samples = torch.tensor(x, device=codec.device)[None]
    p, z = codec.tensors(packet)
    target = None if target_hz is None else torch.full_like(p[...,:1], 1200*np.log2(target_hz/440))
    original = model.render(codec.residual(p,z), p, p[...,ac.PITCH:ac.PITCH+1] if target is None else target,
                            codec.quadrature(packet))
    updated, floor = (adaptive.analyze if refined else estimate)(x, packet.frames)
    n = torch.tensor(floor, device=codec.device)[None]
    v = torch.tensor(updated, device=codec.device)[None]
    if target is None:
        target = v[...,ac.PITCH:ac.PITCH+1]
    q = model.carrier.quadrature(model.carrier.analyze_phase(samples, v))
    residual = codec.residual(v, model.encode(samples, v))
    lifted = model.render(residual, v, target, q)
    if refined:
        tone, combined = adaptive.separate(model, v, residual, n, 9941)
        mixed = model.render(combined, tone, target, q)
        return {k:t[0,:packet.samples].cpu().numpy()
                for k,t in [("plain",original), ("lift",lifted), ("mix",mixed)]}
    # Generate diffuse sound independently. Do not preserve the source's comb pattern.
    aperiodic = v.clone()
    aperiodic[...,ac.BANDS] = n.clamp_min(1e-14).log()*.1
    tone = v.clone()
    tone[...,ac.BANDS] = (torch.exp(10*v[...,ac.BANDS])-n).clamp_min(1e-12).log()*.1
    rng = torch.Generator(device=codec.device).manual_seed(9941)
    noise = torch.randn(samples.shape, device=samples.device, generator=rng)
    shaped = model.amplitude(aperiodic)*model.low*model.spectrum(noise)*math.sqrt(8/3)
    mixed = model.render(residual+shaped, tone, target, q)
    return {k:t[0,:packet.samples].cpu().numpy()
            for k,t in [("plain",original), ("lift",lifted), ("mix",mixed)]}


def trial(codec, *, refined=False):
    for i in (0,2,4):
        for f0 in (190,310):
            for shape in ("vibrato","glide","scoops"):
                key = 971+i
                clean = source(PEAKS[i], f0, shape, key, None)
                ideal = source(PEAKS[i], TARGET, "flat", key, None)
                for snr in (30, 10, 6, 3, 0):
                    wave = source(PEAKS[i], f0, shape, key, snr)
                    systems = render(codec, wave, refined=refined)
                    systems["ideal"] = ideal+(wave-clean)
                    yield dict(filter=i, style=shape, source_hz=f0, snr=snr,
                               systems={k:measurements(y, clean) for k,y in systems.items()})
        print("filter",i,"complete",flush=True)


def validation(codec, *, refined=False):
    # Different source notes, filters, trajectory, noise coloration and SNR than the ablation.
    for i in (1,3):
        for f0 in (155,255,350):
            for noise in ("white","low","high"):
                key = 1492+i
                clean = source(PEAKS[i], f0, "scoops", key, None)
                ideal = source(PEAKS[i], TARGET, "flat", key, None)
                z = np.random.default_rng(key+f0).normal(size=len(clean))
                if noise != "white":
                    z = sosfilt(butter(3, 4200, btype=noise+"pass", fs=SR, output="sos"), z)
                z = z/np.sqrt(np.mean(z**2))
                for snr in (18, 8, 4, 1):
                    x = (.1*10**(-snr/20)*z).astype("float32")
                    systems = render(codec, clean+x, refined=refined)
                    systems["ideal"] = ideal+x
                    yield dict(filter=i, noise=noise, source_hz=f0, snr=snr,
                               systems={k:measurements(y, clean) for k,y in systems.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    parser.add_argument("--validation", action="store_true")
    parser.add_argument("--refined", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new report")
    torch.set_num_threads(2)
    codec = V2Codec(args.checkpoint, args.device)
    cases = list((validation if args.validation else trial)(codec, refined=args.refined))
    summary = summarize(cases)
    groups = {}
    if args.validation:
        groups = {k:summarize([r for r in cases if r["noise"]==k]) for k in ("white","low","high")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(dict(checkpoint=codec.checkpoint, device=args.device, summary=summary, groups=groups,
                       method=adaptive.VERSION if args.refined else "initial", cases=cases),
                  f, indent=2, allow_nan=False)
    for snr, values in summary.items():
        print(snr, "full/low hits, aligned source, off-target power")
        for k, r in values.items():
            print(k, r["full_hits"], r["low_hits"], "/", r["frames"],
                  round(r["aligned_source"],4), round(r["off_target_power"],4))
