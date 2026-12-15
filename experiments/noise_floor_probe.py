"""Check if low pitch hit rates in noise reflect the detector or a competing melody."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.signal import butter, sosfiltfilt
import torch

from experiments.check_pitch import track
from experiments.factorial_pitch import PEAKS
from experiments.melody_leakage import source
from utvocal.analysis_v2 import ACTIVE, STRENGTH
from utvocal.dsp import SR
from utvocal.runtime_v2 import V2Codec


LP = butter(6, 3500, fs=SR, output="sos")
TARGET = 247


def measurements(signal, clean):
    # Complementary band-limited meter. Both estimators have no target prior.
    plain = track(signal, max_hz=1200)
    low = track(sosfiltfilt(LP, signal), max_hz=1200)
    # Retained source phase, not total leakage. Remove bins near a stationary
    # target (including harmonics) before correlating with the dry source.
    f = np.fft.rfftfreq(len(signal), 1/SR)
    keep = (f >= 80) & (f < 4000) & (abs(f-np.rint(f/TARGET)*TARGET) > 20)
    x, y = np.fft.rfft(np.stack((clean,signal))*np.hanning(len(signal)))[:,keep]
    aligned = abs(np.vdot(x,y).real)/np.vdot(x,x).real
    mag = abs(np.fft.rfft(signal*np.hanning(len(signal))))**2
    share = mag[keep].sum()/max(1e-12, mag[(f >= 80)&(f < 4000)].sum())
    out = dict(aligned_source=float(aligned), off_target_power=float(share), frames=len(low))
    for label, hz in (("full",plain), ("low",low)):
        out[label+"_detected"] = int(np.isfinite(hz).sum())
        out[label+"_hits"] = int((abs(1200*np.log2(hz/TARGET)) <= 50).sum())
    return out


@torch.inference_mode()
def experiment(codec):
    for i in (0,2,4):
        for f0 in (190,310):
            for shape in ("vibrato","glide","scoops"):
                key = 971+i
                clean = source(PEAKS[i], f0, shape, key, None)
                # Build the matched ideal with the same spectral shape, initial
                # phases, noise waveform and RMS as the source, at a fixed target.
                ideal = source(PEAKS[i], TARGET, "flat", key, None)
                for snr in (10, 6, 3, 0):
                    noise = source(PEAKS[i], f0, shape, key, snr)-clean
                    x = clean+noise
                    packet = codec.encode(x)
                    params, z = codec.tensors(packet)
                    q = codec.quadrature(packet)
                    target = torch.full_like(params[..., :1], 1200*np.log2(TARGET/440))
                    def render(p):
                        r = codec.residual(p, z)
                        return codec.model.render(r, p, target, q)[0].cpu().numpy()
                    # Upper bound only: reference is known to be voiced throughout.
                    # We never enable this assumption on natural or unpitched inputs.
                    raised = params.clone()
                    raised[...,STRENGTH] = raised[...,ACTIVE]
                    outputs = dict(actual=render(params), ideal=ideal+noise, noise=noise,
                                   force_if_active=render(raised), original=x)
                    yield dict(filter=i, style=shape, source_hz=f0, snr=snr,
                               systems={k:measurements(y, clean) for k,y in outputs.items()})


def summarize(cases):
    groups = defaultdict(list)
    for row in cases:
        groups[row["snr"]].append(row["systems"])
    output = {}
    for snr, records in groups.items():
        out = {}
        for label in records[0]:
            items = [r[label] for r in records]
            stats = {k:int(sum(r[k] for r in items)) for k in
                     ("frames","full_detected","full_hits","low_detected","low_hits")}
            stats.update({k:float(np.median([r[k] for r in items])) for k in
                          ("aligned_source","off_target_power")})
            out[label] = stats
        output[snr] = out
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new report path")
    torch.set_num_threads(2)
    codec = V2Codec(args.checkpoint, args.device)
    cases = list(experiment(codec))
    summary = summarize(cases)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(dict(checkpoint=codec.checkpoint, device=args.device, summary=summary, cases=cases),
                  f, indent=2, allow_nan=False)
    for snr, values in summary.items():
        print(snr, "full/low-band hits, aligned dry projection, off-target energy")
        for k, r in values.items():
            print(k, r["full_hits"], r["low_hits"], "/", r["frames"],
                  round(r["aligned_source"],4), round(r["off_target_power"],4))
