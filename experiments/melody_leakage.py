"""Cross changing source melodies, independent targets and additive noise.

A good constant-tone result alone does not establish pitch independence. A supplied
melody must override vibrato from the reference, including when pitch estimates vary.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.check_pitch import track
from experiments.factorial_pitch import PEAKS, response
from experiments.verify_extremes import difference_pitch
from utvocal.analysis_v2 import STRENGTH
from utvocal.dsp import HOP, SR
from utvocal.runtime_v2 import V2Codec


def melody(t, style):
    if style == "flat":
        return np.zeros_like(t)
    if style == "vibrato":
        return 95*np.sin(2*np.pi*4.5*t)
    if style == "glide":
        return 370*np.tanh(4*(t-1))
    if style == "scoops":
        return 145*np.sin(2*np.pi*t)+56*np.sin(6*np.pi*t+.5)
    raise ValueError(style)


def source(peaks, f0, style, seed, snr):
    time = np.arange(2*SR)/SR
    rng = np.random.default_rng(seed)
    hz = f0*2**(melody(time, style)/1200)
    phase = np.cumsum(hz)*(2*np.pi/SR)
    x = np.zeros_like(time)
    for order in range(1, 41):
        f = hz*order
        if f.min() >= 6400:
            break
        gain = 10**(response(f, peaks, -6)/20)*np.clip((6400-f)/500, 0, 1)
        x += gain*np.sin(phase*order+rng.uniform(0, 2*np.pi))
    x *= .1/np.sqrt(np.mean(x*x))
    if snr is not None:
        x += .1*10**(-snr/20)*rng.normal(size=len(x))
    return x.astype("float32")


def score(signal, source_curve, target_curve):
    out = {}
    for meter, hz in [("xcorr", track(signal, max_hz=1200)), ("diff", difference_pitch(signal))]:
        t = np.arange(len(hz))*2+.5*(SR//20)/HOP-.5
        target = np.interp(t, np.arange(len(target_curve)), target_curve)
        delta = np.interp(t, np.arange(len(source_curve)), source_curve)
        error = 1200*np.log2(hz/440)-target
        # All missed frames count against pitch accuracy. Estimate residual
        # movement only on detected frames within 200 cents, report coverage.
        good = np.isfinite(error) & (abs(error)<200)
        slope = p95 = None
        if good.sum() > .7*len(t):
            u = delta[good]-delta[good].mean()
            slope = float((u@error[good])/max(u@u, 1e-10))
            p95 = float(np.percentile(abs(error[good]),95))
        out[meter] = dict(total=len(hz), within=int((abs(error)<=50).sum()),
                          detected=int(np.isfinite(hz).sum()), retained=int(good.sum()),
                          abs_slope=abs(slope) if slope is not None else None, p95_cents=p95)
    return out


@torch.inference_mode()
def evaluate(codec):
    records = []
    for i in (0, 2, 4):
        for source_hz in (190, 310):
            for style in ("vibrato", "glide", "scoops"):
                for snr in (None, 20., 10., 3.):
                    wave = source(PEAKS[i], source_hz, style, 971+i, snr)
                    packet = codec.encode(wave)
                    p, z = codec.tensors(packet)
                    q = codec.quadrature(packet)
                    model = codec.model
                    residual = codec.residual(p, z)
                    times = (np.arange(len(packet.frames))+.5)*HOP/SR
                    src = melody(times, style)
                    base = 1200*np.log2(247/440)
                    for curve in ("flat","vibrato"):
                        target = np.full_like(src, base)
                        if curve == "vibrato":
                            target += 57*np.sin(2*np.pi*5.6*times+.4)
                        value = torch.tensor(target, dtype=p.dtype, device=p.device)[None,:,None]
                        raw = model.render(residual,p,value,q)
                        carrier = model.render(torch.zeros_like(residual),p,value,q)
                        plain = model.render(residual,p,value,None)
                        systems = {k:score(y[0].cpu().numpy(), src, target)
                                   for k,y in (("full",raw), ("tone",carrier), ("no_phase",plain))}
                        records.append(dict(shape=i, style=style, f0=source_hz, target=curve,
                                            snr=snr, periodic=float(packet.frames[:, STRENGTH].mean()),
                                            systems=systems))
        print("filter", i, len(records), flush=True)
    return records


def summarize(rows):
    panels = defaultdict(list)
    for row in rows:
        tag = "clean" if row["snr"] is None else str(int(row["snr"]))
        panels[tag].append(row)
        panels[tag+"/"+row["target"]].append(row)
    result = {}
    for tag, group in panels.items():
        out = {"periodic":float(np.mean([r["periodic"] for r in group]))}
        for key in ("full", "tone", "no_phase"):
            out[key] = {}
            for meter in ("xcorr", "diff"):
                records = [r["systems"][key][meter] for r in group]
                counts = {k:sum(d[k] for d in records) for k in ("total","within","detected","retained")}
                usable = [d for d in records if d["abs_slope"] is not None]
                out[key][meter] = dict(**counts, rate=counts["within"]/counts["total"],
                    eligible=len(usable), cases=len(records),
                    mean_abs_slope=float(np.mean([d["abs_slope"] for d in usable])) if usable else None,
                    median_p95=float(np.median([d["p95_cents"] for d in usable])) if usable else None)
        result[tag] = out
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=("cuda", "cpu"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new report")
    torch.set_num_threads(2)
    codec = V2Codec(args.checkpoint, args.device)
    rows = evaluate(codec)
    summary = summarize(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(dict(checkpoint=codec.checkpoint, device=args.device, summary=summary, cases=rows),
                  stream, allow_nan=False, indent=2)
    for k, value in summary.items():
        if "/" not in k:
            print(k, value["full"]["xcorr"], value["full"]["diff"]["rate"])
