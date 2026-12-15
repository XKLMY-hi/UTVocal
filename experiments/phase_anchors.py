"""Compare phase priors and upper-band control on a frozen V2 model. Metrics only."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from experiments.check_pitch import track
from experiments.compare_codec import probes
from experiments.material_audit import texture
from experiments.numeric_audit import descriptor
from experiments.residual_balance import balance
from utvocal.analysis_v2 import BANDS, PITCH
from utvocal.dsp import HOP, SR, expand
from utvocal.harmonics import phase_track
from utvocal.inference import load_audio
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.v2 import lowpass, silence_gate, strength
from utvocal.voicebank import resolve_entry, scan


def anchors(x, p, orders=16):
    # Correlate with a source-F0-tracking sine/cosine pair and then discard F0.
    # One frozen angle per order is the low-rate alternative to a running phase.
    n = x.shape[-1]
    active = strength(p)
    hz = 440*torch.exp2(p[..., PITCH:PITCH+1]/1200)
    phase = phase_track(hz, active, n)*torch.arange(1, orders+1, device=x.device)
    window = x[..., None]*expand(active.square(), n)
    sin = (window*phase.sin()).reshape(len(x), -1, HOP, orders).mean(2)
    cos = (window*phase.cos()).reshape(len(x), -1, HOP, orders).mean(2)
    result = {"none": None}
    for k in (0, 41, 9):
        def pool(v):
            if not k:
                return v.mean(1, keepdim=True)
            return F.avg_pool1d(v.transpose(1,2), k, 1, k//2, count_include_pad=False).transpose(1,2)
        a, b = pool(sin), pool(cos)
        angle = torch.atan2(b, a)
        result[{0:"static", 41:"slow", 9:"fast"}[k]] = angle
    return result


def amplitude(model, params, hz, correct):
    orders = model.carrier.orders
    freq = hz*orders
    weights = model.carrier.profile(params, hz).clamp(-12, 1).exp()*lowpass(freq)
    power = torch.exp(10*params[..., BANDS])
    total = power[..., :5].sum(-1, keepdim=True)+.5*power[..., 5:6]
    if correct:
        # Match total upper energy, without copying individual source harmonics.
        high = ((freq-3800)/400).clamp(0,1)
        w2 = weights.square()
        expected = (power[..., 4:5]+.5*power[..., 5:6])/total.clamp_min(1e-9)
        observed = (w2*high).sum(-1, keepdim=True)/w2.sum(-1, keepdim=True).clamp_min(1e-9)
        scale = ((expected+1e-7)/(observed+1e-7)).sqrt().clamp(.25,4.)
        weights = weights*(1+high*(scale-1))
    return F.normalize(weights, dim=-1)*total.sqrt()*math.sqrt(2)*strength(params)


def fixed_carrier(params, hz, amp, angle):
    n = params.size(1)*HOP
    phase = phase_track(hz, strength(params), n)
    result = torch.zeros_like(phase[..., 0])
    order = torch.arange(1, amp.shape[-1]+1, device=amp.device, dtype=torch.float32)
    for i in range(0, len(order), 16):
        harmonics = order[i:i+16]
        phi = phase*harmonics
        gain = expand(amp[..., i:i+16], n)
        if i or angle is None:
            tone = phi.sin()*gain
        elif angle.shape[1] == 1:
            tone = (phi+angle).sin()*gain
        else:
            tone = (phi.sin()*expand(angle.cos(), n)+phi.cos()*expand(angle.sin(), n))*gain
        result += tone.sum(-1)
    return result


@torch.inference_mode()
def test(codec, x, pre, midi):
    packet = codec.encode(x)
    p, z = codec.tensors(packet)
    model = codec.model
    wave = torch.tensor(np.pad(x, (0, p.size(1)*HOP-len(x))), device=codec.device)[None]
    angles = anchors(wave, p)
    raw = codec.residual(p, z)
    # Balance only the unconditionally free top band. Do not change low-frequency content.
    upper = torch.where(model.index >= 6, balance(model, raw, p), raw)
    parts = [model.synthesize(spec) for spec in (raw, upper)]
    gate = expand(silence_gate(p), wave.size(1)).squeeze(2)
    targets = dict(identity=440*torch.exp2(p[..., PITCH:PITCH+1]/1200))
    if midi is not None:
        for shift in (-12, 0, 12):
            targets[str(shift)] = torch.full_like(p[..., :1], 440*2**((midi-69+shift)/12))
    info = defaultdict(dict)
    for condition, hz in targets.items():
        amps = [amplitude(model, p, hz, mode) for mode in (False, True)]
        for name, angle, correct in [("sine", "none", 0), ("static", "static", 0), ("slow", "slow", 0),
                                     ("fast", "fast", 0), ("energy", "none", 1), ("combined", "static", 1)]:
            tone = fixed_carrier(p, hz, amps[correct], angles[angle])
            y = ((tone+parts[correct])*gate)[0,:len(x)].cpu().numpy()
            if condition == "identity":
                if name == "sine":
                    np.testing.assert_allclose(y, codec.decode(packet), atol=1e-5, rtol=1e-4)
                info[name][condition] = texture(x, y)
            else:
                pitch = track(y[pre:], max_hz=1200)
                errors = abs(1200*np.log2(pitch/float(hz[0,0,0])))
                info[name][condition] = dict(frames=len(pitch), hits=int((errors<=50).sum()),
                    envelope_mae=float(abs(descriptor(y[pre:])-descriptor(x[pre:])).mean()),
                    median_abs_cents=float(np.nanmedian(errors)) if np.isfinite(errors).any() else None,
                    peak=float(abs(y).max()))
    return dict(info)


def summarize(rows):
    summary = {}
    for kind in {r["source"] for r in rows}:
        sub = [r["systems"] for r in rows if r["source"]==kind]
        systems = {}
        for label in sub[0]:
            out = {}
            for key in sub[0][label]:
                data = [s[label][key] for s in sub]
                out[key] = {k:float(np.median([d[k] for d in data if d[k] is not None]))
                            for k in data[0] if any(d[k] is not None for d in data)}
                if key != "identity":
                    out[key].update(frames=sum(d["frames"] for d in data), hits=sum(d["hits"] for d in data),
                                    macro=float(np.mean([d["hits"]/d["frames"] for d in data])))
                out[key].update(over_one=sum(d["peak"] > 1 for d in data), peak_max=max(d["peak"] for d in data))
            systems[label] = out
        summary[kind] = systems
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bank", type=Path, default=Path("data/tyc"))
    parser.add_argument("--report", type=Path, default=Path("outputs/numeric/v1/report.json"))
    parser.add_argument("--ojama", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.bank.resolve()):
        parser.error("Use a new report outside the bank")
    torch.set_num_threads(2)
    codec = V2Codec(args.checkpoint, args.device)
    inventory = scan(args.bank)
    ref = json.loads(args.report.read_text(encoding="utf8"))
    by_alias = {r["alias"]:r["layer"] for r in ref["reconstruction"]}
    rows = []
    for r in ref["sources"]:
        item = resolve_entry(inventory, r["alias"])
        path = args.bank/item["wav"]
        if sha256(path) != r["file_sha256"]:
            raise ValueError("Source changed")
        x = load_audio(path, start=r["start"], stop=r["stop"], resampler=codec.resampler)
        midi = ref["protocol"]["layers_midi"][by_alias[r["alias"]]]
        rows.append(dict(source="tyc", alias=r["alias"], systems=test(codec, x, r["pre"], midi)))
        if len(rows)%10 == 0:
            print(len(rows), flush=True)
    if args.ojama:
        for name, x in probes(args.ojama):
            if name != "metal":
                rows.append(dict(source="ojama", alias=name, systems=test(codec, x, 0, None)))
    info = dict(summary=summarize(rows), checkpoint=codec.checkpoint, baseline=sha256(args.report),
                device=args.device, cases=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(info, stream, ensure_ascii=False, indent=2, allow_nan=False)
    for kind, systems in info["summary"].items():
        for name, data in systems.items():
            print(kind, name, *[round(data["identity"][k],3) for k in ("snr_db","contour_l1",
                           "4_10_mae_db", "10_16_mae_db","16_24_mae_db","spectral_convergence","peak_max")],
                  [round(data[k]["macro"], 5) for k in ("-12","0","12") if k in data])
