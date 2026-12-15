"""Separate regenerated upper-band energy from filtering at import. Validation and training only."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from utvocal import bandwidth
from utvocal.analysis_v2 import PITCH
from utvocal.dsp import FFT, SR
from utvocal.pretrain import corpus
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


def excerpts(data, limit, *, validation_only=False):
    # Read only recordings used for this diagnostic, verifying their complete PCM.
    # Use the same random starts as residual_probe for the held-out domain.
    meta, pcm = corpus.load(data, verify=False, full=True)
    groups = defaultdict(list)
    for row in meta["items"]:
        if row["blocks"] < 60:
            continue
        if row["split"] == "valid" or (not validation_only and row["split"] == "train" and
                                        row["family"].split("/")[0] in {"lux", "nitech"}):
            groups[row["family"]].append(row)
    names = sorted(groups, key=lambda k: (groups[k][0]["split"] != "valid", k))
    selected = []
    for i, name in enumerate(names):
        rng = np.random.default_rng([7721, i])
        for j in rng.permutation(len(groups[name]))[:limit]:
            row = groups[name][int(j)]
            offset = int(rng.integers(0, row["blocks"]-59))
            selected.append((row,offset))
    for row,offset in sorted(selected, key=lambda r: r[0]["start"]):
        full = pcm[row["start"]:row["start"]+row["blocks"]]
        if corpus.digest(full) != row["pcm_sha256"]:
            raise ValueError("PCM fingerprint changed")
        yield row, offset, full[offset:offset+60].reshape(-1).copy()


def known_bandwidth(rate, device):
    hz = torch.fft.rfftfreq(FFT, 1/SR, device=device)
    if rate >= SR:
        return torch.ones_like(hz)
    # Remove predicted texture in the stopband of the input's resampler.
    t = ((hz/(rate/2)-.963)/.027).clamp(0, 1)
    return (.5+.5*torch.cos(torch.pi*t))


def adjust_tiles(model, source, residual):
    # Upper-band energy oracle at the cost of four extra controls per frame.
    spectra = model.spectrum(torch.cat((source, model.synthesize(residual))))
    edges = (20000, 21000, 22050, 23000, 24001)
    bins = [(f*FFT+SR-1)//SR for f in edges]
    out = residual.clone()
    for l,r in zip(bins[:-1], bins[1:]):
        a,b = spectra[..., l:r].abs().square().sum(-1, keepdim=True).chunk(2)
        gain = ((a+1e-14)/(b+1e-14)).sqrt().clamp(max=4.)
        out[..., l:r] *= gain
    return out


def calibration(model, source, residual, subframes=4, pieces=2, cap=48.):
    """Calibrate all bins of each contiguous upper band, preserving complex phase."""
    spectra = model.spectrum(torch.cat((source, model.synthesize(residual))))
    edges = (20000, 22050, 24001) if pieces == 2 else (20000, 21000, 22050, 23000, 24001)
    bins = [(f*FFT+SR-1)//SR for f in edges]
    out = residual.clone()
    for l,r in zip(bins[:-1], bins[1:]):
        power = spectra[..., l:r].abs().square().sum(-1)
        a,b = power.reshape(len(power),-1,subframes).mean(-1).chunk(2)
        gain = (a/(b+1e-18)).sqrt().clamp(max=cap)
        out[..., l:r] *= gain.repeat_interleave(subframes,dim=1)[...,None]
    return out


def measures(signals):
    n = 4096
    x = np.stack(list(signals.values())).astype(float)
    frames = np.lib.stride_tricks.sliding_window_view(x, n, axis=1)[:, ::n//2]
    power = np.abs(np.fft.rfft(frames*np.hanning(n), axis=2))**2
    f = np.fft.rfftfreq(n, 1/SR)
    total = power[0].sum()+1e-16
    result = {}
    for key, start, stop in (("body",0,16000), ("presence",16000,20000),
                             ("shoulder",20000,22050), ("top",22050,24001)):
        p = power[..., (f >= start) & (f < stop)].sum((1,2))/total
        result[key] = 10*np.log10(p+1e-16)
    result["snr"] = 10*np.log10((np.square(x[0]).sum()+1e-20) /
                                (np.square(x-x[:1]).sum(1)+1e-20))
    return {name:{k:float(v[i]) for k,v in result.items()} for i,name in enumerate(signals)}


@torch.inference_mode()
def score(codec, x, rate):
    packet = codec.encode(x)
    p, residual, q = codec.prepare(packet)
    y = torch.tensor(x, device=codec.device)[None]
    systems = dict(original=x)
    share = bandwidth.analyze(codec.model.spectrum(y))
    arms = dict(plain=residual,
                limited=residual*known_bandwidth(rate, y.device),
                tiles=adjust_tiles(codec.model, y, residual),
                dual5=calibration(codec.model, y, residual,1),
                dual20=calibration(codec.model, y, residual),
                quad20=calibration(codec.model, y, residual,4,4),
                share=bandwidth.restore(codec.model,residual,p,share))
    audio = codec.model.render(torch.cat(list(arms.values())),p,p[..., PITCH:PITCH+1],q)
    systems.update(zip(arms,audio.cpu().numpy(),strict=True))
    return measures(systems)


def aggregate(cases):
    groups = defaultdict(list)
    for row in cases:
        name = row["family"]
        groups[name.split("/")[0] if name.startswith("vocalset/") else name].append(row["values"])
    report = {}
    for name, rows in groups.items():
        arms = {}
        for arm in rows[0]:
            values = {k:np.array([r[arm][k] for r in rows]) for k in rows[0][arm]}
            errors = {k:abs(np.maximum(values[k],-110) -
                            np.maximum([r["original"][k] for r in rows],-110))
                      for k in ("body", "presence", "shoulder", "top")}
            arms[arm] = dict(median={k:float(np.median(v)) for k,v in values.items()},
                             median_abs_db={k:float(np.median(v)) for k,v in errors.items()},
                             top_gt_60=int((values["top"] > -60).sum()),
                             p95_top=float(np.percentile(values["top"],95)))
        report[name] = dict(n=len(rows), systems=arms)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=32)
    p.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    a = p.parse_args()
    if a.out.exists() or a.out.resolve().is_relative_to(a.data.resolve()) or a.limit <= 0:
        p.error("Use a fresh output outside the corpus and a positive limit")
    torch.set_num_threads(2)
    models = {m:V2Codec(a.checkpoint,a.device,mode=m,split_high=False) for m in ("auto", "material")}
    cases = []
    for row, offset, audio in excerpts(a.data,a.limit):
        result = score(models[row["mode"]], audio, row["rate"])
        cases.append(dict(source=row["source_sha256"], family=row["family"], role=row["split"],
                          start=offset, native_rate=row["rate"], values=result))
    summary = aggregate(cases)
    for name, group in summary.items():
        print(name, group["n"], "top/shoulder error",
              {arm:(round(v["median"]["top"],2),round(v["median_abs_db"]["shoulder"],2))
               for arm,v in group["systems"].items()})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x",encoding="utf8") as stream:
        json.dump(dict(cases=cases, summary=summary, checkpoint=models["auto"].checkpoint,
                       corpus=sha256(a.data/"corpus.json"), device=a.device, torch=str(torch.__version__),
                       numpy=np.__version__),stream,indent=2,allow_nan=False)
