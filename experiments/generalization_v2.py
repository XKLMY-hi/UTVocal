"""Frozen, recording-balanced edit and reconstruction audit. No optimization or WAV output."""
import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.check_pitch import track
from experiments.compare_codec import probes
from experiments.material_audit import texture
from utvocal.dsp import SR
from utvocal.inference import LocalCodec
from utvocal.pretrain import corpus
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


def panel(data, split, max_per_family):
    meta, pcm = corpus.load(data, full=True)
    groups = defaultdict(list)
    size = 60
    for row in meta["items"]:
        if row["split"] == split and row["blocks"] >= size:
            groups[row["family"]].append(row)
    # One center-random crop per distinct recording, no replacement or waveform selection.
    for i, (name, records) in enumerate(sorted(groups.items())):
        rng = np.random.default_rng([7721, i])
        for k in rng.permutation(len(records))[:max_per_family]:
            row = records[int(k)]
            offset = int(rng.integers(0, row["blocks"]-size+1))
            start = row["start"]+offset
            wave = pcm[start:start+size].reshape(-1).copy()
            yield dict(family=name, style=row["style"], mode=row["mode"], source=row["source_sha256"],
                       offset=offset, native_rate=row["rate"]), wave


def high_band(x, y):
    n = 4096
    window = np.hanning(n)
    pair = np.lib.stride_tricks.sliding_window_view(np.stack([x, y]), n, axis=1)[:, ::n//2]
    f = np.fft.rfftfreq(n, 1/SR)
    spec = abs(np.fft.rfft(pair*window, axis=-1))**2
    band = spec[..., f >= 22050].sum((1, 2))
    total = spec[0].sum()
    return dict(native_top_db=float(10*np.log10((band[0]+1e-16)/(total+1e-16))),
                rendered_top_db=float(10*np.log10((band[1]+1e-16)/(total+1e-16))))


def edit_stats(reference, output, cents):
    # Reference windows are fixed before scoring the output. Count a missing
    # estimate against the candidate. Restrict both directions to the meter's range.
    good = np.isfinite(reference) & (reference >= 90) & (reference <= 1100)
    measured = track(output, max_hz=1200)
    error = abs(1200*np.log2(measured[good]/reference[good])-cents)
    unvoiced = ~np.isfinite(reference)
    return dict(eligible=int(good.sum()), hits=int((error <= 50).sum()),
                octave=int((abs(error-1200) <= 50).sum()), missed=int((~np.isfinite(error)).sum()),
                originally_undetected=int(unvoiced.sum()), extra=int(np.isfinite(measured[unvoiced]).sum()))


def metrics(record, x, models, base):
    codec = models[record["mode"]]
    p = codec.encode(x)
    y = codec.decode(p)
    ref = track(x, max_hz=1200)
    systems = {"full":y, "muted":codec.decode(replace(p, z=np.zeros_like(p.z)))}
    if base:
        systems["v1"] = base.decode(base.encode(x))
    metrics_by_arm = {k:dict(**texture(x, z), **high_band(x, z)) for k,z in systems.items()}
    edits = {}
    if record["mode"] == "auto":
        for cents in (0, -100, 100):
            z = codec.decode(p, shift_cents=cents) if cents else y
            edits[str(cents)] = edit_stats(ref, z, cents)
    gain = codec.decode(p, gain_db=-3.)
    relative = np.linalg.norm(gain-y*10**(-3/20))/max(np.linalg.norm(y), 1e-10)
    if relative > 1e-5:
        raise ValueError("Unexpected gain curve response")
    return dict(**record, samples=len(x), gain_error=float(relative), systems=metrics_by_arm, edits=edits,
                input_sha256=hashlib.sha256(x.astype("<f4",copy=False)).hexdigest(),
                reference_sha256=hashlib.sha256(np.nan_to_num(ref).astype("<f8")).hexdigest())


def aggregate(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["family"]].append(row)
        parent = row["family"].split("/")[0]
        if parent != row["family"]:
            groups[parent].append(row)
    summary = {}
    for name, members in groups.items():
        out = dict(excerpts=len(members), gain_error=max(r["gain_error"] for r in members),
                   systems={}, edits={})
        for arm in rows[0]["systems"]:
            values = [row["systems"][arm] for row in members]
            out["systems"][arm] = {k:float(np.median([d[k] for d in values if d[k] is not None]))
                                   for k in values[0] if any(d[k] is not None for d in values)}
            out["systems"][arm]["peaks_over_one"] = sum(d["peak"] > 1. for d in values)
        out["beats_muted"] = sum(row["systems"]["full"]["spectral_convergence"] <
                                 row["systems"]["muted"]["spectral_convergence"] for row in members)
        for shift in ("0", "-100", "100"):
            items = [row["edits"][shift] for row in members if shift in row["edits"]]
            if items:
                totals = {key:sum(r[key] for r in items) for key in items[0]}
                out["edits"][shift] = dict(**totals, micro=totals["hits"]/max(1, totals["eligible"]))
        summary[name] = out
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base", type=Path, help="Optional unedited V1 codec")
    parser.add_argument("--ojama", type=Path, help="Optional local, personal-research-only OJaMa comparison")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument("--retune-upper",action="store_true")
    parser.add_argument("--max-per-family", type=int, default=32)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.data.resolve()) or args.max_per_family <= 0:
        parser.error("Use a new report outside the corpus and a positive sample count")
    torch.set_num_threads(2)
    models = {m:V2Codec(args.checkpoint,args.device,mode=m,retune_upper=args.retune_upper and m=="auto")
              for m in ("auto","material")}
    base = LocalCodec(args.base, args.device) if args.base else None
    cases = []
    for item, x in panel(args.data, args.split, args.max_per_family):
        cases.append(metrics(item, x, models, base))
        if len(cases) % 16 == 0:
            print(item["family"], len(cases), flush=True)
    if args.ojama:
        for label, x in probes(args.ojama):
            if label != "metal":
                cases.append(metrics(dict(family="ojama", source=label, mode="auto", native_rate=SR), x,
                                     models, base))
    info = dict(checkpoint=models["auto"].checkpoint, step=models["auto"].step,
                base=base.checkpoint if base else None, corpus=sha256(args.data/"corpus.json"),
                retune_upper=args.retune_upper,script=sha256(Path(__file__)),
                split=args.split, device=args.device, torch=str(torch.__version__), numpy=np.__version__,
                max_per_family=args.max_per_family, summary=aggregate(cases), cases=cases)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(info, stream, indent=2, allow_nan=False)
    for name, result in info["summary"].items():
        print(name, result["excerpts"], "SC",
              {k:round(v["spectral_convergence"], 3) for k,v in result["systems"].items()},
              "pitch", {k:round(v["micro"], 3) for k,v in result["edits"].items()})
