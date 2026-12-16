"""Measure optional vocal techniques on a fixed panel of Japanese UTAU vowels."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.expression_probe import score_units
from utvocal import singer_prior, techniques, texture
from utvocal.phrase import PhraseRenderer
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


def variants():
    settings = {"neutral":{}}
    for key in techniques.NAMES:
        for x in (.5, 1.):
            settings[f"{key}/{x:g}"] = {key:x}
    return dict(settings, combined=dict(rough=1., belt=1.), medium=dict(rough=.5, belt=.5),
                soft=dict(breathy=.5, rough=.5))


def summary(rows):
    out = {}
    ref = "neutral"
    for key in rows[0]["scores"]:
        values = [r["scores"][key] for r in rows]
        pitch = {k:sum(x["pitch"][k] for x in values)
                 for k in ("frames", "detected", "within_50", "octave_errors")}
        neutral = np.array([r["retrieval"][ref]["hit"] for r in rows], dtype=bool)
        hit = np.array([r["retrieval"][key]["hit"] for r in rows], dtype=bool)
        effects = {}
        for metric in values[0]["acoustic"]:
            change = np.array([r["scores"][key]["acoustic"][metric] -
                               r["scores"][ref]["acoustic"][metric] for r in rows])
            effects[metric] = dict(median=float(np.median(change)), up=int((change > 0.).sum()),
                                   p10=float(np.percentile(change, 10)), p90=float(np.percentile(change, 90)))
        out[key] = dict(**pitch, peak=max(x["peak"] for x in values),
                        over_one=sum(x["peak"] > 1 for x in values),
                        vowel=int(hit.sum()), gained=int((~neutral & hit).sum()),
                        lost=int((neutral & ~hit).sum()), delta=effects)
        if "same_style" in rows[0]:
            out[key].update(cv_neutral=sum(x["neutral_style"][key]["hit"] for x in rows),
                            matched=sum(x["same_style"][key]["hit"] for x in rows),
                            matched_margin=float(np.median([x["same_style"][key]["margin_db"] for x in rows])))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, default=Path("data/tyc"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=1)
    for name in ("vowels", "checkpoint", "singer-prior", "rough-model", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.bank.resolve()) or args.threads < 1:
        p.error("Use positive threads and a new report path outside the bank")
    torch.set_num_threads(args.threads)
    codec = V2Codec(args.checkpoint, args.device, retune_upper=True)
    renderer = PhraseRenderer(args.bank, codec)
    panel = json.loads(args.vowels.read_text(encoding="utf8"))
    models = dict(prior=singer_prior.SingerPrior.load(args.singer_prior)[0],
                  texture=texture.Texture.load(args.rough_model)[0].to(args.device))
    rows = score_units(renderer, panel, technique_cases=variants(), technique_models=models)
    hashes = {k:sha256(v) for k, v in vars(args).items() if isinstance(v, Path) and k not in ("bank", "out")}
    record = dict(inputs=hashes, device=args.device, torch=str(torch.__version__), curves=variants(),
                  panel=panel["panel"], max_rough=techniques.ROUGH_DEPTH, total=len(rows),
                  script=sha256(Path(__file__)), summary=summary(rows), cases=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2, allow_nan=False)
    for key, entry in record["summary"].items():
        print(key, entry["vowel"], entry["within_50"], entry["frames"], entry["over_one"])
