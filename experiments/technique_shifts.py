"""Diagnose vowel-template bias and spectral prompt transfer without tuning on test voices."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import reference_cases as rc, singer_data as ds, singer_probe, train_singer
from experiments.expression_probe import score_units
from experiments.technique_probe import summary
from utvocal import singer_prior as sp, techniques
from utvocal.phrase import PhraseRenderer
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


SPECTRAL = techniques.NAMES[:2]
CANDIDATES = ("full", "half", "pooled", "project", "paired", "guard", "limited")


def matched(panel, mode):
    m = sp.MODES.index(mode)
    count = panel.count[:, 1]
    pitch = panel.pitch[:, 1]
    return (count[:, 0] > 0) & (count[:, m] > 0) & (abs(pitch[:, m]-pitch[:, 0]) <= .5)


def paired(panel, mode, width=2.):
    """Within-vowel, within-singer and nearly within-pitch difference."""
    if not set(panel.names).issubset(ds.allowed("train")):
        raise ValueError("Style shifts must use training performers")
    m = sp.MODES.index(mode)
    diff = panel.query[:, m, ..., :sp.N]-panel.query[:, 0, ..., :sp.N]
    return rc.smooth(diff, matched(panel, mode), width=width)


def project(base, delta):
    # For a fixed register, remove the component aligned with any of the
    # five ordinary vowel contrasts. Do not remove a shared spectral tilt
    # unless it too lies in that subspace. Work on centered log shapes.
    x = base-base.mean(-2, keepdims=True)
    return delta-(delta@np.linalg.pinv(x, rcond=1.e-5))@x


def bounded(delta, limit_db=4.):
    # Bound rather than flatten the largest excursions. Constant shifts
    # have no effect after normalizing a harmonic envelope.
    x = delta-delta.mean(-1, keepdims=True)
    y = np.tanh(x*rc.DB/limit_db)*(limit_db/rc.DB)
    return y-y.mean(-1, keepdims=True)


def candidates(prior, training):
    base = prior.population[0]
    out = {}
    for method in CANDIDATES:
        x = prior.population.copy()
        for name in SPECTRAL:
            m = sp.MODES.index(name)
            delta = x[m]-base
            if method == "half":
                delta *= .5
            elif method == "pooled":
                delta = delta.mean(1, keepdims=True)
            elif method == "project":
                delta = project(base, delta)
            elif method == "paired":
                delta = paired(training, name)
            elif method == "guard":
                delta = bounded(project(base, delta))
            elif method == "limited":
                delta = bounded(delta)
            x[m] = base+delta
        out[method] = sp.SingerPrior(prior.support, x, prior.gains)
    return out


def fit_scores(models, panel):
    # Use held-out natural ordinary vowels as source and matched natural
    # effects as targets. There is no held-out input in the learned shift.
    out = {}
    for mode in SPECTRAL:
        m = sp.MODES.index(mode)
        present = matched(panel, mode)
        for key, model in models.items():
            by_singer = {}
            delta = model.population[m]-model.population[0]
            for s, singer in enumerate(panel.names):
                mask = present[s]
                if not mask.any():
                    continue
                x = panel.query[s, 0, ..., :sp.N][mask]
                y = panel.query[s, m, ..., :sp.N][mask]
                # The ordinary recording itself is the input. Comparing it
                # to itself as a neutral-classifier win would be trivial.
                outcome = singer_probe.controlled(x+delta[mask], x, y, x)
                scores = {k:v for k,v in outcome.items() if k not in ("neutral_win", "paired_win")}
                by_singer[singer] = dict(cells=len(x), **scores)
            if not by_singer:
                raise ValueError("No matched held-out examples")
            macro = {k:float(np.mean([r[k] for r in by_singer.values()])) for k in scores}
            out[mode+"/"+key] = dict(macro=macro, performers=by_singer)
    return out


def run(args):
    source = ds.read(args.data)
    training = ds.aggregate(source, "train")
    validation = ds.aggregate(source, "valid")
    prior, proof = sp.SingerPrior.load(args.singer_prior)
    if proof != train_singer.proof(args.data):
        raise ValueError("Supply the prior belonging to the training split")
    models = candidates(prior, training)
    fits = fit_scores(models, validation)
    for name, r in fits.items():
        print(name, "dB", round(r["macro"]["benefit_db"], 3),
              "effect", round(r["macro"]["prompted_distance_db"], 3), flush=True)

    def factory(score, lead, settings, *, prior):
        method, curves = settings
        return techniques.Techniques(score, lead, curves, prior=prior[method])

    curves = {"neutral":("full", {})}
    curves.update({mode+"/"+k:(k, {mode:1.}) for k in models for mode in SPECTRAL})
    panel = json.loads(args.vowels.read_text(encoding="utf8"))
    if panel["panel"] != "ksnm":
        raise ValueError("Use the development panel")
    codec = V2Codec(args.checkpoint, args.device, retune_upper=True)
    rows = score_units(PhraseRenderer(args.bank, codec), panel, technique_cases=curves,
                       technique_models=dict(prior=models), technique_factory=factory)
    hashes = {k:sha256(v) for k, v in vars(args).items() if isinstance(v, Path) and k not in ("bank", "out")}
    return dict(inputs=hashes, script=sha256(Path(__file__)), device=args.device, torch=str(torch.__version__),
                validation=fits, summary=summary(rows), cases=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", type=Path, default=Path("data/tyc"))
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for name in ("data", "vowels", "checkpoint", "singer-prior", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.bank.resolve()):
        p.error("Use a fresh report path outside the bank")
    torch.set_num_threads(1)
    result = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
    for key, entry in result["summary"].items():
        print(key, entry["vowel"], entry["matched"], entry["within_50"], entry["frames"])
