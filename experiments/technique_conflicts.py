"""Counterfactual: can the supplied prompt's vowel overwrite a recorded vowel?"""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.expression_probe import score_units
from utvocal import techniques, singer_prior as sp
from utvocal.phrase import PhraseRenderer
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


def reassign(prior, offset):
    if offset == 0:
        return prior
    # Rotate only the *difference*. Do not rotate neutral vowels, lyrics,
    # selected recordings, onset boundaries, timbre, or expected labels.
    neutral = prior.population[0]
    shifted = neutral+np.roll(prior.population-neutral, -offset, axis=2)
    return sp.SingerPrior(prior.support, shifted, prior.gains)


def factory(score, lead, settings, *, priors):
    offset, curves = settings
    return techniques.Techniques(score, lead, curves, prior=priors[offset])


def cases():
    table = {"neutral":(0, {})}
    templates = {"neutral":"neutral"}
    for mode in techniques.NAMES[:2]:
        for strength in (.5, 1.):
            code = f"{mode}/{strength:g}"
            for offset in range(sp.K):
                key = f"{code}/{offset}"
                table[key] = (offset, {mode:strength})
                templates[key] = f"{code}/0"
    return table, templates


def summary(rows):
    # All four conflicting labels for a row are correlated probes of one
    # recording. Use counts for interpretation, not independent p-values.
    results = {}
    for mode in techniques.NAMES[:2]:
        for strength in (.5, 1.):
            key = f"{mode}/{strength:g}"
            result = {}
            for source in ("retrieval", "neutral_style", "same_style"):
                correct, kept, decoy, rejected, stable, stable_decoy = 0, 0, 0, 0, 0, 0
                for r in rows:
                    y = r["label"]
                    ok = r[source][key+"/0"]["pred"] == y
                    correct += ok
                    for offset in range(1, sp.K):
                        pred = r[source][key+"/"+str(offset)]["pred"]
                        matches = pred == (y+offset) % sp.K
                        kept += pred == y
                        decoy += matches
                        rejected += pred == -1
                        stable += ok and pred == y
                        stable_decoy += ok and matches
                result[source] = dict(n=len(rows), correct=correct, conflicts=len(rows)*(sp.K-1),
                                      kept=kept, follows_prompt=decoy, ties=rejected,
                                      clean_conflicts=correct*(sp.K-1), stable=stable, stable_decoy=stable_decoy)
            results[key] = result
    return results


def run(a):
    panel = json.loads(a.vowels.read_text(encoding="utf8"))
    if panel["panel"] != "ksnm":
        raise ValueError("Use the CV development panel")
    prior = sp.SingerPrior.load(a.singer_prior)[0]
    models = [reassign(prior, i) for i in range(sp.K)]
    codec = V2Codec(a.checkpoint, a.device, retune_upper=True)
    variants, references = cases()
    rows = score_units(PhraseRenderer(a.bank, codec), panel, technique_cases=variants,
                       technique_factory=factory, technique_models=dict(priors=models), template_keys=references)
    return dict(device=a.device, checkpoint=sha256(a.checkpoint), prior=sha256(a.singer_prior),
                panel=sha256(a.vowels), script=sha256(Path(__file__)), summary=summary(rows), cases=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=Path("data/tyc"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for name in ("checkpoint", "vowels", "singer-prior", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.bank.resolve()):
        parser.error("Choose an unused path outside the voicebank")
    torch.set_num_threads(1)
    report = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
    for name, entry in report["summary"].items():
        print(name, entry["same_style"])
