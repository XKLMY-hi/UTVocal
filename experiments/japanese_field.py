"""Calibrate Japanese vowel contrasts using training songs, without using artist IDs at inference.

Carry an equal vote per singer. Remove the average over vowels so that
a shared recording response is not treated as the Japanese vowel shift.
"""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import aligned_cache, fit_tract as fit, frequency_data as fd, measure_tract as ev
from utvocal.joint import tract as tr
from utvocal.provenance import sha256


SINGERS = ("nit", "pjs")
RATES = (0., .5, 1.)


def contrast(field, pair):
    if len(pair) != 2 or pair[0].name != pair[1].name or pair[0].name not in SINGERS:
        raise ValueError("Expected NIT or PJS training song groups only")
    weights = np.vstack([np.minimum(g.count/4., 1.) for g in pair])
    pitch = np.vstack([g.pitch for g in pair])
    observed = np.vstack([g.env for g in pair])
    i, v = np.where(weights > 0.)
    data = field.collect(pitch[i, v], v, observed[i, v], weights[i, v])
    code = field.solve(data)
    return code-code.mean(0, keepdims=True)


def adjusted(field, delta, rate):
    if not 0. <= rate <= 1.:
        raise ValueError("Use a bounded transfer")
    change = tr.validate(delta, (tr.K, tr.N))
    return tr.Field(field.curve+rate*change[:, None, :], field.prior, harmonic=field.harmonic)


def run(data, root, models, out):
    proof = fit.proof(data)
    groups = {s:fd.halves(root, s) for s in SINGERS}
    extras = {s:dict(credit=aligned_cache.module(s).CREDIT, index=sha256(root/s/"index.json"),
                     training=sorted(k for k, split in aligned_cache.module(s).SPLIT.items() if split == "train"))
              for s in SINGERS}
    result = dict(groups=extras, code=sha256(Path(__file__)), measurements=sha256(Path(ev.__file__)), rows={})
    out.mkdir(exist_ok=False, parents=True)
    for kind in ("plain", "harmonic"):
        src = models/(kind+".json")
        field, saved = tr.Field.load(src)
        if saved != proof or field.harmonic != (kind == "harmonic"):
            raise ValueError("Incompatible source field")
        levels = result["rows"][kind] = {}
        shifts = {s:contrast(field, groups[s]) for s in SINGERS}
        for rate in RATES:
            # The evaluated singer is wholly absent from the vowel update.
            paired = {k:adjusted(field, shifts[other], rate) for k, other in zip(SINGERS, reversed(SINGERS))}
            detail = ev.evaluate(groups, paired)
            summary = ev.summarize(detail)
            levels[str(rate)] = dict(detail=detail, macro=summary)
            ev.print_metrics(kind+"/"+str(rate), summary)
            if rate > 0.:
                # Only use the two-singer model on other singers or held-out songs.
                jp = adjusted(field, np.mean(list(shifts.values()), axis=0), rate)
                dest = out/(kind+"-"+str(rate)+".json")
                jp.save(dest, dict(source=sha256(src), vocalset=saved, additions=extras,
                                   trainer=result["code"], rate=rate,
                                   changes="Add a common Japanese vowel contrast from stable training phones"))
    with (out/"leave-singer-out.json").open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "joint", "models", "out"):
        ap.add_argument("--"+key, type=Path, required=True)
    args = ap.parse_args()
    run(args.data, args.joint, args.models, args.out)
