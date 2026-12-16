"""Test learned transitions on independent Kodoku songs. Local research only.

Keep the raw written key. The optional scalar uses other songs by the same
performer. Individual style coefficients, voice parameters, waveforms and
spectra are never written. Only per-song numerical diagnostics are saved.
"""

import argparse
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import joint_pitch as jp, kodoku_refs as kd
from utvocal.dsp import HOP
from utvocal.joint import intonation as it
from utvocal.provenance import sha256


def subset(case, n):
    if n is None or len(case.units) <= n:
        return np.ones(len(case.rows), bool)
    return (case.rows+1)*HOP < case.units[n].note.start


def style(support, table, limit):
    return it.infer([tuple(arr[subset(table[k][0], limit)] for arr in table[k][1]) for k in support])


def evaluate(a):
    tic = time.perf_counter()
    models, _ = jp.verified(a)
    models["baseline"] = jp.tuning.Tuner.load(a.tuner)
    bank = {}
    for row in kd.kd.read(a.held):
        cat = np.asarray([kd.general.category(e) for e in row.events])
        s = jp.tp.song(row.key, kd.general.grid(row.events), row.f0, row.score_samples+HOP, cat)
        bank[row.key] = (s, jp.tendencies(models["style"], s))
    rows = []
    for singer, fold, support, targets in kd.partitions(bank):
        if not support or set(support) & set(targets):
            raise ValueError("A reference song is a test target")
        # 'one' uses a whole reference recording, 'short' its first eight
        # written notes. No choice depends on the quality of the response.
        prefs = dict(short=style(support[:1], bank, 8), one=style(support[:1], bank, None),
                     all_support=style(support, bank, None))
        for key in targets:
            s = bank[key][0]
            systems = {k:jp.assess(s, jp.predict(m, s)) for k, m in models.items()}
            for name, amount in prefs.items():
                systems[name] = jp.assess(s, jp.predict(models["style"], s, amount))
            rows.append(dict(singer=singer, fold=fold, key=key, systems=systems))
    if (len(rows) != len(bank) or {r["key"] for r in rows} != bank.keys()
            or len(set(x["singer"] for x in rows)) != 22):
        raise ValueError("Incomplete two-direction evaluation")
    comparisons = {}
    for section in ("all", "inside", "edge"):
        results = []
        for name in ("pooled", "pooled86", "style", "short", "one", "all_support"):
            def metric(r, m):
                return r["systems"][m][section]["mean_abs"]
            for ref in ("baseline", "style", "pooled"):
                if name != ref:
                    results.append(kd.general.compare(rows, metric, name, ref))
        comparisons[section] = results
    totals = {m:jp.aggregate([r["systems"][m] for r in rows]) for m in rows[0]["systems"]}
    proof = {k:sha256(p) for k, p in dict(training=a.frozen/"validation.json", study=Path(__file__),
             held=a.held/"index.json", general=Path(kd.general.__file__), split=Path(kd.__file__)).items()}
    return dict(credit=kd.kd.CREDIT, proof=proof, paired_by_singer=comparisons,
                by_song=totals, cases=rows, seconds=time.perf_counter()-tic)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    jp.common(p)
    p.add_argument("--held", type=Path, required=True)
    args = p.parse_args()
    if (not args.frozen or args.out.exists() or args.out.suffix.lower() != ".json" or any(
            args.out.resolve().is_relative_to(x.resolve()) for x in (args.nit, args.data, args.pjs, args.held))):
        p.error("Use a frozen model and a new report outside the sources")
    output = evaluate(args)
    with args.out.open("x", encoding="utf8") as dest:
        json.dump(output, dest, ensure_ascii=False, allow_nan=False, indent=2)
    print(output["seconds"])
