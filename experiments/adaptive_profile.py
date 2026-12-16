"""Select the sparse calibration family strictly inside each support set.

Recheck the two prior studies and measure transfer to a separate singer using
a crossed source-note and target-note panel. All outputs are scalar diagnostics.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import acoustic_diagnostics as diag, jsut_pairs as js, lem_probe as lem
from experiments import parallel_identity as pairs, parallel_wave as wave
from experiments.compare_vowels_v2 import PROFILE
from utvocal import analysis_v2 as ac, bank_timbre as bt, performance as perf, resampling, score
from utvocal import singer_prior as sp, vowel_profile as vp, voicebank
from utvocal.japanese import KANA
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.timbre import centered


DB = 100./np.log(10.)
METHODS = ("warp", "scalar")
WINDOW = np.arange(64, 80)
CONTEXT = wave.context(WINDOW[None], 160)


def calibrate(voice, prior, refs):
    refs = tuple(refs)
    proto = np.stack([vp.prototype(voice, r.midi, r.vowel) for r in refs])
    chosen, errors = vp.choose_method(refs, proto, prior)
    models = {m:vp.Profile.from_pairs(voice.models, refs, proto, method=m, prior=prior if m == "scalar" else None)
              for m in METHODS}
    return models, dict(choice=chosen, mae_db={m:float(np.mean(x)) for m, x in errors.items()})


def bank_audit(a, voice, prior):
    # No CV queries are opened. If the selector picks the same profile
    # for every available set, the previous transfer results apply verbatim.
    records = []
    for root, layers in ((a.tyc, json.loads(PROFILE.read_text(encoding="utf8"))["layers_midi"]), (a.cv, [""])):
        report = voicebank.scan(root)
        for layer in layers:
            available, _ = bt.collect(root, report, suffix=layer)
            if len(available) != 5:
                raise ValueError("Incomplete bank panel")
            for hidden in (*lem.VOWELS, None):
                refs = [r for r in available if r.vowel != hidden]
                _, record = calibrate(voice, prior, refs)
                records.append(dict(layer=layer or "CV", hidden=hidden, **record))
    return dict(choices=Counter(r["choice"] for r in records), records=records)


def jsut_audit(a, voice, prior):
    base = list(js.read(a.data, a.scores, "train"))
    support = [g for x, y, _ in base for g in pairs.paired(x, y)]
    trial = pairs.sample_support(support, 16)
    banks, counts = {}, {}
    for count in (4, 5):
        name = f"adaptive{count}"
        presets, selected = [], []
        for group in trial:
            measured = [calibrate(voice, prior, [g.sources[i] for g in group[:count]]) for i in (0, 1)]
            presets.append([models[d["choice"]] for models, d in measured])
            selected.append([d for _, d in measured])
        banks[name] = presets
        counts[name] = dict(choices=selected, n_warp=[sum(g[i]["choice"] == "warp" for g in selected)
                                                     for i in (0, 1)])
    gallery = diag.Gallery([y for _, y, _ in base])
    scores = {}
    for part in ("valid", "test"):
        records = {x.key:pairs.evaluate(voice, banks, gallery, x, y) for x, y, _ in js.read(a.data, a.scores, part)}
        scores[part] = pairs.macro(records)
    return dict(selections=counts, summary=scores, credit=js.CREDIT, panel=sha256(a.data/"index.json"))


def extract(waves):
    references, truth, positions = {}, {}, {}
    sources = set()
    for (part, style, v, note), samples in sorted(waves.items()):
        label = lem.VOWELS[v]
        key = style, note, label
        digest = hashlib.sha256(samples.tobytes()).hexdigest()
        if digest in sources:
            raise ValueError("Reference/query windows overlap")
        sources.add(digest)
        if part == "query":
            # Target is the center 80 ms of all six labeled syllables.
            rows = [ac.analyze(x, version=ac.REFINED)[16:32, ac.ENV].mean(0) for x in samples]
            truth[key] = centered(np.mean(rows, axis=0))
        elif part == "ref":
            for i, x in enumerate(samples):
                measured = bt.measure(x, 0, label, digest)
                if measured is not None:
                    references[key] = measured
                    positions[key] = i
                    break
        else:
            raise ValueError("Unknown role")
    return references, truth, positions


def probe(voice, label, midi):
    s = score.Score((score.Note(KANA[label], midi, 9600, 28800),), 38400)
    p = voice.prepare(s)
    if p.plan.lead or len(p.plan.pitch) != 160 or not p.plan.on[WINDOW].all() or p.plan.consonant[WINDOW].any():
        raise ValueError("Invalid isolated vowel plan")
    return p.with_pitch(np.full_like(p.plan.pitch, (midi-69)*100.))


def measure(codec, prediction):
    shape = centered(prediction.controls[WINDOW, ac.ENV].mean(0))
    active = prediction.controls[WINDOW, ac.STRENGTH].mean() >= .5
    data = dict(frames=(shape, bool(active), None))
    if codec is not None:
        rendered, on, hit, octave = wave.remeasure(codec, prediction, CONTEXT)
        data["wave"] = (rendered[0], bool(on[0]), (round(8*float(hit[0])), round(8*float(octave[0]))))
    return data


def nearest(x, known, target, active):
    d = [float(np.mean(np.abs(x-y))) for y in known]
    return bool(active and d.count(min(d)) == 1 and d.index(min(d)) == target)


def assess(r, truth, style, note, label):
    output = {}
    for kind, (x, active, pitch) in r.items():
        vowels = [truth[style, note, v] for v in lem.VOWELS]
        styles = [truth[s, note, label] for s in range(3)]
        values = dict(mae_db=float(abs(x-truth[style, note, label]).mean()*DB), active=active,
                      vowel=nearest(x, vowels, lem.VOWELS.index(label), active),
                      style=nearest(x, styles, style, active))
        if pitch:
            values.update(pitch_hits=pitch[0], octaves=pitch[1])
        output[kind] = values
    return output


def summarize(records):
    parts = defaultdict(list)
    for r in records:
        parts["all"].append(r)
        parts["same" if r["source"] == r["target"] else "different"].append(r)
        if abs(lem.MIDI[r["source"]]-lem.MIDI[r["target"]]) >= 12:
            parts["octave_or_more"].append(r)
        parts["voice"+str(r["style"])].append(r)
    summary = {}
    for label, cases in parts.items():
        metrics = {}
        for arm in cases[0]["systems"]:
            data = {}
            for kind in cases[0]["systems"][arm]:
                rows = [r["systems"][arm][kind] for r in cases]
                data[kind] = dict(mae_db=float(np.mean([r["mae_db"] for r in rows])),
                                  **{k:sum(r[k] for r in rows) for k in rows[0] if k != "mae_db"})
            metrics[arm] = data
        summary[label] = dict(n=len(cases), systems=metrics)
    return summary


def lem_audit(a, voice, prior):
    waves = lem.inputs(a.lem, all_refs=True, resampler=resampling.VERSION)
    refs, truth, positions = extract(waves)
    if len(truth) != 105:
        raise ValueError("Expected 105 query recordings")
    print("stable references", len(refs), "of 105, first usable clip", Counter(positions.values()), flush=True)
    codec = V2Codec(a.checkpoint, a.device) if a.checkpoint else None
    plans = {(i, v):probe(voice, v, note) for i, note in enumerate(lem.MIDI) for v in lem.VOWELS}
    bare = {key:measure(codec, p) for key, p in plans.items()}
    records, selection, shapes = [], [], defaultdict(list)
    for style in range(3):
        for src in range(len(lem.NOTES)):
            if any((style, src, v) not in refs for v in lem.VOWELS):
                continue
            bank = {}
            for hidden in (*lem.VOWELS, None):
                chosen = [refs[style, src, v] for v in lem.VOWELS if v != hidden]
                models, diagnostic = calibrate(voice, prior, chosen)
                bank[hidden] = (models, diagnostic["choice"])
                selection.append(dict(style=style, source=src, hidden=hidden, **diagnostic))
            for (target, vowel), p in plans.items():
                results = {"bare":bare[target, vowel]}
                for count, hidden in ((4, vowel), (5, None)):
                    models, method = bank[hidden]
                    for k, profile in models.items():
                        if hidden in dict(profile.sources) or len(profile.sources) != count:
                            raise ValueError("A withheld vowel was seen by the model")
                        results[k+str(count)] = measure(codec, profile.apply(voice, p))
                    results[f"adaptive{count}"] = results[method+str(count)]
                comparisons = {}
                for arm, result in results.items():
                    comparisons[arm] = assess(result, truth, style, target, vowel)
                    for kind, (x, _, _) in result.items():
                        shapes[arm, kind, style, target, vowel].append(x)
                records.append(dict(source=src, style=style, vowel=vowel, target=target, systems=comparisons))
            print(lem.COLORS[style], lem.NOTES[src], len(records), flush=True)
    if not records:
        raise ValueError("No complete support groups")
    variation = defaultdict(list)
    for (arm, kind, style, target, vowel), xs in shapes.items():
        if len(xs) > 1:
            variation[kind+"_"+arm].append(float(np.std(xs, axis=0, dtype=float).mean()*DB))
    return dict(credit="wik_wav LEM singing corpus, original CC BY 4.0 Japanese training rows",
                revision=lem.REV, source=lem.SHA, accepted=len(refs), first_clip=Counter(positions.values()),
                methods=selection, records=records, summary=summarize(records),
                variation={k:float(np.mean(v)) for k, v in variation.items()},
                codec=codec.checkpoint if codec else None, device=a.device)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("frame", "temporal", "timing", "tuner", "singer-prior", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    for name in ("tyc", "cv", "data", "scores", "lem", "checkpoint"):
        p.add_argument("--"+name, type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    if (args.out.exists() or args.out.suffix.lower() != ".json"
            or not (args.tyc or args.data or args.lem) or bool(args.tyc) != bool(args.cv)
            or bool(args.data) != bool(args.scores) or (args.checkpoint and not args.lem)
            or any(path and args.out.resolve().is_relative_to(path.resolve())
                   for path in (args.data, args.scores, args.tyc, args.cv, args.lem and args.lem.parent))):
        p.error("Provide an independent JSON report and at least one complete panel")
    torch.set_num_threads(1)
    v = perf.PairedVoice(args.frame, args.temporal, args.timing, args.tuner)
    basis = sp.SingerPrior.load(args.singer_prior)[0]
    report = dict(script=sha256(Path(__file__)), code={m.__name__:sha256(Path(m.__file__)) for m in
                  (pairs, wave, lem, js, vp, bt, perf)}, models=v.models, prior=sha256(args.singer_prior),
                  timing=sha256(args.timing), tuner=sha256(args.tuner))
    if args.tyc:
        report["banks"] = bank_audit(args, v, basis)
    if args.data:
        report["songs"] = jsut_audit(args, v, basis)
    if args.lem:
        report["lem"] = lem_audit(args, v, basis)
    content = json.dumps(report, indent=2, allow_nan=False)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf8") as f:
        f.write(content)
