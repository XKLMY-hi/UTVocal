"""Infer a missing register from other pitches. No score-time unit retrieval.

Hide *all* vowels at the target pitch before combining reference profiles.
In the sparse condition remove the target vowel from every other layer too.
The matched-register arm is a separate diagnostic, using disjoint recordings.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import adaptive_profile as crossed, bank_transfer, lem_probe as lem
from utvocal import performance as perf, registers, resampling, vowel_profile as vp
from utvocal.japanese import KANA
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.score import Note, Score
from utvocal.timbre import centered


METHODS = ("nearest", "mean", "linear", "smooth")
TYC = {"_B3":59, "_D#4":63, "_G4":67, "_B4":71}


def bank_panel(bank, panels):
    refs, truth, clips = {}, defaultdict(list), set()
    skipped = 0
    for panel in panels:
        for i, layer in enumerate(bank_transfer.layers(bank, "- ", TYC, panel)):
            for r in layer.references:
                if refs.setdefault((0, i, r.vowel), r).source != r.source:
                    raise ValueError("Changed references")
            for (_, v), x in layer.targets.items():
                if x is None:
                    skipped += 1
                    continue
                if x.source in clips:
                    raise ValueError("Repeated query")
                clips.add(x.source)
                truth[0, i, v].append(centered(x.envelope))
    if clips & {r.source for r in refs.values()} or len(truth) != len(TYC)*5:
        raise ValueError("Missing or overlapping CV targets")
    return refs, {k:np.mean(x, axis=0) for k, x in truth.items()}, dict(queries=len(clips), skipped=skipped)


def fit_layers(voice, support):
    """Calibrate before mixing. Each layer is fit independently of all others."""
    out = {}
    for (style, src) in sorted({k[:2] for k in support}):
        known = [support[style, src, v] for v in lem.VOWELS]
        proto = [vp.prototype(voice, r.midi, r.vowel) for r in known]
        for hidden in (*lem.VOWELS, None):
            take = [i for i, r in enumerate(known) if r.vowel != hidden]
            refs = [known[i] for i in take]
            base = np.stack([proto[i] for i in take])
            center = float(np.median([r.midi for r in refs]))
            out[style, src, hidden] = (center, vp.Profile.from_pairs(voice.models, refs, base))
    return out


def split(layers, style, target, hidden, sources):
    if len(set(sources)) != len(sources) or target in sources:
        raise ValueError("A held-out pitch was present or a layer was repeated")
    bank = registers.Registers.ordered(layers[style, j, hidden] for j in sources)
    forbidden = {src for _, src in layers[style, target, None][1].sources}
    for p in bank.profiles:
        if hidden in dict(p.sources) or forbidden.intersection(dict(p.sources).values()):
            raise ValueError("A held-out vowel or recording entered calibration")
    return bank


def audit(voice, codec, refs, truth, notes):
    styles = sorted({k[0] for k in truth})
    if len({r.source for r in refs.values()}) != len(refs) or truth.keys() != refs.keys():
        raise ValueError("Need a full disjoint set of support and query recordings")
    layers = fit_layers(voice, refs)
    records = []
    for style in styles:
        for i, midi in enumerate(notes):
            sources = tuple(j for j in range(len(notes)) if j != i)
            edge = i in (0, len(notes)-1)
            for v in lem.VOWELS:
                pred = crossed.probe(voice, v, midi)
                score = Score((Note(KANA[v], midi, 9600, 28800),), 38400)

                def metric(x):
                    reply = crossed.measure(codec, x)
                    result = {}
                    for kind, (shape, active, f0) in reply.items():
                        vs = [truth[style, i, vowel] for vowel in lem.VOWELS]
                        u = dict(db=float(abs(shape-truth[style, i, v]).mean()*crossed.DB), active=active,
                                 vowel=crossed.nearest(shape, vs, lem.VOWELS.index(v), active))
                        if len(styles) > 1:
                            colors = [truth[s, i, v] for s in styles]
                            u["style"] = crossed.nearest(shape, colors, styles.index(style), active)
                        if f0 is not None:
                            u.update(hits=f0[0], octaves=f0[1])
                        result[kind] = u
                    return result

                arms = dict(bare=metric(pred))
                centers = {}
                for count, hidden in ((4, v), (5, None)):
                    bank = split(layers, style, i, hidden, sources)
                    centers[str(count)] = bank.centers
                    for method in METHODS:
                        x = bank.apply(voice, pred, score, method=method)
                        arms[method+str(count)] = metric(x)
                    # Descriptive comparison only. The target-register
                    # references are never members of the inferred bank.
                    matched = layers[style, i, hidden][1]
                    arms["matched"+str(count)] = metric(matched.apply(voice, pred))
                records.append(dict(style=style, target=midi, edge=edge, vowel=v, centers=centers, systems=arms))
            print(style, midi, len(records), flush=True)
    return dict(records=records, summary=summarize(records))


def summarize(rows):
    grouped = defaultdict(list)
    for item in rows:
        grouped["all"].append(item)
        grouped["edges" if item["edge"] else "inside"].append(item)
        grouped["setting"+str(item["style"])].append(item)
    output = {}
    for name, group in grouped.items():
        systems = {}
        for arm, first in group[0]["systems"].items():
            table = {}
            for kind in first:
                values = [r["systems"][arm][kind] for r in group]
                baseline = [r["systems"]["nearest"+arm[-1]][kind] for r in group] if arm != "bare" else None
                entry = dict(db=float(np.mean([v["db"] for v in values])),
                             **{f:sum(int(v[f]) for v in values) for f in values[0] if f != "db"})
                if baseline:
                    entry["lower_than_nearest"] = sum(v["db"] < b["db"] for v, b in zip(values, baseline))
                    entry["gain"] = sum(v["vowel"] and not b["vowel"] for v, b in zip(values, baseline))
                    entry["loss"] = sum(b["vowel"] and not v["vowel"] for v, b in zip(values, baseline))
                table[kind] = entry
            systems[arm] = table
        output[name] = dict(n=len(group), systems=systems)
    return output


def run(a):
    torch.set_num_threads(1)
    voice = perf.PairedVoice(a.frame, a.temporal, a.timing, a.tuner)
    codec = V2Codec(a.checkpoint, a.device) if a.checkpoint else None
    out = dict(script=sha256(Path(__file__)), models=voice.models, timing=sha256(a.timing), tuner=sha256(a.tuner),
               checkpoint=codec.checkpoint if codec else None, device=a.device, code={mod.__name__:sha256(Path(mod.__file__))
               for mod in (crossed, bank_transfer, lem, registers, perf, vp)})
    if a.lem:
        waves = lem.inputs(a.lem, all_refs=True, resampler=resampling.VERSION)
        refs, truth, offsets = crossed.extract(waves)
        if len(refs) != 105 or len(truth) != 105:
            raise ValueError("Expected seven registers for all three settings and five vowels")
        out["lem"] = dict(credit="wik_wav, LEM CC BY 4.0, natural Japanese training rows",
                          source=lem.SHA, revision=lem.REV, first_clip=Counter(offsets.values()),
                          **audit(voice, codec, refs, truth, lem.MIDI))
    if a.tyc:
        refs, truth, count = bank_panel(a.tyc, ("ksnm", "thr", "gzbp"))
        out["tyc"] = dict(credit="つくよみちゃん UTAU音源（CV.夢前黎）, local evaluation",
                          **count, **audit(voice, codec, refs, truth, tuple(TYC.values())))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("frame", "temporal", "timing", "tuner", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--lem", type=Path)
    p.add_argument("--tyc", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = p.parse_args()
    if (not (a.tyc or a.lem) or a.out.suffix.lower() != ".json" or a.out.exists()
            or any(path and a.out.resolve().is_relative_to(path.resolve()) for path in (a.tyc, a.lem and a.lem.parent))):
        p.error("Use a fresh report outside the input banks and specify a panel")
    data = json.dumps(run(a), allow_nan=False, indent=2)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open("x", encoding="utf8") as handle:
        handle.write(data)
