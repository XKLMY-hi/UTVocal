"""Compare two frozen codecs on exact same UTAU units. No training or wave export."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.numeric_audit import PROFILE, REST, descriptor, observe
from experiments.vowel_probe import CONTEXTS, HOLDOUT, templates
from utvocal.dsp import SR
from utvocal.inference import LocalCodec, load_audio
from utvocal.phrase import PhraseRenderer
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.score import Note, Score
from utvocal.voicebank import resolve_entry


LAST = {"V": CONTEXTS["V"], "g": "がぎぐげご", "z": "ざじずぜぞ",
        "b": "ばびぶべぼ", "p": "ぱぴぷぺぽ"}
GROUPS = dict(ksnm=CONTEXTS, thr=HOLDOUT, gzbp=LAST)
SHIFTS = (-1200, 0, 1200)


def inventory(bank, report, layers, selected):
    # File-disjoint queries across panels. The same 40 independent references
    # are deliberately reused in every panel. No wave features for unused panels.
    seen = {}
    rows = []
    for panel, contexts in GROUPS.items():
        for suffix, midi in layers.items():
            for ctx, units in contexts.items():
                if ctx == "V" and panel != "ksnm":
                    continue
                for label, syllable in enumerate(units):
                    alias = f"- {syllable}{suffix}"
                    row = resolve_entry(report, alias)
                    h = sha256(bank/row["wav"])
                    origin = "template" if ctx == "V" else panel
                    if seen.setdefault(h, origin) != origin:
                        raise ValueError(f"Query file shared across panels: {alias}")
                    if ctx != "V" and panel != selected:
                        continue
                    rows.append(dict(layer=suffix, midi=midi, ctx=ctx, label=label, alias=alias,
                                     sha256=h, start=row["start_sample"], stop=row["end_sample"],
                                     pre=round(row["preutterance_ms"]*SR/1000)))
    return rows


def results(reference, queries):
    output = templates(dict(queries, V=reference))
    return {c:[dict(pred=y, hit=y == i, margin_db=margin, own_db=distance)
               for i, (y, margin, distance) in enumerate(zip(vals["pred"], vals["margin"], vals["own"]))]
            for c, vals in output.items()}


def summarize(rows):
    records = {}
    for key in rows[0]["prediction"]:
        values = [row["prediction"][key] for row in rows]
        hits = np.array([r["hit"] for r in values])
        summary = dict(correct=int(hits.sum()), count=len(hits),
                       margin_db=float(np.median([r["margin_db"] for r in values])),
                       own_db=float(np.median([r["own_db"] for r in values])))
        if key.startswith("v2/"):
            before = np.array([row["prediction"][key.replace("v2/", "v1/")]["hit"] for row in rows])
            summary.update(fixed=int((hits & ~before).sum()), lost=int((before & ~hits).sum()))
        records[key] = summary
    pitch = {}
    for key in rows[0]["pitch"]:
        values = [row["pitch"][key] for row in rows]
        totals = {field:sum(v[field] for v in values)
                  for field in ("frames", "detected", "within_50", "octave_errors")}
        pitch[key] = dict(**totals, macro=float(np.mean([v["within_50"]/v["frames"] for v in values])))
    return dict(retrieval=records, pitch=pitch)


def evaluate(renderers, rows):
    outputs = []
    for suffix in dict.fromkeys(row["layer"] for row in rows):
        vectors = defaultdict(lambda:defaultdict(list))
        local = []
        for source in (r for r in rows if r["layer"] == suffix):
            ctx = source["ctx"]
            bank = renderers["v2"].bank
            entry = resolve_entry(renderers["v2"].report, source["alias"])
            raw = load_audio(bank/entry["wav"], start=source["start"], stop=source["stop"])
            pre, midi = source["pre"], source["midi"]
            count = len(raw)-pre
            vectors["raw"][ctx].append(descriptor(raw[pre:]))
            note = Note("?"+source["alias"], midi, REST+pre, REST+pre+count)
            score = Score((note,), note.end+REST)
            pitch = {}
            for kind, renderer in renderers.items():
                phrase = renderer.prepare(score, flat=True)
                if phrase.lead or phrase.units[0].start != REST or phrase.units[0].entry != entry:
                    raise ValueError("Different source or timeline")
                for shift in SHIFTS:
                    stats, y = observe(renderer, phrase, count, midi, shift)
                    key = f"{kind}/{shift}"
                    pitch[key] = stats
                    vectors[key][ctx].append(descriptor(y))
            if ctx != "V":
                local.append(dict(**source, pitch=pitch, prediction={}))
        tables = {"raw":results(vectors["raw"]["V"], vectors["raw"])}
        for key, groups in vectors.items():
            if key == "raw":
                continue
            tables[key+"/own"] = results(groups["V"], groups)
            tables[key+"/raw"] = results(vectors["raw"]["V"], groups)
        for row in local:
            row["prediction"] = {k:table[row["ctx"]][row["label"]] for k,table in tables.items()}
        outputs.extend(local)
        for renderer in renderers.values():
            renderer.sources.clear()
        print(suffix, len(outputs), "queries", flush=True)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--panel", choices=tuple(GROUPS), required=True)
    parser.add_argument("--bank", type=Path, default=Path("data/tyc"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--base", type=Path, default=Path("outputs/foundation/light/checkpoint.pt"))
    parser.add_argument("--head", type=Path, default=Path("outputs/harmonics/v1/paired/head.pt"))
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.bank.resolve()):
        parser.error("Use a new report outside the bank")
    profile = json.loads(PROFILE.read_text(encoding="utf8"))
    if (sha256(args.base), sha256(args.head)) != (profile["base_sha256"], profile["head_sha256"]):
        parser.error("Frozen V1 weights changed")
    torch.set_num_threads(3)
    codec = V2Codec(args.checkpoint, args.device)
    first = LocalCodec(args.base, args.device, pitch_head=args.head)
    renders = {k:PhraseRenderer(args.bank, c) for k,c in [("v1", first), ("v2", codec)]}
    items = inventory(args.bank, renders["v2"].report, profile["layers_midi"], args.panel)
    scored = evaluate(renders, items)
    combined = summarize(scored)
    info = dict(panel=args.panel, v2=codec.checkpoint, step=codec.step, v1=profile,
                device=args.device, torch=str(torch.__version__), numpy=np.__version__,
                templates=[r for r in items if r["ctx"]=="V"], summary=combined, cases=scored)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(info, stream, ensure_ascii=False, indent=2, allow_nan=False)
    for k, row in combined["retrieval"].items():
        print(k, row["correct"], "/", row["count"], row.get("fixed"), row.get("lost"))
