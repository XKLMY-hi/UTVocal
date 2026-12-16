"""Measure score-only CV transfer when the requested vowel is present or entirely hidden.

No waveform, query features or bank-specific parameters are exported. A "hit"
is nearest-neighbor agreement with a particular independent recording, not a
subjective identity or phoneme recognition judgment.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.check_acoustic import measure_pitch
from experiments.compare_vowels_v2 import GROUPS, PROFILE
from utvocal import analysis_v2 as ac, bank_timbre as bt, performance as perf, vowel_profile as vp
from utvocal.dsp import HOP
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.score import Note, Score
from utvocal.timbre import centered
from utvocal.voicebank import resolve_entry, scan
from utvocal.vowel_prior import VOWELS


DB = 100/np.log(10)
ARMS = ("population", "additive4", "warp4", "additive5", "warp5")
WITH_PRIOR = ARMS+("scalar4", "scalar5")
METER = {"start":24, "frames":16, "level":.008, "strength":.5}
SHIFTS = (-1200, 0, 1200)


@dataclass
class Layer:
    key: str
    midi: int
    references: tuple
    targets: dict
    inventory: list


def layers(bank, prefix, design, panel):
    report = scan(bank)
    # Same five references across panels. Check all recordings for overlap,
    # without extracting any acoustic data from the unrequested panels.
    hashes = {}
    files = {}
    for key, units in GROUPS.items():
        for suffix in design:
            for role, kana in units.items():
                if role == "V" and key != "ksnm":
                    continue
                for v, char in zip(VOWELS, kana, strict=True):
                    alias = prefix+char+suffix
                    entry = resolve_entry(report, alias)
                    path = (bank/entry["wav"]).resolve()
                    if not path.is_relative_to(bank.resolve()):
                        raise ValueError("Invalid bank path")
                    origin = "support" if role == "V" else key
                    digest = sha256(path)
                    if hashes.setdefault(digest, origin) != origin:
                        raise ValueError(f"Shared waveform across support or panels: {alias}")
                    files[suffix, role, v] = (entry, digest)
    for suffix, midi in design.items():
        refs, skipped = bt.collect(bank, report, suffix=suffix)
        if skipped or len(refs) != 5:
            raise ValueError(f"Expected all five isolated references in {suffix!r}, got {skipped}")
        inventory = []
        targets = {}
        for role in GROUPS[panel]:
            for i, v in enumerate(VOWELS):
                entry, digest = files[suffix, role, v]
                if role == "V":
                    record = refs[i]
                else:
                    record = bt.read_entry(bank, entry, v)
                    targets[role, v] = record
                if record and record.source != digest:
                    raise ValueError("Unexpected recording associated with an alias")
                inventory.append(dict(role=role, vowel=v, sha256=digest,
                                      start=record.start if record else None,
                                      midi=record.midi if record else None))
        if len(set(r["sha256"] for r in inventory)) != len(inventory):
            raise ValueError("A waveform serves more than one role in this layer")
        yield Layer(suffix or "CV", midi, refs, targets, inventory)


def profiles(voice, layer, singer_prior=None):
    """The withheld row is removed before fitting, including base prototypes."""
    refs = layer.references
    base = [vp.prototype(voice, r.midi, r.vowel) for r in refs]
    bank = {}
    methods = ("additive", "warp", "scalar") if singer_prior else ("additive", "warp")
    for method in methods:
        for hidden in [*VOWELS, None]:
            selected = [i for i, v in enumerate(VOWELS) if v != hidden]
            subset = [refs[i] for i in selected]
            prior = np.stack([base[i] for i in selected])
            extra = singer_prior if method == "scalar" else None
            bank[method, hidden] = vp.Profile.from_pairs(voice.models, subset, prior, method=method, prior=extra)
    return bank


def prediction(voice, midi, panel, v):
    labels = [kana[VOWELS.index(v)] for role, kana in GROUPS[panel].items() if role != "V"]
    notes = tuple(Note(x, midi, 9600+28800*i, 28800+28800*i) for i, x in enumerate(labels))
    score = Score(notes, notes[-1].end+9600)
    p = voice.prepare(score)
    if p.plan.lead:
        raise ValueError("Unexpected pre-roll for isolated probes")
    return p, [q.start for q in notes]


def observe(p, starts, pitch=None):
    rows = []
    for start in starts:
        i = start//HOP+METER["start"]
        z = p[i:i+METER["frames"]]
        if len(z) != METER["frames"]:
            raise ValueError("Incomplete evaluation window")
        strength, level = z[:, ac.STRENGTH].mean(), z[:, ac.LEVEL].mean()
        valid = bool(strength >= METER["strength"] and level >= np.log(METER["level"])/5)
        row = dict(shape=centered(z[:, ac.ENV].mean(0)), valid=valid)
        if pitch is not None:
            hz, times, err = pitch
            within = (times >= i*HOP) & (times < (i+METER["frames"])*HOP)
            if int(within.sum()) != 8:
                raise ValueError("Wrong number of time-domain F0 observations")
            row["pitch"] = dict(frames=8, within_50=int((err[within] <= 50).sum()),
                                missed=int((~np.isfinite(hz[within])).sum()),
                                octave=int((abs(err[within]-1200) <= 50).sum()))
        rows.append(row)
    return rows


def conditions(voice, p, bank, v):
    yield "population", p
    for method in dict.fromkeys(name for name, _ in bank):
        for hidden, n in [(v, 4), (None, 5)]:
            src = bank[method, hidden]
            if len(src.sources) != n or hidden in {k for k, _ in src.sources}:
                raise ValueError("Incorrectly masked reference")
            yield method+str(n), src.apply(voice, p)


def nearest(x, candidates, position):
    if not x["valid"] or any(r is None for r in candidates):
        return False
    distance = abs(x["shape"][None]-centered(np.stack([r.envelope for r in candidates]))).mean(1)
    return bool(np.sum(distance == distance.min()) == 1 and distance.argmin() == position)


def judge(x, layer, role, vowel, styles):
    query = layer.targets[role, vowel]
    result = dict(valid=x["valid"], match=None, error_db=None, style=None,
                  pitch=x.get("pitch"), iso=nearest(x, layer.references, VOWELS.index(vowel)))
    group = [layer.targets[role, j] for j in VOWELS]
    if query:
        result["error_db"] = float(abs(x["shape"]-centered(query.envelope)).mean()*DB)
    if all(group):
        result["match"] = nearest(x, group, VOWELS.index(vowel))
    if layer.key in styles:
        other = [k.targets[role, vowel] for k in styles.values()]
        if all(other):
            result["style"] = nearest(x, other, list(styles).index(layer.key))
    return result


def summarize(rows):
    if not rows:
        raise ValueError("No queries")
    result = dict(total=len(rows), valid=sum(x["valid"] for x in rows))
    for k in ("match", "style", "iso"):
        scores = [r[k] for r in rows if r[k] is not None]
        result[k] = dict(correct=sum(scores), eligible=len(scores))
    err = [x["error_db"] for x in rows if x["error_db"] is not None]
    result.update(errors=len(err), mae_db=float(np.mean(err)) if err else None)
    if rows[0]["pitch"] is not None:
        result["pitch"] = {k:sum(x["pitch"][k] for x in rows) for k in rows[0]["pitch"]}
    return result


def experiment(args):
    from utvocal.singer_prior import SingerPrior
    prior = SingerPrior.load(args.singer_prior)[0] if args.singer_prior else None
    arms = WITH_PRIOR if prior else ARMS
    voice = perf.PairedVoice(args.frame, args.temporal, args.timing, args.tuner, args.device)
    codec = V2Codec(args.checkpoint, args.device) if args.render else None
    design = json.loads(PROFILE.read_text(encoding="utf8"))["layers_midi"]
    panel = args.panel
    groups = list(layers(args.tyc, "- ", design, panel))
    if args.cv:
        groups.extend(layers(args.cv, "", {"":65}, panel))
    styles = {r.key:r for r in groups if r.midi == 67}
    if len(styles) != 3:
        raise ValueError("Expected three independent same-note styles")
    bank = {s.key:profiles(voice, s, prior) for s in groups}
    contexts = [s for s in GROUPS[panel] if s != "V"]
    rows, across = [], []
    for layer in groups:
        for v in VOWELS:
            p, starts = prediction(voice, layer.midi, panel, v)
            cases = {}
            for arm, q in conditions(voice, p, bank[layer.key], v):
                cases[arm] = observe(q.controls, starts)
                if arm not in args.render:
                    continue
                for shift in args.shifts:
                    edited = q.with_pitch(q.plan.pitch+shift)
                    if not np.array_equal(q.controls[:, :ac.PITCH], edited.controls[:, :ac.PITCH]):
                        raise ValueError("A pitch edit changed an acoustic channel")
                    y = perf.synthesize(codec, edited, kind=args.texture)
                    signal = ac.analyze(y, version=ac.REFINED)
                    pitch = measure_pitch(y, edited.plan)
                    cases[f"{arm}/{shift}"] = observe(signal, starts, pitch)
            for i, role in enumerate(contexts):
                scores = {k:judge(x[i], layer, role, v, styles) for k, x in cases.items()}
                rows.append(dict(layer=layer.key, vowel=v, role=role, scores=scores))
            if layer.key.startswith("_"):
                # Fix target score and vary only the isolated source layer.
                varied = {k:[] for k in arms}
                for origin in groups:
                    if origin.key.startswith("_"):
                        for name, alt in conditions(voice, p, bank[origin.key], v):
                            measured = observe(alt.controls, starts)
                            varied[name].append(np.stack([row["shape"] for row in measured]))
                if any(len(x) != 4 for x in varied.values()):
                    raise ValueError("Expected four ordinary pitch layers")
                across.append({k:float(np.std(s, axis=0).mean()*DB) for k, s in varied.items()})
        print("finished", layer.key, "records", len(rows), flush=True)
    sets = dict(all=rows, normal=[r for r in rows if r["layer"].startswith("_")],
                style=[r for r in rows if not r["layer"].startswith("_") and r["layer"] != "CV"])
    if args.cv:
        sets["CV"] = [r for r in rows if r["layer"] == "CV"]
    summary = {name:{k:summarize([r["scores"][k] for r in subset]) for k in rows[0]["scores"]}
               for name, subset in sets.items()}
    return dict(panel=panel, models=voice.models, checkpoint=codec.checkpoint if codec else None,
                texture=args.texture, meter=METER, device=args.device, threads=torch.get_num_threads(),
                torch=str(torch.__version__), numpy=np.__version__,
                code={m.__name__:sha256(Path(m.__file__)) for m in (bt, perf, vp, ac)},
                script=sha256(Path(__file__)), inventory={s.key:s.inventory for s in groups},
                singer_prior=sha256(args.singer_prior) if args.singer_prior else None,
                summary=summary, source_std_db={k:float(np.mean([r[k] for r in across])) for k in arms},
                records=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("tyc", "frame", "temporal", "timing", "tuner", "out"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--panel", choices=tuple(GROUPS), default="ksnm")
    parser.add_argument("--cv", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--render", choices=WITH_PRIOR, nargs="+", default=[])
    parser.add_argument("--singer-prior", type=Path)
    parser.add_argument("--shifts", type=int, choices=SHIFTS, nargs="+", default=[0])
    parser.add_argument("--texture", choices=("zero", "noise"), default="noise")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    a = parser.parse_args()
    if (a.threads < 1 or a.out.exists() or a.out.suffix.lower() != ".json"
            or (not a.singer_prior and set(a.render)-set(ARMS))
            or any(src and a.out.resolve().is_relative_to(src.resolve()) for src in (a.tyc, a.cv))
            or any(len(set(x)) != len(x) for x in (a.render, a.shifts)) or (a.render and not a.checkpoint)):
        parser.error("Use a new report outside both banks and a checkpoint for distinct waveform conditions")
    torch.set_num_threads(a.threads)
    result = experiment(a)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    for name, s in result["summary"]["all"].items():
        print(name, round(s["mae_db"], 3), s["match"], s["style"], s.get("pitch"))
