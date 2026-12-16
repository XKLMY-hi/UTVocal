"""Freeze a 48 kHz score synthesizer and withhold actual Japanese CV recordings.

Reference selection never sees query features. Cross register, same register,
and pitch edits against an unchanged nominal score are separate conditions.
No synthesis uses a query WAV, its fundamental or its phoneme clock.
"""

import argparse
from collections import defaultdict
from copy import copy
import json
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import bank_transfer as bt, parallel_wave as wave
from utvocal import analysis_v2 as ac, code_texture, performance as perf
from utvocal import score_commands, vowel_profile as vp
from utvocal.dsp import HOP
from utvocal.joint import profile, render, recenter
from utvocal.joint.tract import DB, VOWELS
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.score import Note, Score
from utvocal.timbre import centered


ROLES = {name:kana for group in bt.GROUPS.values() for name, kana in group.items() if name != "V"}
ORDINARY = ("_B3", "_D#4", "_G4", "_B4")
SYSTEMS = ("warp", "aux", "mean75")
SHIFTS = (-1200, 0, 1200)


def collect(tyc, cv):
    design = json.loads(bt.PROFILE.read_text(encoding="utf8"))["layers_midi"]
    result = {}
    for panel in bt.GROUPS:
        rows = list(bt.layers(tyc, "- ", design, panel))+list(bt.layers(cv, "", {"":65}, panel))
        for row in rows:
            item = result.setdefault(row.key, bt.Layer(row.key, row.midi, row.references, {}, []))
            if (item.midi != row.midi or [x.source for x in item.references] != [x.source for x in row.references]
                    or row.targets.keys() & item.targets.keys()):
                raise ValueError("CV panels disagree")
            item.targets.update(row.targets)
            item.inventory.extend(x for x in row.inventory if panel == "ksnm" or x["role"] != "V")
    seen = set()
    for layer in result.values():
        if (tuple(r.vowel for r in layer.references) != tuple(VOWELS)
                or set(layer.targets) != {(k, v) for k in ROLES for v in VOWELS}
                or not all(layer.targets.values())):
            raise ValueError("Missing real vowel in the fixed panel")
        for r in (*layer.references, *layer.targets.values()):
            if r.source in seen:
                raise ValueError("Reference, layer or query overlap")
            seen.add(r.source)
    if len(seen) != 540 or sum(x.midi == 67 for x in result.values()) != 3:
        raise ValueError("Expected nine complete layers and three at G4")
    return result


def request(midi, vowel):
    notes = tuple(Note(kana[VOWELS.index(vowel)], midi, 9600+28800*i, 28800+28800*i)
                  for i, kana in enumerate(ROLES.values()))
    return Score(notes, notes[-1].end+9600)


def window(score):
    start = np.array([n.start for n in score.notes])
    if np.any(start % HOP) or score.samples % HOP:
        raise ValueError("Use a whole-frame test clock")
    selected = start[:, None]//HOP+bt.METER["start"]+np.arange(bt.METER["frames"])
    ctx = wave.context(selected, score.samples//HOP)
    if not np.array_equal(ctx[:, wave.MARGIN:2*wave.MARGIN], selected) or not (np.diff(ctx) == 1).all():
        raise ValueError("Truncated vowel evaluation window")
    return ctx


def response(codec, prediction, ctx, texture, upper):
    y = perf.synthesize(codec, prediction, kind=texture, upper=upper)
    if prediction.plan.lead or len(y) != prediction.plan.samples:
        raise ValueError("Expected complete isolated syllables without pre-roll")
    # Generate the full waveform once. Cropping only reduces analysis cost.
    audio = y.reshape(-1, HOP)[ctx].reshape(len(ctx), -1)
    return wave.analyze(audio, prediction.plan.pitch[ctx])


def classify(x, active, known):
    if not active:
        return -1
    d = np.abs(x-np.stack(known)).mean(-1)
    return int(d.argmin()) if np.isfinite(d).all() and (d == d.min()).sum() == 1 else -1


def judge(output, layer, styles, vowel):
    shape, active, hit, octave = output
    rows = []
    for i, role in enumerate(ROLES):
        known = [centered(layer.targets[role, v].envelope) for v in VOWELS]
        pick = classify(shape[i], active[i], known)
        truth = VOWELS.index(vowel)
        row = dict(active=bool(active[i]), prediction=VOWELS[pick] if pick >= 0 else "_",
                   vowel=pick == truth, db=float(abs(shape[i]-known[truth]).mean()*DB))
        if layer.key in styles:
            candidates = [centered(x.targets[role, vowel].envelope) for x in styles.values()]
            row["style"] = classify(shape[i], active[i], candidates) == list(styles).index(layer.key)
        if hit is not None:
            row.update(hits=round(float(hit[i])*8), octaves=round(float(octave[i])*8))
        rows.append(row)
    return rows


def controls(prediction, ctx):
    z = prediction.controls[ctx[:, wave.MARGIN:2*wave.MARGIN]]
    ok = ((z[..., ac.LEVEL].mean(-1) >= np.log(bt.METER["level"])/5)
          & (z[..., ac.STRENGTH].mean(-1) >= bt.METER["strength"]))
    return centered(z[..., ac.ENV].mean(1)), ok, None, None


def prepare(voice, old, layer, hidden):
    refs = [r for r in layer.references if r.vowel != hidden]
    if len(refs) != 5-int(hidden is not None) or any(r.vowel == hidden for r in refs):
        raise ValueError("Invalid masking")
    bank = profile.Profile.fit(voice.prior.projection.field, voice.proof["field"], refs)
    if hidden is not None and bank.coverage[VOWELS.index(hidden)]:
        raise ValueError("Hidden reference entered calibration")
    return bank.bank(voice), vp.Profile.fit(old, refs, method="warp")


def variants(voice, old, pair, score, state, base):
    bank, warp = pair
    variant = copy(voice)
    variant.bank = bank
    for method in SYSTEMS:
        if method == "warp":
            p = warp.apply(old, base)
        else:
            variant.anchor = "none" if method == "aux" else method
            p = variant.prepare(score, state)
        if not np.array_equal(p.plan.pitch, base.plan.pitch) or p.plan.lead:
            raise ValueError("Treatments used different pitch or time")
        yield method, p


def edit(p, shift):
    x = p.with_pitch(p.plan.pitch+shift)
    if not np.array_equal(np.delete(x.controls, ac.PITCH, 1), np.delete(p.controls, ac.PITCH, 1)):
        raise ValueError("A manual F0 edit changed another control")
    return x


def report(rows):
    out = dict(n=len(rows), db=float(np.mean([r["db"] for r in rows])))
    for key in ("vowel", "active", "style", "hits", "octaves"):
        values = [int(r[key]) for r in rows if key in r]
        if values:
            out[key] = sum(values)
            if key == "style":
                out["eligible"] = len(values)
    return out


def summarize(records):
    sets = defaultdict(list)
    for r in records:
        sets["all"].append(r)
        sets["vowel/"+r["vowel"]].append(r)
        sets["layer/"+r["layer"]].append(r)
        sets["ordinary" if r["layer"] in ORDINARY else "CV" if r["layer"] == "CV" else "style"].append(r)
    return {k:{arm:report([r["scores"][arm] for r in group]) for arm in group[0]["scores"]}
            for k, group in sets.items()}


def study(a):
    t0 = time.perf_counter()
    voice = render.Engine(a.joint_model, a.field, a.timing, a.tuner, device=a.device)
    old = perf.PairedVoice(a.frame, a.temporal, a.timing, a.tuner, a.device)
    codec = V2Codec(a.checkpoint, a.device)
    texture = code_texture.load(codec, a.texture, a.code_model)
    upper = code_texture.Upper.load(codec, a.upper_model) if a.upper_model else None
    groups = collect(a.tyc, a.cv)
    styles = {k:x for k, x in groups.items() if x.midi == 67}
    prepared = {(k, hidden):prepare(voice, old, x, hidden) for k, x in groups.items()
                for hidden in (*VOWELS, None)}
    print("ready", len(prepared), "local calibrations", round(time.perf_counter()-t0, 1), flush=True)
    matched, cross, dispersion, paired = [], [], [], []
    for layer in groups.values():
        for vowel in VOWELS:
            score = request(layer.midi, vowel)
            ctx = window(score)
            state = voice.preview(score)
            base = score_commands.with_settings(old, score, state)
            # Base score, fixed pitch, independently measured CV targets.
            rows = [dict(layer=layer.key, role=k, vowel=vowel, scores={}) for k in ROLES]
            alt = []
            across = defaultdict(list)
            for origin in ORDINARY if layer.key in ORDINARY else [layer.key]:
                options = [dict(layer=layer.key, source=origin, role=k, vowel=vowel, scores={}) for k in ROLES]
                same = layer.key == origin

                def score_output(arm, output):
                    for r, value in zip(rows if same else options, judge(output, layer, styles, vowel), strict=True):
                        r["scores"][arm] = value

                def evaluate(tag, p):
                    frames = controls(p, ctx)
                    score_output(tag+"/controls", frames)
                    across[tag+"/controls"].append(frames[0])
                    for shift in SHIFTS if same else (0,):
                        obs = response(codec, edit(p, shift), ctx, texture, upper)
                        score_output(tag+"/"+str(shift), obs)
                        if shift == 0:
                            across[tag+"/wave"].append(obs[0])
                        if same and (layer.key, shift) in (("_B3", 1200), ("_B4", -1200)):
                            target = groups["_B4" if shift > 0 else "_B3"]
                            if origin == target.key or target.midi*100 != layer.midi*100+shift:
                                raise ValueError("Invalid octave pair")
                            for role, z in zip(ROLES, judge(obs, target, styles, vowel), strict=True):
                                paired.append(dict(arm=tag, source=origin, target=target.key,
                                                   vowel=vowel, role=role, score=z))

                for hidden, count in ((vowel, 4), (None, 5)):
                    for method, prediction in variants(voice, old, prepared[origin, hidden], score, state, base):
                        evaluate(method+str(count), prediction)
                if not same:
                    alt.extend(options)
            if layer.key in ORDINARY:
                if any(len(s) != 4 for s in across.values()):
                    raise ValueError("Incomplete source panel")
                dispersion.append(dict(layer=layer.key, vowel=vowel, std_db={
                    k:float(np.std(s, axis=0).mean()*DB) for k, s in across.items()}))
            # The no-profile control is independent of origin and withheld vowel.
            raw = voice.prepare(score, state)
            for label, value in (("controls", controls(raw, ctx)), *((str(shift),
                    response(codec, edit(raw, shift), ctx, texture, upper)) for shift in SHIFTS)):
                for r, z in zip(rows, judge(value, layer, styles, vowel), strict=True):
                    r["scores"]["generic/"+label] = z
            matched.extend(rows)
            cross.extend(alt)
            print(layer.key, vowel, len(matched), len(cross), round(time.perf_counter()-t0, 1), flush=True)
    if len(matched) != 495 or len(cross) != 660 or len(paired) != 660:
        raise ValueError("Incomplete panel")
    src = dict(script=sha256(Path(__file__)), helpers={m.__name__:sha256(Path(m.__file__)) for m in
               (bt, wave, profile, render, recenter, perf, vp, ac, code_texture, score_commands)},
               models={k:sha256(x) for k, x in vars(a).items() if isinstance(x, Path) and x.is_file()},
               texture=a.texture, device=a.device, torch=str(torch.__version__), numpy=np.__version__,
               inventory={k:z.inventory for k, z in groups.items()})
    return dict(proof=src, matched=summarize(matched), cross=summarize(cross),
                source_std={k:float(np.mean([r["std_db"][k] for r in dispersion])) for k in dispersion[0]["std_db"]},
                records=matched, alternate=cross, paired_octave=paired, dispersion=dispersion,
                seconds=time.perf_counter()-t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("tyc", "cv", "joint-model", "field", "timing", "tuner", "frame", "temporal", "checkpoint", "out"):
        ap.add_argument("--"+name, type=Path, required=True)
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    score_commands.add_texture(ap)
    args = ap.parse_args()
    if (args.out.exists() or args.out.suffix.lower() != ".json"
            or any(args.out.resolve().is_relative_to(p.resolve()) for p in (args.tyc, args.cv))):
        ap.error("Specify a new report outside both banks")
    torch.set_num_threads(1)
    result = study(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2, ensure_ascii=False)
    print("done in", result["seconds"])
