"""Withhold whole WAVs and test missing Japanese CVs, including designed non-voice materials.

Metrics only. The synthetic material bank is written to a private temporary
directory. Real banks remain read-only and are never used for training.
"""

import argparse
from collections import defaultdict
from copy import copy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import numpy as np
from scipy import signal
import soundfile as sf
import torch

from experiments.compare_vowels_v2 import PROFILE
from utvocal import completion as cv, phrase, resampling, score
from utvocal.dsp import SR
from utvocal.inference import load_audio
from utvocal.japanese import KANA
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.voicebank import resolve_entry


VOWELS = "aiueo"
TEXTURES = ("plate", "hiss", "rattle")
MS = SR//1000
FREQUENCIES = ((740, 1360, 2710), (300, 2300, 3500), (350, 1160, 2450),
               (480, 1840, 2950), (530, 900, 2480))
SYSTEMS = ("onset", "nucleus", "inferred", "complete")


def resonator(x, freq, quality):
    b, a = signal.iirpeak(freq, quality, fs=SR)
    y = signal.lfilter(b, a, x)
    return y/max(1.e-8, np.std(y))


def fixture(texture, row, vowel, take):
    """Independent noise, strikes, modal decays and coarticulation per token."""
    i, j, k = TEXTURES.index(texture), " kmn".index(row or " "), VOWELS.index(vowel)
    rng = np.random.default_rng([9047, take, i, j, k])
    lead = int((70 if j else 35)+rng.integers(-5, 6))
    t = np.arange(460*MS)/SR-lead*.001
    noise = rng.standard_normal(len(t))
    # Different materials use the same five authored resonance patterns.
    if texture == "plate":
        carrier = sum(resonator(noise, f, 45) for f in (294, 571, 1047, 1679, 2707, 6270))/3+noise*.6
        signature = sum(resonator(noise, f, 100) for f in (3821, 6100, 9905))*.22
    elif texture == "hiss":
        carrier = noise
        signature = np.diff(noise, prepend=0)*.8
    else:
        strikes = rng.random(len(t)) < .002
        envelope = signal.lfilter([1.], [1., -.994], strikes.astype(float))
        carrier = noise*(envelope+.05)
        signature = (resonator(carrier, 4520, 16)+resonator(carrier, 7330, 20))*.55
    body = sum(resonator(carrier, f*rng.uniform(.98, 1.02), 9)/(h+1)**.4
               for h, f in enumerate(FREQUENCIES[k]))+signature
    start = rng.uniform(-.009, .004)
    body *= np.clip((t-start)/.016, 0., 1.)*np.exp(-.9*np.maximum(t, 0))
    if j:
        if j == 1:
            attack = (noise+signature)*np.exp(-abs(t+.029)/.004)*4
        elif j == 2:
            attack = resonator(noise, 430, 6)*1.3
        else:
            attack = resonator(noise, 4100, 3)*1.2
        attack *= np.clip((t+.057)/.009, 0., 1.)*np.clip((.012-t)/.017, 0., 1.)
        body += attack
    return (.085*body*np.clip((t[-1]-t)/.025, 0., 1.)).clip(-.97, .97).astype(np.float32), lead


def make_bank(root, texture, take):
    root.mkdir()
    oto = []
    for initial in ("", "k", "m", "n"):
        for v in VOWELS:
            x, pre = fixture(texture, initial, v, take)
            name = initial+v
            sf.write(root/(name+".wav"), x, SR, subtype="FLOAT")
            oto.append(f"{name}.wav={KANA[name]},0,{pre+40},0,{pre},5")
    (root/"oto.ini").write_text("\n".join(oto), encoding="utf8")


def descriptor(x, anchor):
    """Three 20 ms tiles of attack and four tiles in the body, fixed to oto."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all() or anchor < 0 or anchor+180*MS > len(x):
        raise ValueError("Invalid window or too little post-anchor audio")
    window = np.hanning(20*MS)
    edges = np.unique(np.rint(np.geomspace(1, 400, 26)).astype(int))
    def describe(segment):
        tiles = segment.reshape(-1, len(window))
        p = abs(np.fft.rfft(tiles*window, axis=1))**2
        bands = np.add.reduceat(p, edges, axis=1)
        peak = max(1e-8, bands.max())
        return 10.*np.log10(np.maximum(1.e-5, bands/peak))
    before = np.pad(x[max(anchor-60*MS, 0):anchor], (max(0, 60*MS-anchor), 0))
    attack = describe(before)
    body = describe(x[anchor+100*MS:anchor+180*MS]).mean(0)
    return attack, body


def classify(query, choices, answer):
    keys = list(choices)
    d = np.array([abs(query-choices[k]).mean() for k in keys])
    ok = np.count_nonzero(d == d.min()) == 1 and keys[d.argmin()] == answer
    return bool(ok), float(d[keys.index(answer)])


def observe(y, anchor, truth, row, vowel, rows, material):
    x, z = descriptor(y, anchor)
    hit, dx = classify(x, {c:truth[c+vowel][0] for c in rows}, row)
    correct, dz = classify(z, {v:truth[row+v][1] for v in VOWELS}, vowel)
    delta = abs(np.diff(y))
    before = max(0, anchor-5*MS-1)
    peak = delta[before:anchor+25*MS].max()
    scores = dict(attack=hit, vowel=correct, both=hit and correct, attack_db=dx, vowel_db=dz,
                  seam_peak=float(peak), peak=float(abs(y).max()))
    if material is not None:
        # A separate, fixed realization is used only for material classification.
        reference = {}
        for kind in TEXTURES:
            other, pre = fixture(kind, row, vowel, 101)
            reference[kind] = descriptor(other, pre*MS)[1]
        scores["texture"], scores["texture_db"] = classify(z, reference, material)
    return scores


def generate(engine, label, midi, *, hidden=None):
    item = score.Note(KANA[label], midi, 0, 400*MS)
    plan = score.Score((item,), item.end)
    if hidden:
        engine = copy(engine)
        engine.files, engine.sources = {}, {}
        engine.report = hidden
    p = engine.prepare(plan, flat=True, complete_cv=bool(hidden))
    y = engine.render(p)
    if hidden:
        if len(engine.files) != 2 or "completion" not in p.units[0].entry:
            raise ValueError("Virtual rendering must use exactly two real sources")
        if engine.codec.mode == "material" and not np.array_equal(y, engine.render(p, p.pitch+1200)):
            raise ValueError("Edited F0 changed the unpitched material")
    return y, p.lead, p.units[0].entry


def panel(engine, *, key, prefix, suffix, midi, rows, texture=None):
    """Narrow the layer to explicitly scored labels. Delete all target aliases before selection."""
    selected, labels, hashes, truth = {}, {}, {}, {}
    for initial in ("", *rows):
        for v in VOWELS:
            name = initial+v
            r = resolve_entry(engine.report, prefix+KANA[name]+suffix)
            selected[name] = r
            labels[r["alias"]] = name
            path = engine.bank/r["wav"]
            digest = sha256(path)
            if digest in hashes.values():
                raise ValueError("Each target and support must have an independent recording")
            hashes[name] = digest
            if initial:
                raw = load_audio(path, start=r["start_sample"], stop=r["end_sample"], resampler=resampling.VERSION)
                truth[name] = descriptor(raw, round(r["preutterance_ms"]*MS))
    mapping = {score.note_name(midi):dict(prefix="", suffix=suffix)}
    engine = copy(engine)
    engine.report = dict(engine.report, prefix_map=mapping, entries=list(selected.values()))
    direct = {name:generate(engine, name, midi)[:2] for name in selected}
    for row in rows:
        for v in VOWELS:
            label = row+v
            visible = [r for name, r in selected.items() if hashes[name] != hashes[label]]
            hidden = dict(engine.report, entries=visible)
            y, lead, unit = generate(engine, label, midi, hidden=hidden)
            a, b = [labels[r["alias"]] for r in unit["completion"]]
            if a == label or b != v or not a.startswith(row):
                raise ValueError("Unexpected donor assignment")
            arms = dict(onset=direct[a], nucleus=direct[b], inferred=(y, lead), complete=direct[label])
            values = {name:observe(*arm, truth, row, v, rows, texture) for name, arm in arms.items()}
            yield dict(layer=key, label=label, attack=a, body=b, systems=values,
                       sources=[hashes[q] for q in (a, b, label)] if texture is None else None)


def summarize(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["layer"]].append(row)
        groups["all"].append(row)
    summary = {}
    for name, rows in groups.items():
        data = {}
        for method in SYSTEMS:
            batch = [row["systems"][method] for row in rows]
            data[method] = {k:(sum(e[k] for e in batch) if isinstance(batch[0][k], bool)
                               else float(np.mean([e[k] for e in batch]))) for k in batch[0]}
            data[method]["peak"] = max(e["peak"] for e in batch)
        summary[name] = dict(n=len(rows), systems=data)
    return summary


def run(args):
    codec = V2Codec(args.checkpoint, args.device, mode="material" if args.panel == "designed" else "auto")
    records = []
    if args.panel == "designed":
        for kind in TEXTURES:
            for take in range(3):
                with TemporaryDirectory() as temp:
                    bank = Path(temp)/"bank"
                    make_bank(bank, kind, take)
                    engine = phrase.PhraseRenderer(bank, codec)
                    records.extend(panel(engine, key=kind, prefix="", suffix="", midi=62, rows="kmn", texture=kind))
            print(kind, len(records), flush=True)
    else:
        mapping = json.loads(PROFILE.read_text(encoding="utf8"))["layers_midi"]
        for bank, layers, prefix in ((args.tyc, mapping, "- "), (args.cv, {"":65}, "")):
            engine = phrase.PhraseRenderer(bank, codec)
            for suffix, midi in layers.items():
                records.extend(panel(engine, key=suffix or "CV", prefix=prefix, suffix=suffix, midi=midi,
                                     rows=args.panel))
                print(suffix or "CV", len(records), flush=True)
    summary = summarize(records)
    print(summary["all"], flush=True)
    return dict(panel=args.panel, device=args.device, decoder=codec.checkpoint, report=sha256(Path(__file__)),
                mode=codec.mode, code={m.__name__:sha256(Path(m.__file__)) for m in (cv, phrase, score)},
                summary=summary, records=records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    for key in ("tyc", "cv"):
        p.add_argument("--"+key, type=Path)
    p.add_argument("--panel", choices=("designed", "kmn", "gbp"), required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower() != ".json"
            or any(x and a.out.resolve().is_relative_to(x.resolve()) for x in (a.tyc, a.cv))
            or (a.panel != "designed" and (a.tyc is None or a.cv is None))):
        p.error("Use a fresh report outside the banks and both bank roots for human panels")
    torch.set_num_threads(1)
    result = run(a)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
