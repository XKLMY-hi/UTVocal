"""Join a second singer to the same written Japanese scores for local research only.

Read only the two pinned JSUT-song archives. The local derived files contain
evaluation targets and must stay out of training, model bundles, and releases.
"""

import argparse
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import zipfile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf

from experiments import performance_data as pd, prepare_pitch as pitch
from utvocal import analysis_v2 as ac
from utvocal.dsp import SR
from utvocal.pretrain import corpus
from utvocal.provenance import sha256


FORMAT = "utvocal.evaluation.jsut_song.v1"
WAVE = "jsut-song_ver1.zip"
LABEL = "jsut-song_label.zip"
SHA = {WAVE:"7724f6c8bcc160395a547a126c77608658fd5be831d99848e18c01642e912e4c",
       LABEL:"52117199cea77064c8b83d032909908641407e2025ae7a1d14cdcc9ddefaa77b"}
CREDIT = dict(title="JSUT-song", author="Shinnosuke Takamichi et al.",
              url="https://sites.google.com/site/shinnosuketakamichi/publication/jsut-song",
              usage="Local noncommercial research evaluation only. No redistribution.")
EXCLUDE = {"022", "025", "045", "048", "050"}


def align(text, phones, samples):
    """Read measured times but take score times only from the matching NIT score."""
    aligned = []
    previous = 0
    for line, p in zip(text.splitlines(), phones, strict=True):
        a, b, label = line.split()
        phone = re.search(r"-([^+]+)\+", label)
        midi = re.search(r"/E:([^\]]+)\]", label)
        begin, end = (round(int(z)*SR/10_000_000) for z in (a, b))
        if (not midi or not phone or phone[1] != p.symbol or begin != previous or end <= begin
                or midi[1] != ("xx" if p.midi is None else str(p.midi))):
            raise ValueError("Phone sequence, MIDI notes, or continuous times do not match")
        aligned.append(replace(p, start=begin, stop=end))
        previous = end
    if not aligned or abs(previous-samples) > SR//200:
        raise ValueError("Labels exceed a 5 ms frame tolerance")
    return tuple(aligned)


def keys():
    return {part:[k for k in ids if k not in EXCLUDE] for part, ids in pd.split().items()}


def prepare(root, scores, out):
    if out.exists() or any(out.resolve().is_relative_to(x.resolve()) for x in (root, scores)):
        raise ValueError("Choose a fresh directory outside the inputs")
    if not all(sha256(root/k) == h for k, h in SHA.items()):
        raise ValueError("Use only the pinned JSUT-song and duration archives")
    songs = {s.key:s for part in pd.split() for s in pd.read(scores, part)}
    expected = set(songs)-EXCLUDE
    out.mkdir(parents=True, exist_ok=False)
    rows = {}
    with zipfile.ZipFile(root/WAVE) as wav, zipfile.ZipFile(root/LABEL) as labels:
        names = {k:f"jsut-song_ver1/child_song/wav/{k}.wav" for k in expected | {"045"}}
        labs = {k:f"todai_child/{k}.lab" for k in expected}
        if (set(names.values()) != {p for p in wav.namelist() if p.endswith(".wav")}
                or set(labs.values()) != {p for p in labels.namelist() if re.fullmatch(r"todai_child/\d+.lab", p)}):
            raise ValueError("Different song inventory")
        for key in sorted(expected):
            raw = wav.read(names[key])
            signal, rate = sf.read(io.BytesIO(raw), dtype="float32")
            base = songs[key]
            if (signal.ndim != 1 or rate != SR or not np.isfinite(signal).all()
                    or abs(len(signal)-base.samples) > SR//200):
                raise ValueError("Different sample format or nonparallel recording")
            text = labels.read(labs[key]).decode("ascii")
            phones = align(text, base.phones, len(signal))
            x, gain = corpus.convert(signal, SR)
            frames = ac.analyze(x, version=ac.REFINED)
            f0 = pitch.meters(signal)
            intervals = np.array([[p.start, p.stop] for p in phones], dtype="<i8")
            file = out/(key+".npz")
            np.savez(file, frames=frames, f0=f0, intervals=intervals)
            rows[key] = dict(samples=len(signal), sha256=sha256(file), source=hashlib.sha256(raw).hexdigest(),
                             gain=float(gain), count=len(phones), score=base.source,
                             coverage=pitch.coverage(pitch.notes(phones), f0))
            print(key, len(phones), rows[key]["coverage"]["agreed"], flush=True)
    result = dict(format=FORMAT, credit=CREDIT, archive=SHA, split=keys(), rows=rows,
                  scores=sha256(scores/"index.json"), analysis=sha256(Path(ac.__file__)),
                  script=sha256(Path(__file__)), pitch=sha256(Path(pitch.__file__)))
    with (out/"index.json").open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    return result


def read(path, scores, part):
    """Map only a requested split. Never pass the derived data to model training."""
    doc = json.loads((path/"index.json").read_text(encoding="utf8"))
    if (doc["format"] != FORMAT or doc["archive"] != SHA or doc["credit"] != CREDIT or doc["split"] != keys()
            or doc["analysis"] != sha256(Path(ac.__file__)) or doc["scores"] != sha256(scores/"index.json")
            or doc["script"] != sha256(Path(__file__)) or doc["pitch"] != sha256(Path(pitch.__file__))
            or sorted(doc["rows"]) != sorted(sum(keys().values(), []))
            or len({v["source"] for v in doc["rows"].values()}) != len(doc["rows"])):
        raise ValueError("JSUT-song measurements, split or scores changed")
    for source in pd.read(scores, part):
        key = source.key
        if key not in keys()[part]:
            continue
        r = doc["rows"][key]
        file = path/(key+".npz")
        if r["score"] != source.source or sha256(file) != r["sha256"]:
            raise ValueError("Stale song measurements")
        with np.load(file, allow_pickle=False) as data:
            phones = tuple(replace(p, start=int(a), stop=int(b)) for p, (a, b) in
                           zip(source.phones, data["intervals"], strict=True))
            song = pd.Song(key, r["samples"], r["source"], phones, data["frames"])
            f0 = data["f0"]
        # In a few songs the label ends between 2.5 and 5 ms after
        # the waveform. Check this tolerance without moving any events.
        if (song.frames.shape != (song.samples//960*4, ac.CHANNELS) or not np.isfinite(song.frames).all()
                or abs(phones[-1].stop-song.samples) > SR//200
                or f0.shape != (1+(song.samples-pitch.WINDOW)//pitch.STEP, 2)
                or np.isinf(f0).any()):
            raise ValueError("Incorrect frame or pitch timeline")
        yield source, song, f0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "scores", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    args = parser.parse_args()
    report = prepare(args.root, args.scores, args.out)
    print({name:len(songs) for name, songs in report["split"].items()})
