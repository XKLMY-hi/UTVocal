"""ENUNU Kodoku 20220807-2. Local noncommercial evaluation only.

Verify every notated phone against the author's recorded clock, without
stretching either timeline to fit the other. No audio, lyrics or private
features from this study belong in model training or redistribution.
"""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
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
import torch

from experiments import prepare_pitch as pitch
from utvocal import analysis_v2 as ac, japanese, periodicity, resampling, score
from utvocal.dsp import HOP, SR
from utvocal.pretrain import corpus, features
from utvocal.provenance import sha256


FORMAT = "utvocal.evaluation.kodoku.v1"
SHA = "520d6ade3b0d11b3852e9a4d5a4ff1548c937febc6fd626d14d5d14a59a33832"
RELEASE = "enunu_kodoku_database_20220807-2"
CREDIT = dict(title="ENUNU蠱毒企画 歌唱データベース", version="20220807-2",
              source="https://github.com/oatsu-gh/enunu_kodoku_singing/releases/tag/20220807-2",
              terms="https://github.com/oatsu-gh/enunu_kodoku_singing#規約--license",
              usage="Only for local noncommercial evaluation. No redistribution or commercial use.")
MODIFIERS = {"・":"GlottalStop", "’":"Edge"}
NUCLEI = frozenset("aiueoN")


@dataclass(frozen=True)
class Event:
    start: int
    end: int
    midi: int
    sequence: tuple[str, ...]
    # Absolute recorded times, never supplied to the predictors.
    bounds: tuple[tuple[int, int], ...]

    @property
    def onset(self):
        return self.bounds[0][0]

    @property
    def nucleus(self):
        return next(((symbol, a, b) for symbol, (a, b) in zip(self.sequence, self.bounds, strict=True)
                     if symbol in NUCLEI), None)


@dataclass(frozen=True)
class Song:
    key: str
    source: str
    score_samples: int
    events: tuple[Event, ...]
    frames: np.ndarray
    f0: np.ndarray

    @property
    def singer(self):
        return self.key.split("__")[0]

    @property
    def melody(self):
        return self.key.split("__")[1]


def expand(lyric):
    """Release-specific notation. Do not silently map these globally for arbitrary banks."""
    result = []
    if lyric[:1] in MODIFIERS:
        result.append(MODIFIERS[lyric[0]])
        lyric = lyric[1:]
    closure = lyric.endswith("っ")
    text = lyric.removesuffix("っ")
    if text:
        cv = {"うぉ":("w", "o"), "を":("", "o"), "ヴぁ":("v", "a")}.get(text, japanese.phones(text))
        if cv is None:
            raise ValueError(f"Unknown UST syllable {text!r}")
        result.extend(p for p in cv if p)
    if closure:
        result.append("cl")
    if not result or not text and not closure:
        raise ValueError("Empty syllable")
    return tuple(result)


def pair(s, text):
    prev = 0
    stream = []
    total = 0
    for line in text.splitlines():
        a, b, symbol = line.split()
        a, b = (round(int(t)*SR/10_000_000) for t in (a, b))
        # Two initial pause labels begin 0.532 and 0.8 ms after the
        # waveform origin. Preserve that unlabelled prefix exactly.
        prefix = not total and symbol == "pau" and 0 <= a < SR//1000
        if (a != prev and not prefix) or b <= a:
            raise ValueError("Non-contiguous or empty measured label")
        if symbol != "pau":
            stream.append((symbol.lower() if symbol in ("I", "U") else symbol, a, b))
        prev = b
        total += 1
    pos, events = 0, []
    for note in s.notes:
        phones = expand(note.lyric)
        block = stream[pos:pos+len(phones)]
        if tuple(row[0] for row in block) != phones:
            raise ValueError("Different notated and recorded phone sequences")
        bounds = tuple((a, b) for _, a, b in block)
        events.append(Event(note.start, note.end, note.midi, phones, bounds))
        pos += len(block)
    if not events or pos != len(stream):
        raise ValueError("Unexpected labels or missing score")
    return tuple(events), dict(labels=total, nonrest=len(stream), label_end=prev,
                               last_sound=events[-1].bounds[-1][1])


def source_files(db):
    expected = {}
    for k in db.namelist():
        path = Path(k)
        if path.suffix not in (".wav", ".lab", ".ust"):
            continue
        name = path.stem
        identity = name.split("__")
        if (not re.fullmatch("[a-zA-Z0-9_]+", name) or len(identity) != 2 or not all(identity)
                or k != f"{RELEASE}/{identity[0]}/{name}{path.suffix}"
                or path.suffix in expected.setdefault(name, {})):
            raise ValueError("Invalid song inventory")
        expected[name][path.suffix] = k
    count = Counter(name.split("__")[0] for name in expected)
    if (Counter(count.values()) != Counter({5:21, 4:1}) or
            any(set(row) != {".wav", ".lab", ".ust"} for row in expected.values())):
        raise ValueError("Expected precisely 109 complete performances from 22 singers")
    return expected


def stamp():
    return {mod.__name__:sha256(Path(mod.__file__)) for mod in
            (pitch, ac, periodicity, score, japanese, resampling, corpus)}


def process(data):
    key, ust, lab, raw = data
    s = score.parse_ust(ust.decode("cp932").splitlines(), max_seconds=180)
    events, labels = pair(s, lab.decode("utf-8-sig"))
    with sf.SoundFile(io.BytesIO(raw)) as f:
        if (f.samplerate, f.channels, f.subtype) != (44100, 1, "PCM_16"):
            raise ValueError("Unexpected sample format")
        signal = f.read(dtype="float32")
    x, gain = corpus.convert(signal, 44100)
    frames = ac.analyze(x, version=ac.REFINED)
    f0 = pitch.meters(x)
    grid = np.asarray([(n.start, n.end, n.midi) for n in events])
    present = pitch.coverage(grid, f0)
    row = dict(score_samples=s.samples, samples=len(x), native=len(signal), gain=gain, score=score.score_key(s),
               source=hashlib.sha256(raw).hexdigest(), pcm=hashlib.sha256(signal.tobytes()).hexdigest(),
               ust=hashlib.sha256(ust).hexdigest(), lab=hashlib.sha256(lab).hexdigest(),
               notes=len(events), coverage=present, **labels)
    return key, events, row, frames, f0


def build(path, out, workers=1):
    if out.exists() or sha256(path) != SHA:
        raise ValueError("Use a new evaluation folder and the unmodified 20220807-2 archive")
    rows = {}
    with zipfile.ZipFile(path) as db:
        entries = source_files(db)
        out.mkdir(parents=True)
        inputs = ((key, *(db.read(entries[key][ext]) for ext in (".ust", ".lab", ".wav"))) for key in sorted(entries))
        for key, events, row, frames, f0 in features.ordered_map(process, inputs, workers):
            file = out/(key+".npz")
            with file.open("xb") as stream:
                np.savez(stream, frames=frames, f0=f0, labels=json.dumps([asdict(r) for r in events]))
            rows[key] = dict(sha256=sha256(file), **row)
            print(len(rows), key, row["notes"], round(row["coverage"]["median_bias"], 1), flush=True)
    if len({r["pcm"] for r in rows.values()}) != len(rows):
        raise ValueError("Duplicate recordings require review")
    result = dict(format=FORMAT, credit=CREDIT, archive=SHA, script=sha256(Path(__file__)),
                  inputs=stamp(), analysis=ac.REFINED, rows=rows)
    with (out/"index.json").open("x", encoding="utf8") as stream:
        json.dump(result, stream, allow_nan=False, indent=2, ensure_ascii=False)
    return result


def read(path):
    info = json.loads((path/"index.json").read_text(encoding="utf8"))
    rows = info["rows"]
    if (info["format"] != FORMAT or info["credit"] != CREDIT or info["archive"] != SHA
            or info["script"] != sha256(Path(__file__)) or info["inputs"] != stamp()
            or len(rows) != 109 or len({r["pcm"] for r in rows.values()}) != len(rows)
            or Counter(Counter(k.split("__")[0] for k in rows).values()) != Counter({5:21, 4:1})):
        raise ValueError("Inconsistent or stale evaluation data")
    for key, row in sorted(rows.items()):
        file = path/(key+".npz")
        if not re.fullmatch("[a-zA-Z0-9_]+", key) or not file.resolve().is_relative_to(path.resolve()):
            raise ValueError("Invalid evaluation path")
        if sha256(file) != row["sha256"]:
            raise ValueError("Changed acoustic targets")
        with np.load(file, allow_pickle=False) as data:
            events = tuple(Event(r["start"], r["end"], r["midi"], tuple(r["sequence"]),
                                 tuple(tuple(b) for b in r["bounds"])) for r in json.loads(str(data["labels"])))
            x, f0 = data["frames"], data["f0"]
        if (len(events) != row["notes"] or x.shape != (row["samples"]//HOP, ac.CHANNELS)
                or not np.isfinite(x).all() or np.isinf(f0).any()
                or f0.shape != (1+(row["samples"]-pitch.WINDOW)//pitch.STEP, 2)):
            raise ValueError("Changed evaluation geometry")
        yield Song(key, row["source"], row["score_samples"], events, x, f0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    a = p.parse_args()
    torch.set_num_threads(1)
    result = build(a.archive, a.out, a.workers)
    print(len(result["rows"]), "performances", sum(r["notes"] for r in result["rows"].values()), "notes")
