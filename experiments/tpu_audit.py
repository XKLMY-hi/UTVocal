"""Japanese spoken vowels. Research-only aggregate audit, no audio or profile export."""

import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import sys
from xml.etree import ElementTree
from zipfile import ZipFile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf

from experiments import voice_qualities as vq
from utvocal.provenance import sha256


CREDIT = dict(authors="Parham Mokhtari and Daisuke Morikawa",
              citation="Introducing a Japanese multi-talker database of laryngeal voice qualities, "
                       "Proceedings of the Spring Meeting of the Acoustical Society of Japan, "
                       "Paper 2-3Q-10, pp. 1165-1166 (2022)",
              url="https://isd.pu-toyama.ac.jp/~parham/sp_TPUVQ_v1.html",
              terms="Research only. Do not redistribute any part of the database.",
              changes="Paired Japanese vowel statistics after resampling and energy centering")
HASH = "19f6ddeb69bcf4bb12260e671f939ebb77d0c15ee1df639f276385de258a2cc0"
QUALITIES = ("ModalV", "Whisper", "WhisperyV", "Falsetto", "Creak", "CreakyV", "BreathyV", "TenseV", "HarshV")
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
VOWELS = "aiueo"
LABEL = "〇"


def labels(archive):
    """Read only the nine published rating grids in the hash-pinned source.

    A strict comparison keeps only the exact circle mark. No inferred meaning
    is attached to abbreviations, partial labels or editor comments.
    """
    result = {}
    with ZipFile(io.BytesIO(archive.read("TPUVQ_v1/VQ_IntendedVsProduced.xlsx"))) as book:
        names = [e.attrib["name"] for e in ElementTree.fromstring(
            book.read("xl/workbook.xml")).iter(NS+"sheet")]
        if tuple(names) != QUALITIES:
            raise ValueError("Wrong annotation workbook")
        strings = ["".join(t.text or "" for t in item.iter(NS+"t")) for item in
                   ElementTree.fromstring(book.read("xl/sharedStrings.xml"))]
        for i, mode in enumerate(names, 1):
            root = ElementTree.fromstring(book.read(f"xl/worksheets/sheet{i}.xml"))
            cells = {cell.attrib["r"]:strings[int(cell.findtext(NS+"v"))]
                     for cell in root.iter(NS+"c") if cell.attrib.get("t") == "s"}
            if cells["B3"] != "soft" or cells["P3"] != "loud":
                raise ValueError("Incorrect level labels")
            for columns, level in (("CDEFG", "_soft"), ("JKLMN", ""), ("QRSTU", "_loud")):
                if "".join(cells[c+"4"] for c in columns) != VOWELS:
                    raise ValueError("Unknown vowel order")
                for row in range(5, 21):
                    name = cells["A"+str(row)]
                    for c, v in zip(columns, VOWELS, strict=True):
                        result[mode, name, v, level] = cells.get(c+str(row)) == LABEL
    if len(result) != 2160:
        raise ValueError("Unexpected annotation coverage")
    return result


def catalogue(archive):
    index = {f"TPUVQ_v1/{m}/{s}/{v}{vol}.wav":(m, s, v, vol, marked)
             for (m, s, v, vol), marked in labels(archive).items()}
    if sum(f.filename in index for f in archive.infolist()) != len(index):
        raise ValueError("Missing or repeated source files")
    return index


def recordings(archive):
    index = catalogue(archive)
    for entry in archive.infolist():
        if entry.filename not in index:
            continue
        audio, rate = sf.read(io.BytesIO(archive.read(entry)), dtype="float32")
        if rate != 44100:
            raise ValueError("Expected a 44.1 kHz Japanese recording")
        yield index[entry.filename], vq.excerpt(audio, rate)


def panel(rows, base="ModalV", *, strict=True):
    if base not in rows:
        raise ValueError("Missing comparison condition")
    result = {}
    for condition, observations in rows.items():
        comparisons = []
        for key, (label, new) in observations.items():
            clean, old = rows[base][key]
            if not strict or (label and clean):
                comparisons.append((key[0], old, new))
        if not comparisons:
            raise ValueError("Empty comparison")
        result[condition] = dict(recordings=vq.summary(q[2] for q in comparisons),
                                 differences=vq.contrast(comparisons))
    return result


def pressure_proxy(rows, condition, direction):
    """Fixed 5 dB H1-H2 intervention on pitch-matched pairs. No fitting."""
    selected = []
    for key, (other_ok, b) in rows[condition].items():
        ok, a = rows["ModalV"][key]
        if (ok and other_ok and a.pitch is not None and b.pitch is not None
                and abs(a.pitch-b.pitch) <= 50.):
            selected.append((key[0], b.values["h1h2_db"]-a.values["h1h2_db"]))
    if not selected:
        return dict(n=0)
    speakers = sorted(set(s for s, _ in selected))
    delta = np.array([v for _, v in selected])
    def error(y):
        return np.array([np.mean([abs(v-y) for s, v in selected if s == person]) for person in speakers])
    return dict(n=len(selected), performers=len(speakers), measured_median=float(np.median(delta)),
                zero_mae=float(error(0.).mean()), fixed_mae=float(error(direction).mean()),
                fixed_db=direction, better=int((error(direction) < error(0.)).sum()))


def run(archive_path):
    if sha256(archive_path) != HASH:
        raise ValueError("Expected the original TPUVQ_v1.zip")
    data = defaultdict(dict)
    with ZipFile(archive_path) as archive:
        for i, ((mode, name, vowel, volume, label), x) in enumerate(recordings(archive), 1):
            data[mode][name, vowel, volume] = (label, vq.analyze(x))
            if i % 240 == 0:
                print(i, "vowel recordings", flush=True)
    if set(data) != set(QUALITIES) or any(len(rows) != 240 for rows in data.values()):
        raise ValueError("Incomplete spoken vowel audit")
    effects = {m:pressure_proxy(data, m, db)
               for m, db in (("TenseV", -5.), ("BreathyV", 5.), ("Falsetto", 5.))}
    return dict(credit=CREDIT, archive=HASH, script=sha256(Path(__file__)), feature=sha256(Path(vq.__file__)),
                prompted=panel(data, strict=False), marked=panel(data), proxy=effects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix.lower() != ".json":
        parser.error("Specify a fresh JSON result")
    report = run(args.archive)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as dest:
        json.dump(report, dest, ensure_ascii=False, allow_nan=False, indent=2)
    print(report["proxy"])
