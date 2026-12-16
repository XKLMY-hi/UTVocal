"""Pin and pair EMVD vowel recordings, with performer-disjoint partitions."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf

from experiments.voice_qualities import CLIP, excerpt
from utvocal.dsp import SR
from utvocal.provenance import sha256


CREDIT = dict(title="Extreme Metal Vocals Dataset (EMVD)", version="1.1",
              authors="Modan Tailleur, Julien Pinquier, Laurent Millot, Corsin Vogel, Mathieu Lagrange, "
                      "Axel Marmoret and Bastien Pasdeloup",
              url="https://zenodo.org/records/17813678", doi="10.5281/zenodo.17813678",
              paper="https://doi.org/10.1109/CBMI62980.2024.10859205",
              license="CC BY 4.0", license_url="https://creativecommons.org/licenses/by/4.0/",
              changes="Paired sustained vowels, selected 320 ms, mono, resampled to 48 kHz, peak 0.5")
METADATA = "4c48e3472bb99a8ca5ccb39599286312bd936864ccca786f0f67aaec0a194dfc"
ARCHIVE = "5ea5bf220219c807203fe1c6309b24b5e06ec5f69b617e8df0606f10b0c1ecdf"
MODES = ("ClearVoice", "DeathGrowl")
FORMAT = "utvocal.extreme_pair.v1"
SIZES = {"train":72, "valid":18, "test":24}


def partition(singer):
    if not 1 <= singer <= 27:
        raise ValueError("Unknown performer")
    return ("test", "valid", "train", "train", "train")[singer % 5]


def choose(rows):
    """Enumerate one recording per condition. Exclude every unsuitable grade."""
    found = defaultdict(dict)
    for row in rows:
        if (row["name"] not in MODES or row["type"] != "Technique" or row["authors_rank"] not in ("1", "2")
                or row["range"] not in ("Low", "Mid") or row["vowel"] not in ("a", "i", "u")):
            continue
        singer = int(row["singer_id"])
        key = singer, row["range"], row["vowel"]
        name = row["file_name"]
        if not name.startswith("Singer"+str(singer)+"_") or not name.endswith(".wav"):
            raise ValueError("Invalid EMVD filename")
        item = -int(row["authors_rank"]), name
        mode = row["name"]
        found[key][mode] = min(item, found[key].get(mode, item))
    return [(k, tuple(records[m][1] for m in MODES)) for k, records in sorted(found.items())
            if all(m in records for m in MODES)]


def pairs(root):
    table = root/"metadata_files.csv"
    if sha256(table) != METADATA:
        raise ValueError("Use the original EMVD 1.1 metadata")
    with table.open(encoding="utf8", newline="") as f:
        selected = choose(csv.DictReader(f))
    splits = Counter(partition(k[0]) for k, _ in selected)
    if splits != SIZES or len({file for _, pair in selected for file in pair}) != 2*len(selected):
        raise ValueError("Wrong paired vowel inventory")
    return selected


def audio(archive, selected):
    """Read only regular files in the approved list. Never extract paths from TAR."""
    required = {name for _, recordings in selected for name in recordings}
    signals = {}
    hashes = {}
    rates = Counter()
    if sha256(archive) != ARCHIVE:
        raise ValueError("Use the original EMVD 1.1 archive")
    with tarfile.open(archive, mode="r|xz", bufsize=2**20) as bundle:
        for entry in bundle:
            name = PurePosixPath(entry.name).name
            if name not in required:
                continue
            if not entry.isfile() or not 0 < entry.size < 16*1024**2 or name in signals:
                raise ValueError("Unexpected member type, size or repetition")
            with bundle.extractfile(entry) as f:
                raw = f.read()
            wave, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
            rates[rate] += 1
            x = wave.mean(axis=1)
            hashes[name] = hashlib.sha256(x.astype("<f4", copy=False).tobytes()).hexdigest()
            signals[name] = excerpt(x, rate)
            if len(signals) % 50 == 0:
                print(len(signals), "of", len(required), flush=True)
    if set(signals) != required or len(set(hashes.values())) != len(signals):
        raise ValueError("Missing or duplicate member PCM")
    return signals, hashes, rates


def prepare(root, dest):
    selected = pairs(root)
    waves, hashes, rates = audio(root/"audio.tar.xz", selected)
    dest.mkdir(parents=True)
    print("rates", dict(rates))
    for split, size in SIZES.items():
        records = [dict(singer=k[0], register=k[1], vowel=k[2], pcm=[hashes[n] for n in names],
                        files=list(names)) for k, names in selected if partition(k[0]) == split]
        array = np.stack([np.stack([waves[n] for n in row["files"]]) for row in records])
        assert array.shape == (size, 2, CLIP)
        path = dest/(split+".npy")
        with path.open("xb") as stream:
            np.save(stream, array, allow_pickle=False)
        meta = dict(format=FORMAT, partition=split, credit=CREDIT, metadata=METADATA, archive=ARCHIVE,
                    version=sha256(Path(__file__)), source_rates=dict(rates),
                    signals=sha256(path), rate=SR, records=records)
        with path.with_suffix(".json").open("x", encoding="utf8") as stream:
            json.dump(meta, stream, ensure_ascii=False, indent=2, allow_nan=False)
        print(split, size, len({r["singer"] for r in records}), meta["signals"])


def load(dest, split):
    if split not in SIZES:
        raise ValueError("Unknown EMVD split")
    path = dest/(split+".npy")
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
    if (meta["format"] != FORMAT or meta["partition"] != split or meta["credit"] != CREDIT
            or meta["signals"] != sha256(path) or meta["metadata"] != METADATA or meta["archive"] != ARCHIVE
            or meta["rate"] != SR or meta["version"] != sha256(Path(__file__))):
        raise ValueError("Invalid pair manifest")
    data = np.load(path, allow_pickle=False)
    keys = [(r["singer"], r["register"], r["vowel"]) for r in meta["records"]]
    if (data.shape != (SIZES[split], 2, CLIP) or data.dtype != np.float32 or not np.isfinite(data).all()
            or len(set(keys)) != len(keys) or len(keys) != len(data)
            or any(partition(s) != split or r not in ("Mid", "Low") or v not in ("a", "i", "u")
                   for s, r, v in keys)):
        raise ValueError("Invalid paired waveforms or split")
    return keys, data, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.data.resolve()):
        parser.error("Select a new directory outside the original sources")
    prepare(args.data, args.out)
    for key in SIZES:
        load(args.out, key)
