"""Build a source-disjoint PCM store from pinned releases or generated fixtures."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

import numpy as np
import soundfile as sf

from .. import resampling
from ..dsp import HOP, SR
from ..provenance import sha256
from . import nitech
from .materials import FAMILIES, generate


BLOCK = 4 * HOP
FORMAT = "utvocal.corpus.v2"
LUX_INDEX = "9cf89f36330eebaacd007c9113920ee70997e823aef54cf23fc0a0b427616e1e"
VOCALSET_MD5 = "0c09396242f946e7111ad7d8fc649b81"
VOCALSET_SHA = "df3dbe37b3dd840dce4bf7a4d2545d36daf38abc63a368f0e2003764aa7fa124"
# Fingerprint raw file identities and assignments, independent of resampler rounding.
PUBLIC_ROWS = "b95f8242e47cef03ade3aa326bf807f57afe960d0942d69df050a73a8815ef6a"
TEST = frozenset(("female2", "female8", "male3", "male5", "male10"))
VALID = frozenset(("female6", "male6"))
SINGERS = {f"female{i}" for i in range(1, 10)} | {f"male{i}" for i in range(1, 12)}
CREDITS = {
    "vocalset": dict(license="CC-BY-4.0", url="https://zenodo.org/records/1442513",
                     title="VocalSet: A Singing Voice Dataset (VocalSet11.zip)",
                     author="Julia Wilkins, Prem Seetharaman, Alison Wahl, Bryan Pardo"),
    "lux": dict(license="CC-BY-4.0", url="https://huggingface.co/datasets/Lami/Lux-Japanese-Speech-Corpus",
                title="Lux Japanese Speech Corpus (raw ITA)", author="Lami"),
    "generated": dict(license="project", generator="utvocal/pretrain/materials.py"),
    "nitech": nitech.CREDIT,
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_role(family):
    """Identifiers use a fixed list. No implicit 'train' fallback for unknown people."""
    tag, label = family.split("/", 1)
    if tag == "vocalset" and label in SINGERS:
        return "test" if label in TEST else "valid" if label in VALID else "train"
    if tag == "generated" and label in FAMILIES:
        return FAMILIES[label]
    if family in ("lux/lux", nitech.FAMILY):
        return "train"
    raise ValueError(f"Unknown performer or source family: {family}")


def vocal_meta(name):
    folder, singer, task, style, wav = PurePosixPath(name).parts
    if folder != "FULL" or singer not in SINGERS or not wav.endswith(".wav"):
        raise ValueError(f"Unknown VocalSet path {name}")
    expected = singer[0]+re.search(r"\d+", singer)[0]
    identity = wav.split("_", 1)[0]
    if identity != expected:
        return None
    vowel = re.search(r"_([aeiou])\.wav$", wav)
    return dict(id="vocalset/"+name, family="vocalset/"+singer, task=task,
                style="vibrato" if style == "vibrado" else style,
                vowel=vowel[1] if vowel else None, mode="auto")


def recordings(root, releases, exclusions):
    archive = root/"VocalSet11.zip"
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != VOCALSET_MD5:
            raise ValueError("Wrong VocalSet release")
    releases["vocalset"] = sha256(archive)
    with ZipFile(archive) as z:
        if set(z.read("test_singers_technique.txt").decode().split()) != TEST:
            raise ValueError("Unexpected singer split")
        if set(z.read("train_singers_technique.txt").decode().split()) != SINGERS-TEST:
            raise ValueError("Unexpected training pool")
        for name in sorted(z.namelist()):
            if not name.startswith("FULL/") or not name.endswith(".wav"):
                continue
            meta = vocal_meta(name)
            if meta is None:
                exclusions.append(dict(id="vocalset/"+name, reason="unconfirmed_singer_prefix"))
                continue
            yield meta, z.read(name)
    index = root/"lux"/"index.json"
    if sha256(index) != LUX_INDEX:
        raise ValueError("Wrong Lux release")
    releases["lux"] = LUX_INDEX
    for name, record in sorted(json.loads(index.read_text(encoding="utf8"))["files"].items()):
        data = (index.parent/name).read_bytes()
        if digest(data) != record["sha256"]:
            raise ValueError(f"Lux hash mismatch: {name}")
        yield dict(id="lux/"+name, family="lux/lux", task="speech",
                   style=name.split("_")[0].lower(), vowel=None, mode="auto"), data


def convert(signal, rate):
    signal = resampling.to_48k(signal, rate)
    count = (len(signal)//BLOCK)*BLOCK
    signal = signal[:count]
    if not np.isfinite(signal).all():
        raise ValueError("Nonfinite audio")
    if count < SR or np.max(abs(signal)) < 1e-4:
        return None
    peak = float(np.max(abs(signal)))
    gain = min(10., .8/peak)
    return np.ascontiguousarray(signal*gain, dtype="<f4"), gain


def examples(root, releases, exclusions, *, synthetic_only, takes, with_nitech=False):
    if not synthetic_only:
        for meta, raw in recordings(root, releases, exclusions):
            signal, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
            if rate < 40000 or signal.shape[1] not in (1, 2):
                raise ValueError(f"Unsupported recording {meta['id']}: {rate} Hz, {signal.shape[1]} channels")
            meta.update(source_sha256=digest(raw), channels=signal.shape[1])
            yield meta, signal.mean(1), rate
    releases["generated"] = sha256(Path(__file__).with_name("materials.py"))
    for family, split in FAMILIES.items():
        mode = "auto" if family in {"reed", "chip", "tube"} else "material"
        for index in range(takes if split == "train" else max(1, takes//4)):
            x = generate(family, index)
            yield dict(id=f"generated/{family}/{index}", family=f"generated/{family}",
                       source_sha256=digest(x.tobytes()), task="instrument", style=family,
                       vowel=None, channels=1, mode=mode), x, SR
    if with_nitech:
        # Append without moving any validation or test source. Score labels
        # are validated by the reader but never enter the codec objective.
        releases["nitech"] = nitech.SHA
        for stem, h, x, _ in nitech.load(root/nitech.ARCHIVE):
            yield dict(id="nitech/"+stem+".raw", family=nitech.FAMILY, source_sha256=h,
                       task="song", style="sung", vowel=None, channels=1, mode="auto"), x, SR


def validate(manifest, *, full=False):
    if (manifest.get("format") != FORMAT or manifest.get("rate") != SR
            or manifest.get("stride") != BLOCK):
        raise ValueError("Incompatible PCM corpus")
    allowed = {"generated"} if manifest["synthetic_only"] else {"generated","vocalset","lux"}
    if not manifest["synthetic_only"] and "nitech" in manifest["releases"]:
        allowed.add("nitech")
        if manifest["releases"]["nitech"] != nitech.SHA:
            raise ValueError("Unexpected Nitech release")
    if set(manifest["releases"]) != allowed or manifest["credits"] != {k:CREDITS[k] for k in allowed}:
        raise ValueError("Unexpected corpus sources or missing attribution")
    if full and manifest["synthetic_only"]:
        raise ValueError("Official training expects the full corpus")
    if manifest.get("resampler") not in (None, resampling.VERSION):
        raise ValueError("Unknown corpus resampler")
    if "lux" in allowed and manifest["releases"]["lux"] != LUX_INDEX:
        raise ValueError("Lux manifest changed")
    if "vocalset" in allowed and manifest["releases"]["vocalset"] != VOCALSET_SHA:
        raise ValueError("VocalSet manifest changed")
    if manifest["releases"]["generated"] != sha256(Path(__file__).with_name("materials.py")):
        raise ValueError("Different material generator")
    seen = set()
    offset = 0
    groups = set()
    for row in manifest["items"]:
        family = row["family"]
        if row["split"] != source_role(family) or family.split("/")[0] not in allowed:
            raise ValueError("Unexpected source or split")
        groups.add(family)
        if row["mode"] not in ("auto", "material") or row["blocks"] < SR//BLOCK or row["start"] != offset:
            raise ValueError("Invalid or overlapping recording interval")
        for key in ("id", "source_sha256", "pcm_sha256"):
            value = row[key]
            if not value or (key != "id" and not re.fullmatch("[0-9a-f]{64}", value)) or (key, value) in seen:
                raise ValueError(f"Invalid or repeated {key}")
            seen.add((key, value))
        offset += row["blocks"]
    expected = {f"generated/{x}" for x in FAMILIES}
    if not manifest["synthetic_only"]:
        expected |= {f"vocalset/{s}" for s in SINGERS} | {"lux/lux"}
    if "nitech" in allowed:
        expected.add(nitech.FAMILY)
    if groups != expected or manifest["blocks"] != offset:
        raise ValueError("Missing source families or inconsistent corpus length")
    if not manifest["synthetic_only"]:
        columns = ("id", "family", "source_sha256", "split", "mode", "rate", "samples",
                   "channels", "start", "blocks")
        public = [[row[k] for k in columns] for row in manifest["items"]
                  if row["family"].split("/")[0] in ("vocalset","lux")]
        if digest(json.dumps(public, separators=(",", ":")).encode()) != PUBLIC_ROWS:
            raise ValueError("Public source identities, roles or lengths changed")
    if "nitech" in allowed:
        tail = manifest["items"][-len(nitech.KEYS):]
        if any(row["family"] != nitech.FAMILY or row["rate"] != SR or row["channels"] != 1
               or row["mode"] != "auto" or row["blocks"] != row["samples"]//BLOCK for row in tail):
            raise ValueError("Nitech stores the original full-rate songs after the base corpus")
        ids = [[r["id"],r["source_sha256"],r["samples"]] for r in manifest["items"]
               if r["family"] == nitech.FAMILY]
        if digest(json.dumps(ids, separators=(",", ":")).encode()) != nitech.ROWS:
            raise ValueError("Nitech song population or order changed")
    takes = manifest["takes"]
    generated = [(r["id"], r["family"]) for r in manifest["items"] if r["family"].startswith("generated/")]
    expected_generated = [(f"generated/{name}/{index}", f"generated/{name}")
                          for name, split in FAMILIES.items()
                          for index in range(takes if split == "train" else max(1, takes//4))]
    if generated != expected_generated or (full and takes != 64):
        raise ValueError("Unexpected generated training population")


def prepare(root, out, *, synthetic_only=False, takes=64, with_nitech=False):
    if with_nitech and synthetic_only:
        raise ValueError("Synthetic fixtures cannot include recorded material")
    if out.exists() or out.resolve().is_relative_to(root.resolve()) or takes <= 0:
        raise ValueError("Choose a new folder outside the raw data and positive takes")
    out.mkdir(parents=True)
    exclusions, data, releases, seen = [], [], {}, {}
    path = out/"pcm.f32"
    blocks = 0
    with path.open("xb") as stream:
        for meta, audio, rate in examples(root, releases, exclusions, synthetic_only=synthetic_only,
                                          takes=takes, with_nitech=with_nitech):
            split = source_role(meta["family"])
            result = convert(audio, rate)
            if result is None:
                exclusions.append(dict(id=meta["id"], reason="silent_or_short"))
                continue
            pcm, gain = result
            h = digest(pcm.tobytes())
            if h in seen:
                previous = seen[h]
                if split != previous["split"]:
                    raise ValueError(f"Cross-split duplicate {meta['id']} and {previous['id']}")
                exclusions.append(dict(id=meta["id"], reason="duplicate_pcm", other=previous["id"]))
                continue
            row = dict(**meta, split=split, gain=gain, rate=rate, samples=len(audio),
                       rail_fraction=float(np.mean(abs(audio) >= .99996)), pcm_sha256=h,
                       start=blocks, blocks=len(pcm)//BLOCK)
            data.append(row)
            seen[h] = row
            blocks += row["blocks"]
            stream.write(pcm.tobytes())
            if len(data) % 250 == 0:
                print(len(data), "records", round(blocks*BLOCK/SR/3600, 2), "hours", flush=True)
    meta = dict(format=FORMAT, rate=SR, stride=BLOCK, synthetic_only=synthetic_only, takes=takes,
                blocks=blocks, releases=releases, credits={k:CREDITS[k] for k in releases},
                resampler=resampling.VERSION,
                processing="Mono, 48 kHz resample, 20 ms crop, peak gain, split by source before windowing",
                pcm_sha256=sha256(path), exclusions=exclusions, items=data)
    validate(meta)
    with (out/"corpus.json").open("x", encoding="utf8", newline="\n") as stream:
        json.dump(meta, stream, indent=2, allow_nan=False)
    print("Included", len(data), "excluded", Counter(r["reason"] for r in exclusions))
    return meta


def load(folder, *, verify=True, full=False):
    manifest = json.loads((folder/"corpus.json").read_text(encoding="utf8"))
    validate(manifest, full=full)
    path = folder/"pcm.f32"
    if path.stat().st_size != manifest["blocks"]*BLOCK*4:
        raise ValueError("Truncated or extended PCM store")
    if verify and sha256(path) != manifest["pcm_sha256"]:
        raise ValueError("Corrupt PCM store")
    samples = np.memmap(path, mode="r", dtype="<f4", shape=(manifest["blocks"], BLOCK))
    return manifest, samples
