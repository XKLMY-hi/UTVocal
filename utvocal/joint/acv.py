"""Japanese supplementary singing clips from ACV-001 v1.0, with both source clocks.

Read data through UnRAR stdout only. No archive paths are extracted or executed.
DiffSinger note offsets and split times can carry information about the actual
performance. They are ineligible as independent inputs to a pitch benchmark.
"""
import csv
import hashlib
import io
import json
import os
from pathlib import PurePosixPath
import re
import subprocess

import numpy as np

from ..dsp import SR
from ..pretrain.nitech import note
from ..provenance import sha256
from .recordings import Note, Recording, decode, htk, partition


ARCHIVE = "ACV-001_segmented_ja.rar"
SOURCE = "https://github.com/Archivoice/ACV-001"
URL = SOURCE+"/releases/download/v1.0_segment/"+ARCHIVE
SHA = "e13452d9e4560a4f6ab26fe322b428ab94b2b26258dc2c93926babbdf6262611"
STREAM = "a739c4e3aa4ebb8c1c8347110dbebd660db3d9ae1546157a406b5d4d238a3b23"
CREDIT = dict(title="ACV-001 v1.0 segmented Japanese data", author="YiChen Huang (2025)",
              singer="Jonathan Huang / 黃奕晨", source=SOURCE, archive=URL,
              license="CC-BY-SA-4.0", license_url="https://creativecommons.org/licenses/by-sa/4.0/",
              terms=SOURCE+"#license",
              scope="Supplementary acoustic research. Review song rights before any release.")
SONGS = tuple(f"jp_{i:03d}" for i in range(1, 24))
SPLIT = partition(SONGS, 4, 4)
GLIDE_GAP = "jp_002_seg019"


def parse_pitch(token):
    if token == "rest":
        return None
    m = re.fullmatch(r"([A-G]#?[1-7])([+-][0-9]+)?", token)
    if not m or abs(int(m[2] or "0")) > 100:
        raise ValueError("Invalid ACV note spelling")
    return note(m[1])+int(m[2] or "0")/100.


def timing(key, ds, lines):
    phones = htk(lines)
    groups = np.array(ds["ph_num"].split(), dtype=int)
    counts = np.r_[0, np.cumsum(groups)]
    f = np.array(ds["ph_dur"].split(), dtype=float)
    ticks = [int(line.split()[0]) for line in lines]+[int(lines[-1].split()[1])]
    note_lengths = np.array(ds["note_dur"].split(), dtype=float)
    names = ds["note_seq"].split()
    slur = np.array(ds["note_slur"].split(), dtype=int)
    glide = ds["note_glide"].split()
    if ([p.symbol for p in phones] != ds["ph_seq"].split()
            or ds["offset"] != 0 or f.shape != (len(phones),)
            or not np.allclose(f, np.diff(ticks)/1.e7, rtol=0., atol=7.e-7)
            or counts[-1] != len(phones) or np.any(groups <= 0)
            or len(names) != len(slur) or len(note_lengths) != len(names)
            or not np.isfinite(note_lengths).all() or np.any(note_lengths <= 0)
            or not np.isin(slur, (0, 1)).all() or slur[0] != 0 or (slur == 0).sum() != len(groups)
            or set(glide) != {"none"} or len(names)-len(glide) != int(key == GLIDE_GAP)):
        raise ValueError("Inconsistent timing, syllable groups or note links")
    t = np.r_[0., np.cumsum(note_lengths)]
    group_starts = np.r_[np.flatnonzero(slur == 0), len(slur)]
    error = float(np.max(abs(t[group_starts]-np.asarray(ticks)[counts]/1.e7)))
    if error > .011:
        raise ValueError("Source phone and note clocks diverge")
    ends = np.rint(t*SR).astype(int).tolist()
    notes = tuple(Note(ends[i], ends[i+1], parse_pitch(n), bool(slur[i])) for i, n in enumerate(names))
    # In this release a linked interval can be a rest or follow one. Preserve
    # the author's group boundary without assuming that it is sung legato.
    rest_links = sum(n.continuation and (n.midi is None or notes[i-1].midi is None)
                     for i, n in enumerate(notes))
    return phones, notes, dict(groups=len(groups), glide_gap=key == GLIDE_GAP, max_drift_ms=error*1000.,
                               rest_links=rest_links,
                               mixed=any("/" in p.symbol for p in phones))


def members(raw, keys):
    text = raw.decode("utf-8-sig")
    decoder = json.JSONDecoder()
    pos = 0
    for key in keys:
        while pos < len(text) and text[pos].isspace():
            pos += 1
        (row,), pos = decoder.raw_decode(text, pos)
        yield key, row
    if text[pos:].strip():
        raise ValueError("Unexpected DS inventory")


def waveforms(raw, keys):
    if hashlib.sha256(raw).hexdigest() != STREAM:
        raise ValueError("Waveform export did not preserve archive order")
    stream = io.BytesIO(raw)
    for key in keys:
        header = stream.read(8)
        count = int.from_bytes(header[4:], "little")
        if header[:4] != b"RIFF" or not 32 <= count <= 2_000_000:
            raise ValueError("Invalid waveform header")
        wav = header+stream.read(count)
        if len(wav) != count+8:
            raise ValueError("Truncated waveform")
        yield key, wav
    if stream.read(1):
        raise ValueError("Unexpected waveform count")


def raw_archive(path, executable):
    if (path.stat().st_size != 193953616 or sha256(path) != SHA
            or not executable.is_file() or not executable.is_absolute()
            or executable.name.lower() not in ("unrar.exe", "unrar")):
        raise ValueError("Need the original Japanese archive and an absolute local UnRAR path")
    program, archive = str(executable.resolve()), str(path.resolve())

    def invoke(*args):
        return subprocess.check_output([program, *args], stdin=subprocess.DEVNULL, timeout=180,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    names = [PurePosixPath(k.replace(chr(92), "/")) for k in invoke("lb", "-c-", archive).decode("ascii").splitlines()]
    keys = [p.stem for p in names if p.parent == PurePosixPath("ja/ds") and p.suffix == ".ds"]
    if (len(names) != 1684 or len(set(names)) != len(names) or len(keys) != 559 or sorted(keys) != keys
            or any(not re.fullmatch("jp_[0-9]{3}_seg[0-9]{3}", k) for k in keys)
            or set(k[:6] for k in keys) != set(SONGS)
            or any([p.stem for p in names if p.suffix == ext] != keys for ext in (".wav", ".lab"))):
        raise ValueError("Unexpected ACV file list or order")

    def export(pattern):
        return invoke("p", "-inul", "-p-", archive, pattern.replace("/", os.sep))

    table = list(csv.DictReader(io.StringIO(export("ja/transcriptions.csv").decode("utf-8-sig"))))
    if len(table) != len(keys) or {r["name"] for r in table} != set(keys):
        raise ValueError("Different transcription inventory")
    mapping = {r["name"]:r for r in table}
    labels = export("ja/labs/*.lab").decode("utf8").splitlines()
    ds = dict(members(export("ja/ds/*.ds"), keys))
    pos = 0
    for key, raw in waveforms(export("ja/wavs/*.wav"), keys):
        item = ds[key]
        for field in ("ph_seq", "ph_num", "note_seq", "note_glide", "ph_dur", "note_dur"):
            a, b = mapping[key][field].split(), item[field].split()
            if "dur" in field:
                equal = len(a) == len(b) and np.allclose(np.array(a, float), np.array(b, float), atol=1.e-6, rtol=0.)
            else:
                equal = a == b
            if not equal:
                raise ValueError("Inconsistent DS and CSV annotations")
        end = pos+len(item["ph_seq"].split())
        phones, notes, flags = timing(key, item, labels[pos:end])
        pos = end
        audio = decode(raw, 44100, "PCM_16")
        row = Recording("acv001", key, key[:6], SPLIT[key[:6]], hashlib.sha256(raw).hexdigest(),
                        44100, audio, phones, notes, "derived", flags)
        row.check()
        yield row
    if pos != len(labels):
        raise ValueError("Unused phone labels")
