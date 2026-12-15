"""Read the original NIT SONG070 F001 demonstration data without extracting its scripts.

The mono labels describe recorded phone boundaries. The full-context labels
carry the notated note spans, shared by multiple phones. Preserve both clocks.
"""
from dataclasses import dataclass
import hashlib
from pathlib import PurePosixPath
import re
import tarfile

import numpy as np

from ..provenance import sha256


NAME = "HTS-demo_NIT-SONG070-F001"
ARCHIVE = NAME+".tar.bz2"
URL = "https://hts.sp.nitech.ac.jp/archives/2.3/"+ARCHIVE
SIZE = 101614199
SHA = "5bbcc1c8046c940b2f231b9fc991ae9d8a77a92533c5b453fd1dcdfdf4377f89"
ROWS = "b118422c1381ee033789d77f28c688f3467a445cf34c309823ef406b6f6b4011"
COPYING = "69d5de47c146740e8823d945494ccba557ec97e8523cc7dd640d4e5768c70c05"
README = "66eae67a78bfd34e0412f3be2a0e4474ca233a0943a42553f538a3fd05f37d19"
CREDIT = dict(title="Nitech Japanese Singing Voice Database NIT SONG070 F001 (HTS demo subset)",
              author="Nagoya Institute of Technology, Department of Computer Science (2004-2015), HTS Working Group",
              url=URL, license="CC-BY-3.0", license_url="https://creativecommons.org/licenses/by/3.0/")
FAMILY = "nitech/F001"
IDS = (3,4,7,10,12,14,15,16,19,20,21,22,23,25,28,29,30,37,39,40,41,45,48,50,51,54,55,59,60,63,70)
KEYS = tuple(f"nitech_jp_song070_f001_{n:03d}" for n in IDS)
SR = 48000
TICKS = 10_000_000


@dataclass(frozen=True)
class Phone:
    symbol: str
    start: int
    stop: int
    score_start: int
    score_stop: int
    midi: int | None


def note(label):
    if label == "xx":
        return None
    match = re.fullmatch(r"([A-G])([b#]?)([0-8])", label)
    if not match:
        raise ValueError("Unknown note label")
    steps = (0,2,4,5,7,9,11)["CDEFGAB".index(match[1])]
    return 12*(int(match[3])+1)+steps+{"":0,"b":-1,"#":1}[match[2]]


def align(mono, full, samples):
    def rows(data):
        for row in data.decode("ascii").splitlines():
            a, b, symbol = row.split()
            start, stop = (round(int(t)*SR/TICKS) for t in (a,b))
            if not 0 <= start < stop:
                raise ValueError("Empty or negative label")
            yield start, stop, symbol

    phones = []
    prev, span = 0, (0,0,None)
    for (start, stop, symbol), (a, b, context) in zip(rows(mono), rows(full), strict=True):
        phone = re.search(r"-([^+]+)\+", context)
        token = re.search(r"/E:([^\]]+)\]", context)
        if not phone or not token or phone[1] != symbol or start != prev:
            raise ValueError("Unaligned or inconsistent Nitech phone labels")
        midi = note(token[1])
        if span != (a,b,midi) and a != span[1]:
            raise ValueError("Gap or overlap in the written score")
        phones.append(Phone(symbol, start, stop, a, b, midi))
        prev, span = stop, (a,b,midi)
    # Mono times are rounded to the acoustic grid. Scores 023 and 025
    # have different final pause lengths. Do not time-stretch the recording.
    if (not phones or abs(prev-samples) > 120 or abs(span[1]-samples) > 3600
            or any(x.stop > samples for x in phones if x.symbol not in ("pau","sil"))):
        raise ValueError("Label and audio lengths disagree")
    return tuple(phones)


def load(path):
    if path.stat().st_size != SIZE or sha256(path) != SHA:
        raise ValueError("Expected the original HTS 2.3 NIT SONG070 archive")
    wanted = {f"{NAME}/data/{name}":(name,None) for name in ("COPYING","README")}
    for stem in KEYS:
        wanted[f"{NAME}/data/raw/{stem}.raw"] = ("raw",stem)
        for label in ("mono","full"):
            wanted[f"{NAME}/data/labels/{label}/{stem}.lab"] = (label,stem)
    found = {}
    # Read only known regular files. No third-party executable is run or unpacked.
    with tarfile.open(path, mode="r|bz2") as archive:
        for member in archive:
            key = wanted.get(PurePosixPath(member.name).as_posix())
            if key is None:
                continue
            if not member.isfile() or not 0 < member.size < 32 << 20 or key in found:
                raise ValueError("Unexpected Nitech archive member")
            found[key] = archive.extractfile(member).read()
    if set(found) != set(wanted.values()):
        raise ValueError("Incomplete Nitech archive")
    for file, expected in [("COPYING",COPYING), ("README", README)]:
        if hashlib.sha256(found[file,None]).hexdigest() != expected:
            raise ValueError("Unexpected Nitech license or format statement")
    for stem in KEYS:
        raw = found.pop(("raw",stem))
        x = np.frombuffer(raw, dtype="<i2").astype("float32")/32768.
        labels = align(found["mono",stem], found["full",stem], len(x))
        yield stem, hashlib.sha256(raw).hexdigest(), x, labels
