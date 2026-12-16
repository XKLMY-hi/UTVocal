"""Run the installed classic UTAU resampler on private scratch copies of a verified panel.

No editor, plugins, render cache, executable paths from songs or files from
the bank other than the chosen WAV. All outputs except scalar metrics expire
with the temporary directory. Never bundle either executable or voicebank.
"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf

from experiments import compare_vowels_v2 as vowels, worldline_reference as common
from utvocal.dsp import SR
from utvocal.provenance import sha256
from utvocal.resampling import to_48k
from utvocal.score import note_name
from utvocal.voicebank import scan


ORIGINAL = "fca8affa0398f157bd2a00e3d07e400c60c1c03c190e9bcb5e89e17dad7abd4c"
RATE = 44100


def arguments(entry, rate, midi, size):
    start, stop = entry["start_sample"], entry["end_sample"]
    if (rate != RATE or not 0 <= midi <= 127 or not 0 < size <= 60*SR or not 0 <= start < stop
            or not 0. <= entry["consonant_ms"] <= (stop-start)*1000/rate):
        raise ValueError("Expected a valid 44.1 kHz UTAU panel clip")
    # File names are fixed, local and ASCII for compatibility with this renderer.
    return ["input.wav", f"tone{midi}.wav", note_name(midi), "100", "",
            f"{start*1000/rate:.9f}", f"{size*1000/SR:.9f}",
            f"{entry['consonant_ms']:.9f}", f"{-(stop-start)*1000/rate:.9f}", "100", "0", "!120", "AA"]


def align(x, sr, size):
    if (sr != RATE or x.ndim != 1 or not np.isfinite(x).all() or size < 1
            or not 0 <= len(x)-size*RATE/SR <= 2*RATE/1000):
        raise ValueError("Unexpected rate, size or samples from the original engine")
    y = to_48k(x, sr)
    if len(y) < size:
        raise ValueError("Truncated render")
    return y[:size]


class Classic:
    def __init__(self, exe, root, digests):
        self.exe = exe.resolve(strict=True)
        if (os.name != "nt" or self.exe.name.lower() != "resampler.exe" or sha256(self.exe) != ORIGINAL):
            raise ValueError("This audit requires the pinned original Windows resampler.exe")
        self.root = root
        self.digests = frozenset(digests)
        self.copies = {}
        self.runs = []

    def render(self, path, entry, rate, midi, size):
        params = arguments(entry, rate, midi, size)
        if path not in self.copies:
            work = self.root/str(len(self.copies))
            work.mkdir()
            local = work/params[0]
            shutil.copyfile(path, local)
            if sha256(local) not in self.digests or sf.info(local).samplerate != RATE:
                raise ValueError("Bad scratch copy")
            self.copies[path] = work
        work = self.copies[path]
        dest = work/params[1]
        if dest.exists():
            raise ValueError("Repeated note request")
        warm = (work/"input_wav.frq").is_file()
        start = time.perf_counter()
        proc = subprocess.run([str(self.exe), *params], cwd=work, shell=False, timeout=60, capture_output=True,
                              stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        elapsed = time.perf_counter()-start
        if proc.returncode or not dest.is_file():
            raise RuntimeError(f"Original resampler returned {proc.returncode} without usable output")
        audio, sr = sf.read(dest, dtype="float32")
        result = align(audio, sr, size)
        self.runs.append(dict(frq=warm, elapsed=elapsed, extra_ms=1000*(len(audio)/sr-size/SR)))
        return result


def run(a):
    root = a.bank.resolve(strict=True)
    profile = json.loads(vowels.PROFILE.read_text(encoding="utf8"))
    items = vowels.inventory(root, scan(root), profile["layers_midi"], a.panel)
    doc = dict(panel=a.panel, templates=[r for r in items if r["ctx"] == "V"],
               cases=[r for r in items if r["ctx"] != "V"])
    with TemporaryDirectory() as folder:
        scratch = Path(folder).resolve()
        if scratch.is_relative_to(root) or scratch.is_relative_to(a.engine.resolve().parent):
            raise ValueError("Route temporary files outside the bank and install")
        engine = Classic(a.engine, scratch, [r["sha256"] for r in items])
        rows = common.measure(engine, root, doc, render_note=Classic.render, engine="original")
        if len(engine.runs) != len(items)*len(vowels.SHIFTS) or len(engine.copies) != len(items):
            raise ValueError("Inconsistent classic engine coverage")
    return dict(engine="UTAU resampler.exe", engine_sha256=ORIGINAL, source=sha256(Path(__file__)),
                measuring=sha256(Path(common.__file__)), panel=a.panel, templates=doc["templates"],
                cases=rows, summary=vowels.summarize(rows), calls=engine.runs)


def compare(original, candidate):
    if original["engine_sha256"] != ORIGINAL or original["engine"] != "UTAU resampler.exe":
        raise ValueError("Not the frozen original engine")
    if original["summary"] != vowels.summarize(original["cases"]):
        raise ValueError("Inconsistent stored original metrics")
    if candidate["summary"] != vowels.summarize(candidate["cases"]):
        raise ValueError("Inconsistent stored candidate metrics")
    return common.pair(original, candidate, engine="original", label="utau")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--engine", type=Path)
    mode.add_argument("--previous", type=Path)
    p.add_argument("--panel", choices=tuple(vowels.GROUPS))
    p.add_argument("--bank", type=Path, default=Path("data/tyc"))
    p.add_argument("--vowels", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if (a.out.suffix.lower() != ".json" or a.out.exists() or bool(a.panel) != bool(a.engine)
            or (a.previous and not a.vowels) or a.out.resolve().is_relative_to(a.bank.resolve())
            or (a.engine and a.out.resolve().is_relative_to(a.engine.resolve().parent))):
        p.error("Use --engine with --panel, or --previous with --vowels, and a fresh JSON report outside inputs")
    result = run(a) if a.engine else json.loads(a.previous.read_text(encoding="utf8"))
    if a.vowels:
        candidate = json.loads(a.vowels.read_text(encoding="utf8"))
        result.update(candidate=candidate["v2"], vowels_sha256=sha256(a.vowels),
                      comparison=compare(result, candidate))
        print(result["comparison"])
    print(result["summary"]["pitch"])
    content = json.dumps(result, indent=2, allow_nan=False, ensure_ascii=False)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    with a.out.open("x", encoding="utf8") as stream:
        stream.write(content)
