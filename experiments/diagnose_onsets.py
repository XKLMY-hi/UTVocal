"""Locate every missed or octave-displaced waveform frame in a frozen V2 matrix."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.check_pitch import track
from experiments.compare_numeric import index_cases
from experiments.numeric_audit import REST, observe
from experiments.verify_extremes import difference_pitch
from utvocal.dsp import HOP, SR
from utvocal.phrase import PhraseRenderer
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.score import Note, Score
from utvocal.voicebank import resolve_entry


def examine(renderer, baseline):
    index_cases(baseline)
    protocol = baseline["protocol"]
    if renderer.codec.checkpoint != protocol["base_sha256"] or protocol["head_sha256"] is not None:
        raise ValueError("Use the exact V2 checkpoint in the report")
    items = {i["alias"]:i for i in baseline["sources"]}
    errors = []
    for row in baseline["cases"]:
        if row["within_50"] == row["frames"]:
            continue
        src = items[row["alias"]]
        entry = resolve_entry(renderer.report, src["alias"])
        if (sha256(renderer.bank/entry["wav"]) != src["file_sha256"] or
                entry["start_sample"] != src["start"] or entry["end_sample"] != src["stop"]):
            raise ValueError("Source or slicing changed")
        midi = protocol["layers_midi"][row["layer"]]
        start = REST+src["pre"]
        count = row["samples"]
        note = Note("?"+src["alias"], midi, start, start+count)
        phrase = renderer.prepare(Score((note,), note.end+REST), flat=True)
        shift = row["cents"]
        target = 440*2**((midi-69+shift/100)/12)
        stats, audio = observe(renderer, phrase, count, midi, shift)
        if any(stats[field] != row[field] for field in ("frames", "detected", "within_50", "octave_errors")):
            raise RuntimeError("Unable to reproduce failure")
        unit = phrase.sources[0]
        carrier = replace(unit, residual=torch.zeros_like(unit.residual))
        _, tone = observe(renderer, replace(phrase, sources=(carrier,)), count, midi, shift)
        residual = audio-tone
        a, b, c, d = [1200*np.log2(f/target) for f in
                      (track(audio, max_hz=1200), difference_pitch(audio), track(tone, max_hz=1200),
                       track(residual, max_hz=1200))]
        for i in np.flatnonzero(~(abs(a) <= 50)):
            window = slice(2*i*HOP, (2*i+10)*HOP)
            e = [float(np.mean(x[window]**2)) for x in (tone, residual)]
            errors.append(dict(alias=src["alias"], ratio=row["ratio"], shift=shift,
                               window_ms=int(i*10), target_hz=target,
                               carrier_to_residual_db=float(10*np.log10((e[0]+1e-12)/(e[1]+1e-12))),
                               **{key:float(arr[i]) if np.isfinite(arr[i]) else None
                                  for key, arr in zip(("primary","independent","carrier","residual"), (a,b,c,d))}))
    expected = sum(r["frames"]-r["within_50"] for r in baseline["cases"])
    if len(errors) != expected:
        raise ValueError("Error count mismatch")
    summary = {field:Counter("undetected" if r[field] is None else "within_50" if abs(r[field]) <= 50
                             else "octave" if abs(abs(r[field])-1200) <= 50 else "other" for r in errors)
               for field in ("primary","independent","carrier","residual")}
    return dict(failures=expected, meters=summary, sources=Counter(r["alias"] for r in errors),
                positions_ms=Counter(r["window_ms"] for r in errors), frames=errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--bank", type=Path, default=Path("data/tyc"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.bank.resolve()):
        parser.error("Use a new output report outside the voicebank")
    torch.set_num_threads(2)
    baseline = json.loads(args.report.read_text(encoding="utf8"))
    renderer = PhraseRenderer(args.bank, V2Codec(args.checkpoint, baseline["device"]))
    result = examine(renderer, baseline)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(dict(report=sha256(args.report), **result), stream, ensure_ascii=False,
                  indent=2, allow_nan=False)
    print({k:v for k,v in result.items() if k!="frames"})
