"""Exercise a trained worker through UTvTU's real .NET phrase and tempo implementation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments import worker_probe as wp
from experiments.score_benchmark import interiors, track_phrase
from utvocal import bridge, resident
from utvocal.dsp import HOP, SR
from utvocal.provenance import sha256
from utvocal.score import score_key


def verify(doc, data):
    score = bridge.parse(doc["score"])
    if (score.samples != 5*SR or [n.end for n in score.notes] !=
            [24000,48000,72000,96000,132000,168000,204000,240000]):
        raise ValueError("Unexpected tempo map")
    lead = doc["lead"]
    offset = 0
    samples = {}
    for name, rate, origin in (("before", SR, 0), ("after", SR, 0), ("host", 44100, 66550)):
        h = doc[name]
        count = bridge.host_point(origin+score.samples, rate)-bridge.host_point(origin-lead, rate)
        if (not h["ok"] or h["bytes"] != 4*count or h["rate"] != rate or h["score_sha256"] != score_key(score)
                or h["origin"] != bridge.host_point(origin-lead, rate) or h["samples"] != count
                or h["lead"] != bridge.host_point(origin, rate)-h["origin"]):
            raise ValueError("Misaligned editor audio")
        wave = np.frombuffer(data, "<f4", count=count, offset=offset)
        if not np.isfinite(wave).all() or not wave.any():
            raise ValueError("Invalid PCM")
        offset += 4*count
        samples[name] = wave
    if offset != len(data):
        raise ValueError("Excess audio data")
    expected, converted = bridge.place(samples["after"], 66550, lead, 44100)
    # The 44.1 kHz phrase has a nonzero absolute origin and therefore a different FIR phase.
    if (not np.array_equal(converted, samples["host"]) or doc["shifted"] != 66550
            or abs((doc["positionMs"]-doc["leadingMs"])*44.1-expected["origin"]) > 1e-6
            or abs(doc["estimatedLengthMs"]*44.1-len(converted)) > 1e-6):
        raise ValueError("Incorrect resampling or placement")
    delta = 1200*np.log2(track_phrase(samples["after"])/track_phrase(samples["before"]))
    centers = (np.arange(len(delta))*2*HOP+SR//40)-lead
    region = (centers >= score.notes[-1].start+4800) & (centers < score.samples-4800)
    edit = delta[region]
    # Gate and note bounds are fixed a priori. Missing F0 stays in the denominator.
    correct = int((abs(edit-100.) <= 5.).sum())
    if (not len(edit) or correct/len(edit) < .9 or doc["worst_ticks"] >= .001 or doc["kept"] != -38
            or not doc["editable"] < doc["pitch_frames"] or not 0 < lead < 6000):
        raise ValueError("An editor command failed to reach the waveform")
    doc["edit"] = dict(n=len(edit), within_5=correct, cents=float(np.nanmedian(edit)), host_identical=True)
    for tag, key in (("before", "baseline"), ("after", "adjusted")):
        doc[tag]["f0"] = interiors(score, lead, np.asarray(doc.pop(key)), samples[tag])
    return doc


def run(a):
    host = a.host.resolve()
    sdk = a.assembly.resolve()
    root = Path(__file__).resolve().parent
    core = host/"OpenUtau.Core.dll"
    if not core.is_file() or not sdk.is_file():
        raise ValueError("Build the local x64 editor fixture against your own host first")
    tic = time.perf_counter()
    result = subprocess.run(["dotnet", str(sdk), str(host), *wp.command(a)],
                            check=True, timeout=240, stdout=subprocess.PIPE)
    header, pcm = result.stdout.split(b"\n", 1)
    doc = verify(json.loads(header), pcm)
    doc["seconds"] = time.perf_counter()-tic
    doc["proof"] = dict(host=sha256(core), harness=sha256(sdk), script=sha256(Path(__file__)),
                        fixture={p.name:sha256(p) for p in sorted((root/"editor").glob("*.cs"))},
                        probe=sha256(Path(wp.__file__)), bridge=sha256(Path(bridge.__file__)),
                        resident=sha256(Path(resident.__file__)), worker=sha256(Path(resident.__file__).with_name("worker.py")))
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    resident.arguments(p)
    p.add_argument("--host", type=Path, required=True)
    p.add_argument("--assembly", type=Path, default=Path("outputs/editor/bin/EditorProbe/release/EditorProbe.dll"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if (args.out.exists() or args.out.suffix.lower() != ".json"
            or args.out.resolve().is_relative_to(args.host.resolve())):
        p.error("Use a new report outside your host directory")
    report = run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(report["edit"], report["worst_ticks"], report["before"]["f0"])
