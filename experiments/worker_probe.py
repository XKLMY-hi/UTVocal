"""Measure real pipe round trips in a separate prewarmed score-rendering process.

Each timed render sends the score, full editable pitch and expression state,
and transfers all mono PCM back. No rendering cache or local audio export.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments.score_benchmark import interiors, timing, track_phrase
from utvocal import bridge, resident
from utvocal.dsp import SR, HOP
from utvocal.provenance import sha256
from utvocal.score import read_ust, score_key


KEYS = ("joint_model", "svs_model", "field", "timing", "tuner", "checkpoint", "profile", "intonation", "connection_style",
        "anchor", "singer_prior", "rough_model", "device", "threads", "texture", "code_model", "upper_model",
        "high_grid", "pitch_profile", "onset_profile", "onset_strength", "effort_model")


def command(a):
    cmd = [sys.executable, "-u", "-m", "utvocal.worker"]
    if a.bound_energy:
        cmd.append("--bound-energy")
    if a.pitch_detail:
        cmd.extend(("--pitch-detail", a.pitch_detail))
    for key in KEYS:
        value = getattr(a, key)
        if value is not None:
            for pair in value if isinstance(value, list) else (value,):
                cmd.extend(("--"+key.replace("_", "-"), str(pair)))
    return cmd


def message(i, op, revision=1, **data):
    return (json.dumps(dict(id=i, revision=revision, op=op, **data), ensure_ascii=False,
                       separators=(",", ":"), allow_nan=False)+"\n").encode("utf8")


def read(stream):
    raw = stream.readline(bridge.MAX_SAMPLES)
    if not raw:
        raise EOFError("Worker ended unexpectedly")
    info = json.loads(raw.decode("utf8"))
    n = info["bytes"]
    if (info["format"] != bridge.FORMAT or type(n) is not int or not 0 <= n <= 4*(bridge.MAX_SAMPLES+SR)
            or n%4 or n > 0 and (n != 4*info["samples"] or info["encoding"] != "f32le")):
        raise ValueError("Invalid worker reply")
    payload = stream.read(n)
    if len(payload) != n:
        raise EOFError("Partial PCM reply")
    return info, np.frombuffer(payload, "<f4")


@contextmanager
def worker(a):
    with subprocess.Popen(command(a), stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:
        try:
            yield p
        finally:
            p.stdin.close()
            try:
                code = p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
                raise
            if code:
                raise RuntimeError(f"Worker stopped with status {code}")


def curves(file, score):
    doc = json.loads(file.read_text(encoding="utf-8-sig"))
    if doc["score_sha256"] != score_key(score):
        raise ValueError("Curve for a different score")
    return doc["curves"]


def probe(a):
    score = read_ust(a.score)
    phrase = bridge.serialize(score)
    info = dict(score=phrase)
    if a.expressions:
        info["expressions"] = curves(a.expressions, score)
    if a.techniques:
        info["techniques"] = curves(a.techniques, score)
    tic = perf_counter()
    with worker(a) as p:
        serial = 0

        def send(op, rev=1, *, ok=True, **data):
            nonlocal serial
            serial += 1
            start = perf_counter()
            p.stdin.write(message(serial, op, rev, **data))
            p.stdin.flush()
            reply, pcm = read(p.stdout)
            ms = 1000.*(perf_counter()-start)
            if (reply["id"], reply["revision"], reply["ok"]) != (serial, rev, ok):
                raise ValueError(f"Unexpected response to {op}: {reply.get('message', reply.get('error'))}")
            return reply, pcm, ms

        ready, data = read(p.stdout)
        startup = 1000.*(perf_counter()-tic)
        if not ready["ok"] or ready["id"] != 0 or ready["op"] != "ready" or len(data):
            raise ValueError("No ready message")
        preview, _, first_preview = send("preview", score=phrase)
        state = preview["plan"]
        lead = state["lead"]
        native, y, first_render = send("render", plan=state, **info)
        if (len(y) != score.samples+lead or not np.isfinite(y).all() or not np.any(y)
                or native["origin"] != -lead or len(preview["editable"]) != len(state["cents_from_A4"])):
            raise ValueError("Invalid first result")
        print("startup", round(startup, 1), "first", round(first_render, 1), flush=True)
        durations = {}
        for op, inputs in (("preview", dict(score=phrase)), ("render", dict(plan=state, **info)),
                           ("host", dict(plan=state, rate=44100, **info))):
            wall, compute = [], []
            for i in range(a.runs):
                doc, audio, elapsed = send("render" if op == "host" else op, **inputs)
                if (op == "preview" and doc["plan"] != state or op == "render" and not np.array_equal(y, audio)
                        or op == "host" and (doc["rate"] != 44100 or doc["samples"] !=
                                               bridge.host_point(score.samples, 44100)-doc["origin"])):
                    raise ValueError("Timing changed pitch, samples, or replay")
                wall.append(elapsed)
                compute.append(doc["engine_ms"])
            durations[op] = dict(pipe=timing(wall), compute=timing(compute))
            print(op, durations[op]["pipe"], flush=True)
        last = score.notes[-1]
        pitch = np.asarray(state["cents_from_A4"])
        edited = pitch.copy()
        edit_at = last.start+lead
        edited[(np.arange(len(edited))+.5)*HOP >= edit_at] += 100.
        _, alt, _ = send("render", 2, plan=dict(state, cents_from_A4=edited.tolist()), **info)
        delta = 1200*np.log2(track_phrase(alt)/track_phrase(y))
        pos = np.arange(len(delta))*2*HOP+SR//40
        valid = delta[(pos > edit_at+.05*SR) & (pos < lead+last.end-.05*SR) & np.isfinite(delta)]
        changed = np.flatnonzero(y != alt)
        if not len(valid) or not len(changed) or abs(np.median(valid)-100.) > 5.:
            raise ValueError("The last note did not respond to the pitch edit")
        # Replacing a voice must not mutate the precomputed pitch or first profile.
        switched = None
        if a.profile and len(a.profile) > 1:
            second, _, _ = send("preview", 3, voice=1, score=phrase)
            if (second["voice"] != 1 or second["editable"] != preview["editable"]
                    or (a.pitch_profile and second["plan"]["pitch_evidence"] != ready["pitch_profiles"][1])):
                raise ValueError("Wrong voice-specific pitch evidence")
            _, other, _ = send("render", 3, voice=1, plan=state, **info)
            switched = float(np.linalg.norm(y-other)/np.linalg.norm(y))
            if not switched:
                raise ValueError("Use two distinct profiles to test switching")
        stale = dict(state, score_sha256="0"*64)
        rejected, _, _ = send("render", 4, plan=stale, ok=False, **info)
        if rejected["error"] != "invalid":
            raise ValueError("Stale score was not rejected")
        one, two = serial+1, serial+2
        p.stdin.write(message(one, "render", 5, plan=state, **info)+message(two, "cancel", 6, target=one))
        p.stdin.flush()
        replies = dict((r["id"], (r, len(samples))) for r, samples in (read(p.stdout), read(p.stdout)))
        if (not replies[two][0]["accepted"] or replies[one][0].get("error") != "cancelled"
                or replies[one][1] or replies[one][0]["revision"] != 5):
            raise ValueError("Cancellation lost or leaked stale samples")
        serial = two
        _, check, _ = send("render", 7, plan=state, **info)
        if not np.array_equal(y, check):
            raise ValueError("Stale execution state")
        send("close", 7)
    return dict(setup_ms=startup, ready=ready, first_preview_ms=first_preview, first_render_ms=first_render,
                times=durations, native=native, pitch=interiors(score, lead, pitch, y),
                edit=dict(windows=len(valid), cents=float(np.median(valid)), first_sample=int(changed[0])-edit_at),
                switched=switched, cancelled=True, stale_rejected=True, resumed=True,
                sources={m.__name__:sha256(Path(m.__file__)) for m in (resident, bridge)},
                worker=sha256(Path(resident.__file__).with_name("worker.py")), script=sha256(Path(__file__)),
                score=sha256(a.score), expressions=sha256(a.expressions) if a.expressions else None,
                techniques=sha256(a.techniques) if a.techniques else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    resident.arguments(parser)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--score", type=Path, default=Path("examples/sora.ust"))
    parser.add_argument("--expressions", type=Path)
    parser.add_argument("--techniques", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.suffix.lower() != ".json" or args.out.exists() or args.runs < 1:
        parser.error("Use a fresh report and a positive repeat count")
    result = probe(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(result["edit"])
