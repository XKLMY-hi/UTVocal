"""Factorial pitch x length evaluation, with no WAV exports or optimizer steps."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.audit_harmonics import envelope
from experiments.check_pitch import track
from experiments.compare_codec import measure as band_metrics
from utvocal.dsp import SR
from utvocal.inference import LocalCodec, load_audio
from utvocal.phrase import PhraseRenderer
from utvocal.provenance import sha256
from utvocal.score import Note, Score
from utvocal.voicebank import resolve_entry


PROFILE = Path(__file__).with_name("tyc_v1.json")
REST = SR//10


def pitch_stats(hz, target):
    """Scoring denominator is the requested timeline, including all dropouts."""
    if not len(hz) or target <= 0:
        raise ValueError("Empty pitch grid or invalid target")
    found = hz[np.isfinite(hz) & (hz > 0)]
    cents = 1200*np.log2(found / target)
    error = np.abs(cents)
    return dict(frames=len(hz), detected=len(found), within_50=int((error <= 50).sum()),
                octave_errors=int((np.abs(error-1200) <= 50).sum()),
                median_bias=float(np.median(cents)) if len(found) else None,
                p95_abs=float(np.percentile(error, 95)) if len(found) else None)


def calibrate(profile):
    """Positive and negative controls for the independent waveform meter."""
    t = np.arange(SR//5)/SR
    errors = []
    for midi in sorted(set(profile["layers_midi"].values())):
        for shift in profile["offsets_cents"]:
            hz = 440*2**((midi-69 + shift/100)/12)
            phase = 2*np.pi*hz*t
            for audio in (.25*np.sin(phase), .17*np.cos(phase)+.25*np.sin(2*phase)+.1*np.cos(3*phase)):
                stats = pitch_stats(track(audio, max_hz=1200), hz)
                if stats["within_50"] != stats["frames"]:
                    raise RuntimeError(f"Pitch detector failed calibration at {hz} Hz")
                errors.append(stats["p95_abs"])
    if np.isfinite(track(np.zeros_like(t), max_hz=1200)).any():
        raise RuntimeError("False positive on silence")
    return dict(tones=len(errors), max_p95_abs_cents=max(errors), silence_detections=0)


def descriptor(audio):
    """Median relative log band energies, in the central half of the note."""
    matrix = envelope(audio)
    margin = matrix.shape[1]//4
    return np.median(matrix[:, margin:matrix.shape[1]-margin], axis=1)


def classify(refs, queries):
    """Compare vowel templates to kV queries in the same layer; no fitted parameters."""
    distances = np.abs(np.asarray(queries)[:, None, :] - np.asarray(refs)[None, :, :]).mean(-1)
    matches = np.argmin(distances, axis=1)
    ties = (distances == distances.min(1, keepdims=True)).sum(1) > 1
    return np.where(ties, -1, matches)


def summarize(rows):
    total = {k: sum(r[k] for r in rows) for k in ("frames", "detected", "within_50", "octave_errors")}
    fractions = [r["within_50"]/r["frames"] for r in rows]
    return dict(**total, cases=len(rows), macro=float(np.mean(fractions)),
                micro=total["within_50"]/total["frames"], p10_case=float(np.percentile(fractions, 10)),
                missing=total["frames"]-total["detected"], peak=max(r["peak"] for r in rows),
                max_length_error=max(abs(r["length_error"]) for r in rows),
                max_rest_abs=max(r["rest_abs"] for r in rows))


def observe(renderer, phrase, count, midi, shift):
    audio = renderer.render(phrase, phrase.pitch+shift)
    # The lead-in starts at REST. The scored vowel starts after preutterance.
    start = phrase.units[0].note.start + phrase.lead
    note = audio[start:start+count]
    if len(note) != count or len(audio) != start+count+REST or not np.isfinite(audio).all():
        raise RuntimeError("Truncated or nonfinite note")
    target = 440*2**((midi-69 + shift/100)/12)
    stats = pitch_stats(track(note, max_hz=1200), target)
    stats.update(length_error=len(audio)-(start+count+REST),
                 rest_abs=float(max(abs(audio[:REST]).max(), abs(audio[start+count:]).max())),
                 peak=float(abs(audio).max()))
    return stats, note


def evaluate(renderer, profile, plain=None):
    rows, sources, recon, retrieval = [], [], [], []
    vowels = profile["vowels"]
    consonants = profile["consonant_vowels"]
    if len(vowels) != len(consonants):
        raise ValueError("Template and query vowel counts differ")
    for suffix, midi in profile["layers_midi"].items():
        descriptors = defaultdict(list)
        for syllable in vowels+consonants:
            alias = f"- {syllable}{suffix}"
            entry = resolve_entry(renderer.report, alias)
            path = renderer.bank/entry["wav"]
            raw = load_audio(path, start=entry["start_sample"], stop=entry["end_sample"],
                             resampler=renderer.codec.resampler)
            pre = round(entry["preutterance_ms"]*SR/1000)
            native = len(raw)-pre
            if native*min(profile["length_ratios"]) < SR//20:
                raise ValueError(f"{alias}: shortest case has no full analysis window")
            sources.append(dict(alias=alias, file_sha256=sha256(path),
                                start=entry["start_sample"], stop=entry["end_sample"],
                                pre=pre, consonant_ms=entry["consonant_ms"], native=native))
            descriptors["input"].append(descriptor(raw[pre:]))
            packet = renderer.codec.encode(raw)
            current = band_metrics(raw, renderer.codec.decode(packet))
            if plain is not None:
                recon.append(dict(alias=alias, layer=suffix, base=band_metrics(raw, plain.decode(packet)),
                                  locked=current))
            else:
                recon.append(dict(alias=alias, layer=suffix, v2=current))
            for ratio in profile["length_ratios"]:
                count = round(native*ratio)
                note = Note("?"+alias, midi, pre+REST, pre+REST+count)
                phrase = renderer.prepare(Score((note,), note.end+REST), flat=True)
                if phrase.lead or phrase.units[0].start != REST:
                    raise RuntimeError("Unexpected preutterance layout")
                for shift in profile["offsets_cents"]:
                    stats, signal = observe(renderer, phrase, count, midi, shift)
                    rows.append(dict(alias=alias, layer=suffix, syllable=syllable,
                                     ratio=ratio, cents=shift, samples=count, **stats))
                    if ratio == 1:
                        descriptors[str(shift)].append(descriptor(signal))
        for name, matrix in descriptors.items():
            predicted = classify(matrix[:len(vowels)], matrix[len(vowels):])
            retrieval.append(dict(layer=suffix, condition=name, predictions=predicted.tolist(),
                                  correct=int((predicted == np.arange(len(vowels))).sum())))
        print(suffix, len(rows), "cases", flush=True)
    return dict(sources=sources, reconstruction=recon, retrieval=retrieval, cases=rows)


def aggregate(report):
    rows = report["cases"]
    out = {"overall": summarize(rows)}
    for field in ("cents", "ratio", "layer"):
        groups = defaultdict(list)
        for row in rows:
            groups[str(row[field])].append(row)
        out[field] = {key: summarize(group) for key, group in groups.items()}
    cells = defaultdict(list)
    for row in rows:
        cells[f"{row['cents']}:{row['ratio']}"].append(row)
    out["cells"] = {k: summarize(v) for k, v in cells.items()}
    out["reconstruction"] = {}
    pairs = report["reconstruction"]
    for model in (k for k in pairs[0] if k not in ("alias", "layer")):
        out["reconstruction"][model] = {
            k: float(np.median([r[model][k] for r in pairs if r[model][k] is not None]))
            for k in pairs[0][model] if any(r[model][k] is not None for r in pairs)}
    hits = defaultdict(int)
    for row in report["retrieval"]:
        hits[row["condition"]] += row["correct"]
    out["retrieval_correct"] = dict(hits)
    return out


def silence_test(codec):
    t = np.arange(SR//2)/SR
    signal = np.pad(.25*np.sin(2*np.pi*330*t), SR//4)
    packet = codec.encode(signal)
    result = {}
    for use_guard in [False, True]:
        y = codec.decode(packet, silence_guard=use_guard)
        rests = np.r_[y[:SR//5], y[-SR//5:]]
        result["guarded" if use_guard else "raw"] = float(np.sqrt(np.mean(rests**2)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=PROFILE,
                        help="Frozen model fingerprints, layers, syllables and test grid")
    parser.add_argument("--bank", type=Path, default=Path("data/tyc"))
    parser.add_argument("--base", type=Path, default=Path("outputs/foundation/light/checkpoint.pt"))
    parser.add_argument("--head", type=Path, default=Path("outputs/harmonics/v1/paired/head.pt"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.bank.resolve()):
        parser.error("Use a new report directory outside the bank")
    profile = json.loads(args.profile.read_text(encoding="utf8"))
    if (sha256(args.base), sha256(args.head)) != (profile["base_sha256"], profile["head_sha256"]):
        parser.error("Model fingerprints do not match the frozen baseline")
    torch.set_num_threads(4)
    calibration = calibrate(profile)
    codec = LocalCodec(args.base, args.device, pitch_head=args.head)
    renderer = PhraseRenderer(args.bank, codec)
    report = evaluate(renderer, profile, LocalCodec(args.base, args.device))
    report.update(protocol=profile, window="note_start_v1", device=args.device, torch=str(torch.__version__),
                  numpy=np.__version__, calibration=calibration, silence_rms=silence_test(codec))
    summary = aggregate(report)
    args.out.mkdir(parents=True)
    for filename, obj in [("report", report), ("summary", summary)]:
        (args.out/(filename+".json")).write_text(
            json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    print(summary["overall"], summary["reconstruction"], summary["retrieval_correct"])


if __name__ == "__main__":
    main()
