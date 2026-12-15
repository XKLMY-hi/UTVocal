"""Paired, numerical interventions on a frozen codec. Never exports audio or features."""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from experiments.check_pitch import track
from experiments.compare_numeric import index_cases
from experiments.numeric_audit import descriptor
from utvocal.dsp import HOP, SR
from utvocal.harmonics import confidence, features, phase_offsets, sample_bins
from utvocal.inference import LocalCodec, load_audio
from utvocal.provenance import sha256
from utvocal.voicebank import scan, resolve_entry


CONTEXTS = {"V": "あいうえお", "k": "かきくけこ", "s": "さしすせそ",
            "n": "なにぬねの", "m": "まみむめも"}
HOLDOUT = {"V": CONTEXTS["V"], "t": "たちつてと", "h": "はひふへほ", "r": "らりるれろ"}
SHIFTS = (-1200, -400, 0, 400, 1200)
ARMS = ("v1", "no_phase", "raw_detail", "decoded_env", "raw_env", "raw_env_sine",
        "grid", "grid_sine")
GRID_STEP = 160.
LOG_RANGE = 4*np.log(10)  # 80 dB, relative to each frame's peak amplitude


def templates(representations):
    """One reference per vowel, four consonant rows as queries. Positive margin wins."""
    refs = representations["V"]
    result = {}
    for ctx, queries in representations.items():
        if ctx == "V":
            continue
        distances = np.abs(np.asarray(queries)[:, None, :] - np.asarray(refs)[None, :, :]).mean(-1)
        own = distances.diagonal().copy()
        choices = distances.argmin(1)
        choices[(distances == distances.min(1, keepdims=True)).sum(1) > 1] = -1
        np.fill_diagonal(distances, np.inf)
        result[ctx] = {"pred": choices.tolist(), "own": own.tolist(),
                       "margin": (distances.min(1)-own).tolist()}
    return result


def harmonic_profile(x, hz, orders):
    """Sample the log envelope on the *source* grid, as in the V1 training teacher."""
    window = torch.hann_window(2048, device=x.device)
    pad = (len(window)-HOP)//2
    frames = F.pad(x, (pad, pad)).unfold(1, len(window), HOP)
    spectrum = torch.fft.rfft(frames*window, n=4096).abs()
    amp = sample_bins(spectrum, orders*hz*(4096/SR))
    return F.normalize(amp, dim=-1).clamp_min(1e-5).log()


def pack_envelope(log_amp, hz, strength):
    """Experimental 50 Hz side information. No waveform or phase is stored."""
    bins = torch.arange(1, 41, device=hz.device)*GRID_STEP
    grid = sample_bins(log_amp, bins/hz-1)
    grid = (grid - grid.amax(-1, keepdim=True)).clamp_min(-LOG_RANGE)
    # Group four 5 ms frame centers around the center of each 20 ms block.
    weights = strength.unflatten(1, (-1, 4))
    pooled = (grid.unflatten(1, (-1, 4))*weights).sum(2)/weights.sum(2).clamp_min(1e-6)
    return (-pooled*(255/LOG_RANGE)).round().clamp(0, 255).to(torch.uint8)


def read_envelope(code, target_hz, orders):
    """Interpolate the frozen frequency grid at the target harmonic frequencies."""
    grid = -code.float()*(LOG_RANGE/255)
    frames = F.interpolate(grid.transpose(1, 2), scale_factor=4, mode="linear",
                           align_corners=False).transpose(1, 2)
    return sample_bins(frames, target_hz*orders/GRID_STEP-1)


def octave_error(profiles, base_hz):
    """Compare equal Hz, not equal harmonic numbers. Remove one common gain per frame."""
    out = {}
    for shift in (-1200, 1200):
        low = profiles[min(shift, 0)]
        high = profiles[max(shift, 0)]
        f = base_hz * (2 if shift > 0 else 1)
        count = min(low.shape[-1]//2, int(4000/f))
        if count < 2:
            raise ValueError("Too few shared harmonics")
        diff = low[..., 1:2*count:2] - high[..., :count]
        centered = diff - diff.mean(axis=-1, keepdims=True)
        out[str(shift)] = float(np.abs(centered).mean() * 20 / np.log(10))
    return out


def stats_at_center(data, pre, samples, stride):
    """Descriptive code probe. Distances are not comparable across different spaces."""
    lo = round((pre+.25*(samples-pre))/stride)
    hi = round((pre+.75*(samples-pre))/stride)
    x = data[lo:hi]
    return np.r_[x.mean(0), x.std(0)]


@torch.inference_mode()
def trace(codec, raw, pre, midi, *, observer=None, targets=None, arms=ARMS, shifts=SHIFTS):
    model, head, device = codec.model, codec.head, codec.device
    packet = codec.encode(raw)
    p = torch.tensor(packet.frames, device=device)[None]
    z = torch.tensor(packet.z, device=device)[None]
    x = torch.tensor(np.pad(raw, (0, len(packet.frames)*HOP-len(raw))), device=device)[None]
    inputs = model.sources(p, torch.Generator(device=device).manual_seed(421))
    spec = sum(model.components(z, model.controls(p), *inputs))*model.scale
    base = model.synthesize(spec)
    locked = head.render(model, spec, p, 0., lock_phase=True)
    hz = 440*torch.exp2(p[..., 23:24]/1200)
    strength = confidence(p)
    phase = phase_offsets(model, spec, hz, strength, head.orders)
    quad = phase.cos(), phase.sin()
    rms = torch.exp(p[..., :1]*5)
    residual = model.synthesize(head.residual(spec, strength))
    detail = features(spec, p)
    original_detail = features(model.spectrum(x), p)
    source_profiles = {"decoded_env": harmonic_profile(base, hz, head.orders),
                       "raw_env": harmonic_profile(x, hz, head.orders)}
    code = pack_envelope(source_profiles["raw_env"], hz, strength)
    center = slice(round((pre+.25*(len(raw)-pre))/HOP), round((pre+.75*(len(raw)-pre))/HOP))
    reps = dict(raw=descriptor(raw[pre:]), base=descriptor(base[0, pre:len(raw)].cpu().numpy()),
                locked=descriptor(locked[0, pre:len(raw)].cpu().numpy()),
                A=stats_at_center(packet.frames[:, 3:19], pre, len(raw), HOP),
                Z=stats_at_center(packet.z, pre, len(raw), 4*HOP))
    controls = {}
    profiles = {arm:{} for arm in arms}
    for shift, cents in (targets or {s:100*(midi-69)+s for s in shifts}).items():
        target = torch.full_like(hz, cents)
        expected = 440*2**(cents/1200)
        predicted = head(detail, target)
        outputs = dict(v1=predicted, no_phase=predicted, raw_detail=head(original_detail, target))
        pos = head.orders*(expected/hz)-1
        for arm, profile in source_profiles.items():
            outputs[arm] = sample_bins(profile, pos)
        outputs["raw_env_sine"] = outputs["raw_env"]
        outputs["grid"] = outputs["grid_sine"] = read_envelope(code, torch.full_like(hz, expected), head.orders)
        for arm in arms:
            log_amp = outputs[arm]
            profiles[arm][shift] = log_amp[0, center].clamp(-14, 4).cpu().numpy()
            use_phase = arm != "no_phase" and not arm.endswith("_sine")
            voice = head.synthesize_partials(log_amp, target, strength, rms, quad if use_phase else None)
            audio = (voice+residual)[0, pre:len(raw)].cpu().numpy()
            if not np.isfinite(audio).all():
                raise ValueError("Nonfinite intervention output")
            key = f"{arm}:{shift}"
            if observer is not None:
                observer(arm, shift, profiles[arm][shift], audio)
            else:
                reps[key] = descriptor(audio)
            f0 = track(audio, max_hz=1200)
            error = np.abs(1200*np.log2(f0/expected))
            controls[key] = [int((error <= 50).sum()), len(f0)]
    paired = {} if targets else {
        arm: octave_error(rows, 440*2**((midi-69)/12)) for arm, rows in profiles.items()}
    return reps, controls, paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=Path("data/tyc"))
    parser.add_argument("--base", type=Path, default=Path("outputs/foundation/light/checkpoint.pt"))
    parser.add_argument("--head", type=Path, default=Path("outputs/harmonics/v1/paired/head.pt"))
    parser.add_argument("--baseline", type=Path, default=Path("outputs/numeric/v1/report.json"))
    parser.add_argument("--holdout-after", type=Path, help="Check disjoint t/h/r queries after the first report")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.bank.resolve()):
        parser.error("Use a new output directory outside the bank")
    baseline = json.loads(args.baseline.read_text(encoding="utf8"))
    index_cases(baseline)
    profile = baseline["protocol"]
    if (sha256(args.base), sha256(args.head)) != (profile["base_sha256"], profile["head_sha256"]):
        parser.error("Checkpoint mismatch")
    torch.set_num_threads(4)
    codec = LocalCodec(args.base, baseline["device"], pitch_head=args.head)
    inventory = scan(args.bank)
    old = {s["alias"]:s for s in baseline["sources"]}
    contexts, arms, shifts = CONTEXTS, ARMS, SHIFTS
    seen = set()
    if args.holdout_after:
        prior = json.loads(args.holdout_after.read_text(encoding="utf8"))
        if prior["profile"] != profile or len(prior["records"]) != 200:
            raise ValueError("Expected the original 200-unit probe")
        seen = {row["source"]["file_sha256"] for row in prior["records"]}
        contexts, arms, shifts = HOLDOUT, ("v1", "grid", "grid_sine"), (-1200, 0, 1200)
    report = dict(profile=profile, device=str(codec.device), torch=str(torch.__version__),
                  numpy=np.__version__, baseline=sha256(args.baseline), groups={}, records=[])
    for suffix, midi in profile["layers_midi"].items():
        descriptors = {}
        for ctx, syllables in contexts.items():
            for label, syllable in enumerate(syllables):
                alias = f"- {syllable}{suffix}"
                entry = resolve_entry(inventory, alias)
                path = args.bank/entry["wav"]
                raw = load_audio(path, start=entry["start_sample"], stop=entry["end_sample"])
                pre = round(entry["preutterance_ms"]*SR/1000)
                source = dict(alias=alias, file_sha256=sha256(path), pre=pre, start=entry["start_sample"],
                              stop=entry["end_sample"], native=len(raw)-pre, consonant_ms=entry["consonant_ms"])
                if ctx in ("V", "k") and source != old[alias]:
                    raise ValueError(f"Changed baseline source: {alias}")
                if ctx != "V" and source["file_sha256"] in seen:
                    raise ValueError(f"Reused holdout recording: {alias}")
                reps, controls, errors = trace(codec, raw, pre, midi, arms=arms, shifts=shifts)
                for key, vec in reps.items():
                    descriptors.setdefault(key, {}).setdefault(ctx, []).append(vec)
                report["records"].append(dict(source=source, layer=suffix, ctx=ctx, label=label,
                                              controls=controls, shared_hz_mae_db=errors))
        report["groups"][suffix] = {k: templates(v) for k,v in descriptors.items()}
        print(suffix, len(report["records"]), flush=True)
    args.out.mkdir(parents=True)
    (args.out/"report.json").write_text(json.dumps(report, allow_nan=False, ensure_ascii=False),
                                        encoding="utf8")


if __name__ == "__main__":
    main()
