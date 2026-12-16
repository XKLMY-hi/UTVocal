"""Commands for score-only inference without unit lookup at render time."""
import json
from pathlib import Path


COMMANDS = ("profile", "score-plan", "score-render", "joint-profile")
FORMAT = "utvocal.score_pitch.v1"


def add_grid(cmd):
    cmd.add_argument("--high-grid", choices=("point", "project", "joint"), default="point",
                     help="Optional high-note envelope projection on pitched V2 voices")


def add_techniques(cmd):
    cmd.add_argument("--techniques", type=Path, help="Score-linked spectral and texture curves")
    cmd.add_argument("--singer-prior", type=Path, help="Singer prior for belt and breathy spectral shifts")
    cmd.add_argument("--rough-model", type=Path, help="Shelf texture prior for the rough curve")


def add_texture(cmd):
    cmd.add_argument("--texture", choices=("noise", "zero", "balanced", "mean", "gaussian",
                                           "flow2", "flow4", "flow8"), default="noise")
    cmd.add_argument("--code-model", type=Path, help="Frozen predictor for mean, gaussian and flow textures")
    cmd.add_argument("--upper-model", type=Path, help="Predict upper harmonic power from the score controls")


def register(sub, add_peak_argument):
    from .joint import onset_import
    for name, help_text in zip(COMMANDS, (
        "Calibrate a private vowel profile from isolated Japanese vowels",
        "Predict a score-aligned absolute pitch curve without a voicebank",
        "Synthesize a Japanese score without target CV recordings (.json for metrics or .wav)",
        "Prepare the private five-vowel code for a joint model, from pitched CV, VCV or labeled WAVs",
    ), strict=True):
        cmd = sub.add_parser(name, help=help_text)
        if name in ("profile", "joint-profile"):
            cmd.add_argument("bank", type=Path)
            cmd.add_argument("--encoding")
            cmd.add_argument("--sample-index", type=Path)
            group = cmd.add_mutually_exclusive_group()
            group.add_argument("--note", help="Use prefix.map for this note, for example G4")
            group.add_argument("--suffix", default="", help="Exact layer suffix, for example _G4")
            group.add_argument("--register-suffix", action="append",
                               help="Repeat for separate pitched layers of the same voice and style")
            cmd.add_argument("--vowels", default="aiueo", help="Subset of aiueo to use for calibration")
            if name == "profile":
                cmd.add_argument("--method", choices=("warp", "additive", "scalar", "adaptive"), default="warp")
                cmd.add_argument("--singer-prior", type=Path, help="Trained gain table for scalar or adaptive calibration")
            else:
                cmd.add_argument("--field", type=Path, required=True)
        else:
            cmd.add_argument("score", type=Path)
            cmd.add_argument("--ust-encoding")
        cmd.add_argument("destination", type=Path)
        if name == "joint-profile":
            continue
        cmd.add_argument("--timing", type=Path, required=True)
        cmd.add_argument("--tuner", type=Path, required=True)
        if name == "score-plan":
            cmd.add_argument("--breath-model", type=Path, help="Suggest editable breaths. All flags start off")
        if name != "score-plan":
            model = cmd.add_mutually_exclusive_group(required=True)
            model.add_argument("--frame", type=Path, help="Frame predictor, requires --temporal")
            if name == "score-render":
                model.add_argument("--joint-model", type=Path, help="Refined joint predictor, requires --field")
                cmd.add_argument("--field", type=Path, help="Original vowel field of the joint predictor")
                cmd.add_argument("--anchor", choices=("none", "soft", "center", "mean50", "mean75", "mean100"),
                                 help="Optional envelope correction for the joint predictor")
            cmd.add_argument("--temporal", type=Path, required=name == "profile")
            cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        if name == "score-render":
            cmd.add_argument("--profile", type=Path)
            onset_import.add_arguments(cmd)
            cmd.add_argument("--pitch", type=Path, help="Edited absolute curve from score-plan")
            cmd.add_argument("--expressions", type=Path)
            cmd.add_argument("--effort-model", type=Path,
                             help="Optional calibrated spectral response to the effort curve on a joint voice")
            add_texture(cmd)
            cmd.add_argument("--checkpoint", type=Path, required=True)
            add_peak_argument(cmd)
            add_grid(cmd)
            add_techniques(cmd)


def settings(score, timing, tuner, timing_sha, tuner_sha):
    from . import acoustic
    from .articulation import from_score
    from .dsp import HOP, SR
    from .score import score_key
    notes = from_score(score)
    marks = timing.predict(notes)
    lead = max(0, -int(marks[0, 0]))
    pitch = tuner.predict(acoustic.units(notes), score.samples, lead)
    return dict(format=FORMAT, score_sha256=score_key(score), timing=timing_sha, tuner=tuner_sha,
                lead=lead, samples=score.samples, rate=SR, hop=HOP, cents_from_A4=pitch.tolist())


def landmarks(voice, score, state):
    from .articulation import from_score
    from .dsp import HOP, SR
    from .score import score_key
    notes = from_score(score)
    marks = voice.timing.predict(notes)
    lead = max(0, -int(marks[0, 0]))
    key = score_key(score)
    expected = dict(format=FORMAT, score_sha256=key, timing=voice.proof["timing"], tuner=voice.proof["tuner"],
                    lead=lead, samples=score.samples, rate=SR, hop=HOP)
    if not isinstance(state, dict) or any(state.get(k) != v for k, v in expected.items()):
        raise ValueError("Pitch curve and score, timing or tuner do not match")
    curve = state.get("cents_from_A4")
    if (not isinstance(curve, list) or len(curve) != (lead+score.samples+HOP-1)//HOP
            or any(type(x) not in (int, float) or not -6900 <= x <= 5800 for x in curve)):
        raise ValueError("Use a complete array of finite absolute cents relative to A4")
    return notes, marks, lead, key, curve


def with_settings(voice, score, state):
    from . import acoustic
    from .performance import Prediction, segments
    notes, marks, lead, key, curve = landmarks(voice, score, state)
    if "breaths" in state:
        raise ValueError("Breath flags require --joint-model")
    # External values bypass tuning altogether. The acoustic network sees only
    # the score, so a manual pitch edit is independent of the reference profile.
    plan = acoustic.design(notes, marks, score.samples, lead=lead, pitch=curve)
    spans, nuclei = segments(notes, marks)
    return Prediction(key, plan, voice.predict(plan), spans, nuclei)


def save_report(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def run(args, export_wave):
    from .articulation import Timing
    from .provenance import sha256
    from .score import read_ust
    from .tuning import Tuner
    dst = args.destination
    audio = dst.suffix.lower() == ".wav" and args.action == "score-render"
    if not audio and dst.suffix.lower() != ".json":
        raise ValueError("Use .json for profiles, pitch curves and reports, or .wav for score-render")
    if args.action not in ("profile", "joint-profile"):
        score = read_ust(args.score, args.ust_encoding)
    elif dst.resolve().is_relative_to(args.bank.resolve()):
        raise ValueError("Keep private profiles outside the bank")
    if args.action == "score-plan":
        timing = Timing.load(args.timing)
        state = settings(score, timing, Tuner.load(args.tuner),
                         sha256(args.timing), sha256(args.tuner))
        if args.breath_model:
            from .joint.render import suggestions
            state["breaths"] = suggestions(score, timing, args.breath_model)
        save_report(dst, state)
        print(len(state["cents_from_A4"]), "absolute pitch frames, lead", state["lead"], "samples")
        return
    if args.action == "joint-profile":
        from . import loose, voicebank
        from .joint.profile import collect
        report = (loose.read(args.bank, args.sample_index) if args.sample_index
                  else voicebank.scan(args.bank, args.encoding))
        profile, notes = collect(args.bank, report, args.field, note=args.note, suffix=args.suffix,
                                 layers=args.register_suffix, vowels=args.vowels)
        profile.save(dst)
        print("Private vowel grid counts (a i u e o)", profile.coverage, notes)
        return

    import time
    import numpy as np
    import torch
    from . import bank_timbre, code_texture, high_grid, loose, performance, registers, techniques, voicebank, vowel_profile
    from .dsp import SR
    from .expression import Expression
    from .runtime_v2 import V2Codec
    torch.set_num_threads(4)
    joint = args.action == "score-render" and args.joint_model is not None
    onsets = ()
    response = None
    if args.action == "score-render":
        from .joint import onset_import
        if args.effort_model:
            if not joint or not args.expressions:
                raise ValueError("--effort-model requires --joint-model and --expressions")
            from .joint.effort_curve import Response
            response = Response.load(args.effort_model)
        if not joint and (args.onset_profile or args.onset_strength is not None):
            raise ValueError("Consonant profiles require --joint-model")
        onsets = onset_import.load([args.onset_profile] if args.onset_profile else [], args.onset_strength)
    if joint:
        if not args.field or args.temporal:
            raise ValueError("Pair --joint-model only with --field")
        from .joint.render import Engine
        voice = Engine(args.joint_model, args.field, args.timing, args.tuner,
                       args.profile, args.anchor, device=args.device)
    else:
        if not args.temporal or getattr(args, "field", None) or getattr(args, "anchor", None):
            raise ValueError("Pair --frame with --temporal. --anchor and --field require --joint-model")
        voice = performance.PairedVoice(args.frame, args.temporal, args.timing, args.tuner, args.device)
    if args.action == "profile":
        report = (loose.read(args.bank, args.sample_index) if args.sample_index
                  else voicebank.scan(args.bank, args.encoding))
        from .singer_prior import SingerPrior
        if (args.method in ("scalar", "adaptive")) != (args.singer_prior is not None):
            raise ValueError("Use --singer-prior only and always with --method scalar or adaptive")
        prior = SingerPrior.load(args.singer_prior)[0] if args.singer_prior else None
        method = args.method
        if args.register_suffix:
            keys = args.register_suffix
            if len(keys) < 2 or len(set(keys)) != len(keys):
                raise ValueError("Specify two or more distinct --register-suffix values")
            groups = []
            for suffix in keys:
                refs, skipped = bank_timbre.collect(args.bank, report, suffix=suffix, vowels=args.vowels)
                if not refs:
                    raise ValueError(f"No stable vowels for {suffix!r}, details {skipped}")
                print(suffix, "measured MIDI", [round(v.midi, 2) for v in refs],
                      "vowels", "".join(v.vowel for v in refs), "skipped", skipped)
                groups.append(refs)
            layers = registers.Registers.fit(voice, groups, method=method, prior=prior)
            layers.save(dst)
            print("Private registers", layers.centers, "method", method,
                  "prior", sha256(args.singer_prior) if args.singer_prior else None)
            return
        refs, skipped = bank_timbre.collect(args.bank, report, note=args.note, suffix=args.suffix,
                                            vowels=args.vowels)
        if not refs:
            raise ValueError(f"No independent stable vowels, details {skipped}")
        if method == "adaptive":
            base = np.stack([vowel_profile.prototype(voice, v.midi, v.vowel) for v in refs])
            method, errors = vowel_profile.choose_method(refs, base, prior)
            print("Reference-only held-out MAE in dB", {k:round(float(np.mean(v)), 3) for k, v in errors.items()})
            profile = vowel_profile.Profile.from_pairs(voice.models, refs, base, method=method,
                                                        prior=prior if method == "scalar" else None)
        else:
            profile = vowel_profile.Profile.fit(voice, refs, method=method, prior=prior)
        profile.save(dst)
        print("Private reference set", "".join(v.vowel for v in refs), "skipped", skipped,
              "method", method, "prior", sha256(args.singer_prior) if args.singer_prior else None)
        return

    if not audio and args.peak_dbfs is not None:
        raise ValueError("Peak protection applies only to WAV exports")
    codec = V2Codec(args.checkpoint, args.device)
    texture = code_texture.load(codec, args.texture, args.code_model)
    upper = code_texture.Upper.load(codec, args.upper_model) if args.upper_model else None
    high_grid.configure(codec, args.high_grid)
    profile = registers.load(args.profile) if args.profile and not joint else None
    start = time.perf_counter()
    if args.pitch is None:
        p = voice.prepare(score)
    else:
        state = json.loads(args.pitch.read_text(encoding="utf-8-sig"))
        p = voice.prepare(score, state) if joint else with_settings(voice, score, state)
    if profile is not None:
        p = registers.adapt(profile, voice, p, score)
    if onsets:
        p = onsets[0].apply(p)
    expr = Expression.load(args.expressions, score, p.plan.lead) if args.expressions else None
    if response:
        p = response.apply(p, score, state if args.pitch else None, voice.timing, expr)
    effects = techniques.from_args(args, score, p.plan.lead)
    if args.device == "cuda":
        torch.cuda.synchronize(codec.device)
    ready = time.perf_counter()
    y = performance.synthesize(codec, p, kind=texture, expression=expr, techniques=effects, upper=upper)
    elapsed = time.perf_counter()-ready
    if audio:
        export_wave(dst, y, args.peak_dbfs)
    else:
        info = dict(score=p.score_sha256, models=voice.models, checkpoint=codec.checkpoint,
                    profile=sha256(args.profile) if args.profile else None,
                    pitch=sha256(args.pitch) if args.pitch else None, texture=args.texture,
                    code_model=getattr(texture, "fingerprint", None),
                    upper_model=upper.fingerprint if upper else None,
                    expressions=sha256(args.expressions) if args.expressions else None,
                    techniques=sha256(args.techniques) if args.techniques else None,
                    singer_prior=sha256(args.singer_prior) if args.singer_prior else None,
                    rough_model=sha256(args.rough_model) if args.rough_model else None,
                    device=args.device, samples=len(y), rate=SR, lead=p.plan.lead, high_grid=args.high_grid,
                    rms=float(np.sqrt(np.mean(y.astype(float)**2))), peak=float(np.max(abs(y))),
                    preparation_ms=(ready-start)*1000, render_ms=elapsed*1000)
        if joint:
            info.update(anchor=voice.anchor, timing=voice.proof["timing"], tuner=voice.proof["tuner"])
        if onsets:
            info["onset_profile"] = onsets[0].info
        if response:
            info["effort_model"] = response.fingerprint
        save_report(dst, info)
    print(f"{len(y)} samples at {SR} Hz, lead {p.plan.lead}, render {elapsed*1000:.1f} ms")
