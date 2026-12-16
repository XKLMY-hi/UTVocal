"""Local codec command line. Run python -m utvocal --help."""
import argparse
import json
import math
from pathlib import Path


def curve(path, scalar, parser):
    if path is None:
        return scalar
    values = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(values, list) or any(type(x) not in (int, float) for x in values):
        parser.error("Expected a JSON array of numbers")
    return values


def peak_dbfs(value):
    value = float(value)
    if not -120. <= value <= 0.:
        raise argparse.ArgumentTypeError("Expected a sample peak ceiling from -120 to 0 dBFS")
    return value


def export_wave(destination, audio, ceiling):
    """An optional single gain preserves dynamics across the entire export."""
    import numpy as np
    import soundfile as sf
    from .dsp import SR

    y = np.asarray(audio,dtype=np.float32)
    if y.ndim!=1 or not len(y) or not np.isfinite(y).all():
        raise ValueError("Expected finite mono samples for WAV export")
    before = float(np.max(abs(y)))
    gain = 1.
    if ceiling is not None:
        limit = 10**(peak_dbfs(ceiling)/20.)
        if before>limit:
            # Leave one float32 ULP so rounding to WAV cannot exceed the ceiling.
            gain = float(np.nextafter(np.float32(limit),np.float32(0.)))/before
            y = (y.astype(np.float64)*gain).astype(np.float32)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open("xb") as f:
        sf.write(f,y,SR,format="WAV",subtype="FLOAT")
    if ceiling is not None or before>1.:
        print(f"Sample peak {before:.6f} -> {float(np.max(abs(y))):.6f}, "
              f"export gain {20*math.log10(gain):.3f} dB")
    return gain


def add_peak_argument(cmd):
    cmd.add_argument("--peak-dbfs",type=peak_dbfs,
                     help="Attenuate the whole export only if needed to cap the sample peak")


def score_command(args, parser):
    import time
    from .completion import describe
    from .dsp import SR
    from .score import layout, pitch_plan, read_ust
    from .voicebank import scan

    dst = args.destination
    expected = ".wav" if args.action == "render" else ".json"
    if (dst.suffix.lower()!=expected or
            (hasattr(args, "bank") and dst.resolve().is_relative_to(args.bank.resolve()))):
        parser.error(f"Write a {expected} file outside the voicebank")
    score = read_ust(args.score, args.ust_encoding)
    if args.action == "attacks":
        from .articulation import Timing
        from .provenance import sha256
        landmarks = Timing.load(args.model).preview(score)
        landmarks["model_sha256"] = sha256(args.model)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("x", encoding="utf8") as stream:
            json.dump(landmarks, stream, indent=2, allow_nan=False)
        print(len(landmarks["notes"]), "attacks, sample indices relative to score zero")
        return
    if args.action in ("expressions", "techniques"):
        if args.action == "expressions":
            from .expression import template
        else:
            from .techniques import template
        dst.parent.mkdir(parents=True,exist_ok=True)
        with dst.open("x",encoding="utf8") as stream:
            json.dump(template(score),stream,indent=2,allow_nan=False)
        print("Saved empty curves, times in milliseconds relative to score zero")
        return
    tuner = None
    if args.tuner:
        from .tuning import Tuner
        tuner = Tuner.load(args.tuner)
    if args.action == "plan":
        if args.sample_index:
            from .loose import read
            report = read(args.bank,args.sample_index)
            if tuner and report["material"]:
                raise ValueError("Unpitched materials cannot use a pitch predictor")
        else:
            report = scan(args.bank,args.encoding)
        units = layout(score, report, complete_cv=args.complete_cv)
        for message in describe(units):
            print(message)
        lead = max(0, -units[0].start)
        if args.unit_modes:
            from .unit_modes import Modes
            modes = Modes.read(args.bank,report,args.unit_modes)
            pitch = modes.pitch(units,score.samples,lead,flat=args.flat,tuner=tuner)
        else:
            pitch = (pitch_plan(units, score.samples, lead, flat=args.flat) if tuner is None
                     else tuner.predict(units, score.samples, lead))
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("x", encoding="utf8") as f:
            json.dump(pitch.tolist(), f, allow_nan=False)
        print(f"{len(pitch)} frames, absolute cents relative to A4, lead {lead} samples")
        return

    import torch
    from .inference import open_codec
    from .phrase import PhraseRenderer

    torch.set_num_threads(4)
    codec = open_codec(args.checkpoint,args.device,pitch_head=args.pitch_head,mode=args.mode,
                       retune_upper=args.retune_upper)
    if args.recover_motion:
        from .joint import recovery
        if args.high_grid != "point":
            raise ValueError("Use --recover-motion only with the standard harmonic grid")
        recovery.enable(codec)
    if args.high_grid != "point":
        from .high_grid import configure
        configure(codec, args.high_grid)
    if args.mode == "material" and (args.pitch or tuner):
        parser.error("Unpitched materials cannot use pitch curves or a pitch predictor.")
    if args.unit_modes:
        from .runtime_v2 import V2Codec
        from .unit_modes import Renderer
        material = V2Codec(args.checkpoint,args.device,mode="material")
        renderer = Renderer(args.bank,codec,material,args.unit_modes,args.cache,encoding=args.encoding)
    else:
        renderer = PhraseRenderer(args.bank,codec,args.cache,encoding=args.encoding,sample_index=args.sample_index)
    phrase = renderer.prepare(score, flat=args.flat, tuner=tuner, complete_cv=args.complete_cv)
    for message in describe(phrase.units):
        print(message)
    pitch = curve(args.pitch, None, parser)
    expression = None
    if args.expressions:
        from .expression import Expression
        expression = Expression.load(args.expressions,score,phrase.lead)
    from .techniques import from_args
    effects = from_args(args,score,phrase.lead)
    if args.device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    audio = renderer.render(phrase,pitch,expression=expression,techniques=effects,
                            material_effects=args.material_effects)
    elapsed = 1000*(time.perf_counter()-start)
    export_wave(dst,audio,args.peak_dbfs)
    print(f"{dst} | {phrase.samples} samples @ {SR} Hz | lead {phrase.lead} | "
          f"{len(phrase.units)} notes | {renderer.cache_hits} cached units | render {elapsed:.1f} ms")


def main(argv=None):
    from . import score_commands
    from .joint import options, onset_import
    parser = argparse.ArgumentParser(description="UTVocal 48 kHz research codec")
    sub = parser.add_subparsers(dest="action", required=True)
    score_commands.register(sub, add_peak_argument)
    options.register(sub.choices)
    options.register_pitch(sub)
    onset_import.register(sub)
    scan = sub.add_parser("scan", help="Inventory a classic voicebank or WAV folder")
    scan.add_argument("source", type=Path)
    scan.add_argument("destination", type=Path)
    scan.add_argument("--encoding", help="Fallback for unmarked text, e.g. cp932 or gb18030")
    modes = sub.add_parser("unit-modes", help="Suggest pitched or unpitched rendering per voicebank interval")
    modes.add_argument("source",type=Path)
    modes.add_argument("destination",type=Path)
    modes.add_argument("--encoding",help="Voicebank text encoding")
    loose = sub.add_parser("loose",help="Estimate one alias and timing per WAV, ignoring bank settings")
    loose.add_argument("source",type=Path)
    loose.add_argument("destination",type=Path)
    loose.add_argument("--japanese",action="store_true",help="Map familiar CV filenames to hiragana")
    loose.add_argument("--material",action="store_true",help="Preserve the attack without estimating F0")
    expr = sub.add_parser("expressions",help="Export a blank score-linked expression template")
    expr.add_argument("score",type=Path)
    expr.add_argument("destination",type=Path)
    expr.add_argument("--ust-encoding")
    effect = sub.add_parser("techniques", help="Export a blank score-linked technique template")
    effect.add_argument("score", type=Path)
    effect.add_argument("destination", type=Path)
    effect.add_argument("--ust-encoding")
    attacks = sub.add_parser("attacks", help="Predict first onset and nucleus times from a Japanese UST")
    attacks.add_argument("model", type=Path)
    attacks.add_argument("score", type=Path)
    attacks.add_argument("destination", type=Path)
    attacks.add_argument("--ust-encoding")
    for action in ("plan", "render"):
        cmd = sub.add_parser(action, help="Prepare pitch JSON or sing a single-track UST phrase")
        cmd.add_argument("bank", type=Path)
        cmd.add_argument("score", type=Path)
        cmd.add_argument("destination", type=Path)
        cmd.add_argument("--encoding", help="Voicebank text encoding")
        inputs = cmd.add_mutually_exclusive_group()
        inputs.add_argument("--sample-index",type=Path,help="Use an editable loose WAV index instead of oto.ini")
        inputs.add_argument("--unit-modes",type=Path,help="Use an editable pitched/material interval table")
        cmd.add_argument("--complete-cv", action="store_true",
                         help="Fill missing Japanese CVs using known attacks and vowels on the same layer")
        cmd.add_argument("--ust-encoding", help="UST text encoding")
        tuning = cmd.add_mutually_exclusive_group()
        tuning.add_argument("--flat", action="store_true", help="Disable rule-based transitions and vibrato")
        tuning.add_argument("--tuner", type=Path, help="Optional score-to-pitch model JSON, before manual edits")
        if action == "render":
            add_peak_argument(cmd)
            score_commands.add_grid(cmd)
            score_commands.add_techniques(cmd)
            tuning.add_argument("--pitch", type=Path, help="Edited absolute pitch array from plan")
            cmd.add_argument("--cache", type=Path, help="Private feature cache outside the voicebank")
            cmd.add_argument("--expressions",type=Path,help="Five optional expression curves for this score")
            cmd.add_argument("--material-effects", action="store_true",
                             help="Opt into non-periodic interpretations of all five curves in material mode")
            cmd.add_argument("--retune-upper",action="store_true",help="V2 pitched voices, also move high harmonics")
            cmd.add_argument("--recover-motion",action="store_true",
                             help="Compensate smoothing of recorded V2.1 vowel trajectories in auto mode")
            cmd.add_argument("--checkpoint", type=Path, required=True)
            cmd.add_argument("--pitch-head", type=Path, help="Required for V1 only")
            cmd.add_argument("--mode", choices=("auto", "mixed", "material"), default="auto",
                             help="V2 mixed for noisy pitched voices, material for unpitched sounds")
            cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    for action in ("encode", "decode", "reconstruct"):
        cmd = sub.add_parser(action)
        cmd.add_argument("source", type=Path)
        cmd.add_argument("destination", type=Path)
        cmd.add_argument("--checkpoint", type=Path, required=True)
        cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        if action != "encode":
            add_peak_argument(cmd)
            cmd.add_argument("--seed", type=int, default=421)
            cmd.add_argument("--pitch-head", type=Path, help="Optional trained voiced-band decoder")
            shifts = cmd.add_mutually_exclusive_group()
            shifts.add_argument("--shift-cents", type=float, default=0.)
            shifts.add_argument("--curve", type=Path, help="JSON array of cents offsets at 200 Hz")
            gain = cmd.add_mutually_exclusive_group()
            gain.add_argument("--gain-db", type=float, default=0., help="Output gain in dB")
            gain.add_argument("--gain-curve", type=Path, help="JSON array of dB gains at 200 Hz")
        if action != "decode":
            cmd.add_argument("--retune-upper",action="store_true",help="V2 pitched voices, also move high harmonics")
            cmd.add_argument("--mode", choices=("auto", "mixed", "material"), default="auto",
                             help="V2 mixed for noisy pitched voices, material for unpitched sounds")
            cmd.add_argument("--alias", help="Read this oto alias from a voicebank directory")
            cmd.add_argument("--note", help="Apply prefix.map for this note, e.g. D4")
            cmd.add_argument("--encoding", help="Text encoding for unmarked voicebank files")
    args = parser.parse_args(argv)
    dst = args.destination
    if dst.exists():
        parser.error(f"Refusing to overwrite {dst}")
    if args.action == "unit-modes":
        from .unit_modes import save
        try:
            rows = save(args.source,dst,encoding=args.encoding)
        except (ValueError,OSError) as error:
            parser.error(str(error))
        print(len(rows),"intervals,",sum(r["mode"]=="pitched" for r in rows),"pitched,",
              sum(r["review"] for r in rows),"to review")
        return
    if args.action == "render" and args.unit_modes and (args.mode=="material" or args.pitch_head):
        parser.error("Per-unit pitch selection requires a pitched V2 decoder.")
    if args.action in score_commands.COMMANDS or args.action in ("pitch-profile","onset-profile"):
        try:
            if args.action == "onset-profile":
                return onset_import.run(args)
            if options.run(args):
                return
            return score_commands.run(args, export_wave)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    if args.action in ("plan","render","expressions","attacks","techniques"):
        try:
            return score_command(args, parser)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    if args.action=="loose":
        from .loose import save
        try:
            index = save(args.source,dst,japanese=args.japanese,material=args.material)
        except (ValueError,OSError) as error:
            parser.error(str(error))
        review = sum(bool(row["flags"]) for row in index["clips"])
        print(f"{len(index['clips'])} clips, {review} flagged for review, "
              f"{len(index['diagnostics'])} diagnostics -> {dst}")
        return
    if args.action == "scan":
        from .voicebank import scan as inventory
        if dst.suffix.lower() != ".json" or dst.resolve().is_relative_to(args.source.resolve()):
            parser.error("Write a .json report outside the source directory")
        report = inventory(args.source, args.encoding)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
        print(f"{len(report['audio'])} WAV, {len(report['entries'])} entries, "
              f"{len(report['diagnostics'])} diagnostics -> {dst}")
        return
    suffix = ".npz" if args.action == "encode" else ".wav"
    if dst.suffix.lower() != suffix:
        parser.error(f"Destination must end in {suffix}")

    import torch
    from .dsp import SR
    from .inference import load_audio, open_codec

    torch.set_num_threads(4)
    codec = open_codec(args.checkpoint, args.device, pitch_head=getattr(args, "pitch_head", None),
                       mode=getattr(args,"mode","auto"),retune_upper=getattr(args,"retune_upper",False))
    if args.action == "decode":
        packet = codec.packet_type.load(args.source)
    else:
        if args.alias is not None:
            from .voicebank import resolve_entry, scan
            if dst.resolve().is_relative_to(args.source.resolve()):
                parser.error("Write the result outside the voicebank")
            try:
                entry = resolve_entry(scan(args.source, args.encoding), args.alias, args.note)
            except ValueError as exc:
                parser.error(str(exc))
            samples = load_audio(args.source / entry["wav"], start=entry["start_sample"],
                                 stop=entry["end_sample"], resampler=codec.resampler)
            print(entry["wav"], entry["alias"], entry["start_sample"], entry["end_sample"])
        else:
            if args.note or args.encoding or args.source.is_dir():
                parser.error("Use --alias to read from a voicebank directory")
            samples = load_audio(args.source, resampler=codec.resampler)
    if args.action != "decode":
        packet = codec.encode(samples)
    if args.action == "encode":
        packet.save(dst)
    else:
        shift = curve(args.curve, args.shift_cents, parser)
        gain = curve(args.gain_curve, args.gain_db, parser)
        y = codec.decode(packet, args.seed, shift_cents=shift, gain_db=gain)
        export_wave(dst,y,args.peak_dbfs)
    print(f"{dst} | {packet.samples} samples @ {SR} Hz | Z {packet.z.shape}")


if __name__ == "__main__":
    main()
