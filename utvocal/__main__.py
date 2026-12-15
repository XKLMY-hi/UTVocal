"""Local codec command line. Run python -m utvocal --help."""
import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description="UTVocal 48 kHz research codec")
    sub = parser.add_subparsers(dest="action", required=True)
    scan = sub.add_parser("scan", help="Inventory a classic voicebank or WAV folder")
    scan.add_argument("source", type=Path)
    scan.add_argument("destination", type=Path)
    scan.add_argument("--encoding", help="Fallback for unmarked text, e.g. cp932 or gb18030")
    for action in ("encode", "decode", "reconstruct"):
        cmd = sub.add_parser(action)
        cmd.add_argument("source", type=Path)
        cmd.add_argument("destination", type=Path)
        cmd.add_argument("--checkpoint", type=Path, required=True)
        cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        if action != "encode":
            cmd.add_argument("--seed", type=int, default=421)
        if action != "decode":
            cmd.add_argument("--alias", help="Read this oto alias from a voicebank directory")
            cmd.add_argument("--note", help="Apply prefix.map for this note, e.g. D4")
            cmd.add_argument("--encoding", help="Text encoding for unmarked voicebank files")
    args = parser.parse_args(argv)
    dst = args.destination
    if dst.exists():
        parser.error(f"Refusing to overwrite {dst}")
    if args.action == "scan":
        import json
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

    import soundfile as sf
    import torch
    from .dsp import SR
    from .inference import LocalCodec, Packet, load_audio

    torch.set_num_threads(4)
    if args.action == "decode":
        packet = Packet.load(args.source)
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
                                 stop=entry["end_sample"])
            print(entry["wav"], entry["alias"], entry["start_sample"], entry["end_sample"])
        else:
            if args.note or args.encoding or args.source.is_dir():
                parser.error("Use --alias to read from a voicebank directory")
            samples = load_audio(args.source)
    codec = LocalCodec(args.checkpoint, args.device)
    if args.action != "decode":
        packet = codec.encode(samples)
    if args.action == "encode":
        packet.save(dst)
    else:
        y = codec.decode(packet, args.seed)
        dst.parent.mkdir(parents=True, exist_ok=True)
        # Floating point preserves peaks in research exports without hard clipping.
        with dst.open("xb") as f:
            sf.write(f, y, SR, format="WAV", subtype="FLOAT")
    print(f"{dst} | {packet.samples} samples @ {SR} Hz | Z {packet.z.shape}")


if __name__ == "__main__":
    main()
