"""Read-only inventory of classic UTAU WAV, oto.ini and prefix.map files."""
from collections import defaultdict
import math
from pathlib import Path, PureWindowsPath
import re

import soundfile as sf


class MissingAlias(ValueError):
    """A fallback may be tried for missing aliases, never for ambiguous ones."""


def resolve_entry(report, alias, note=None):
    """Try the mapped alias first, then the literal alias. Never guess a duplicate."""
    names = [alias]
    if note:
        if not re.fullmatch(r"[A-Ga-g][#b]?-?\d+", note):
            raise ValueError(f"Invalid note name: {note}")
        mapping = report["prefix_map"].get(note[0].upper() + note[1:])
        if mapping:
            names.insert(0, mapping["prefix"] + alias + mapping["suffix"])
    for name in names:
        entries = [e for e in report["entries"] if e["alias"] == name]
        if len(entries) > 1:
            raise ValueError(f"Ambiguous alias {name!r}, narrow the input directory")
        if entries:
            return entries[0]
    raise MissingAlias(f"Missing alias {alias!r}, check the scan diagnostics")


def _lines(path, encoding):
    data = path.read_bytes()
    declared = re.search(br"(?im)^#charset:[ \t]*([^\r\n]+)", data[:512])
    if data.startswith(b"\xef\xbb\xbf"):
        options = ["utf-8-sig"]
    elif declared:
        options = [declared[1].strip().decode("ascii")]
    else:
        options = [encoding] if encoding else ["utf-8", "cp932"]
    for name in options:
        try:
            return data.decode(name).splitlines(), name
        except UnicodeDecodeError:
            continue
    raise ValueError("Cannot decode text: " + ", ".join(options))


def _oto(line):
    file, sep, data = line.partition("=")
    file = file.strip()
    if not sep or not file or PureWindowsPath(file).anchor:
        raise ValueError("Expected relative WAV path and '='")
    fields = data.split(",")
    if any(part.strip() for part in fields[6:]):
        raise ValueError("Unexpected fields after overlap")
    alias = fields[0].strip() or PureWindowsPath(file).stem
    params = [float(s.strip() or 0) for s in fields[1:6]]
    if not all(math.isfinite(x) for x in params):
        raise ValueError("Nonfinite timing")
    params.extend([0.] * (5 - len(params)))
    return file.replace("\\", "/"), alias, params


def scan(root: Path, encoding=None, *, audio_only=False):
    """Inventory known WAVs. The loose-sample path must not read UTAU labels."""
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Expected a voicebank directory")
    warnings, entries, prefix, text_encodings = [], [], {}, {}
    audio, referenced = {}, set()

    def note(file, line, message):
        warnings.append(dict(file=file, line=line, message=message))

    def add(path, alias, times, source, line):
        key = path.relative_to(root).as_posix()
        props = audio[key]
        off, consonant, cut, pre, overlap = times
        end = off - cut if cut < 0 else props["duration_ms"] - cut
        if not 0 <= off < end <= props["duration_ms"] + 1e-6:
            raise ValueError("Invalid offset or cutoff")
        if min(pre, consonant) < 0 or max(pre, consonant, overlap) > end - off:
            note(source, line, "Check preutterance, consonant or overlap against usable duration")
        scale = props["sample_rate"] / 1000
        first, last = round(off * scale), round(end * scale)
        if first >= last:
            raise ValueError("Empty sample interval")
        entries.append(dict(wav=key, alias=alias, offset_ms=off, consonant_ms=consonant,
                            cutoff_ms=cut, preutterance_ms=pre, overlap_ms=overlap,
                            start_sample=first, end_sample=last, source=source, line=line))

    text_files = []
    # VCV banks can have dozens of aliases for a single recording. Resolve a
    # known path only once within this scan. Never cache across bank revisions.
    resolved = {}
    for path in sorted(root.rglob("*")):
        key = path.relative_to(root).as_posix()
        text_file = not audio_only and (path.name.lower() == "oto.ini" or key.lower() == "prefix.map")
        if not text_file and path.suffix.lower() != ".wav":
            continue
        if not path.is_file():
            continue
        target = path.resolve()
        if not target.is_relative_to(root):
            continue
        if text_file:
            text_files.append(path)
        else:
            resolved[path] = target
            try:
                info = sf.info(path)
                if info.frames <= 0:
                    raise ValueError("Empty WAV")
                audio[key] = dict(sample_rate=info.samplerate, channels=info.channels,
                                  samples=info.frames, duration_ms=1000*info.frames/info.samplerate)
            except (OSError, ValueError, sf.LibsndfileError) as err:
                note(key, 0, str(err))

    for path in text_files:
        source = path.relative_to(root).as_posix()
        try:
            lines, text_encodings[source] = _lines(path, encoding)
        except (LookupError, OSError, ValueError) as err:
            note(source, 0, str(err))
            continue
        for idx, line in enumerate(lines, 1):
            if not line.strip() or line.lstrip().startswith(("#", ";")):
                continue
            try:
                if source.lower() == "prefix.map":
                    pitch, before, after = line.split("\t")
                    if not re.fullmatch(r"[A-Ga-g][#b]?-?\d+", pitch):
                        raise ValueError("Invalid note name")
                    pitch = pitch[0].upper() + pitch[1:]
                    if pitch in prefix:
                        note(source, idx, "Duplicate note in prefix.map")
                    prefix[pitch] = dict(prefix=before, suffix=after)
                    continue
                file, alias, times = _oto(line)
                candidate = path.parent / file
                wav = resolved.get(candidate)
                if wav is None:
                    wav = candidate.resolve()
                if not wav.is_relative_to(root):
                    raise ValueError("Reference outside the voicebank")
                key = wav.relative_to(root).as_posix()
                if key not in audio:
                    raise ValueError("Missing or unreadable WAV: " + file)
                referenced.add(key)
                add(wav, alias, times, source, idx)
            except (OSError, ValueError) as err:
                note(source, idx, str(err))

    for key in sorted(audio.keys() - referenced):
        add(root/key, Path(key).stem, [0.] * 5, "filename", 0)
    aliases = defaultdict(list)
    for i, entry in enumerate(entries):
        aliases[entry["alias"]].append(i)
    duplicates = {k: v for k, v in aliases.items() if len(v) > 1}
    return dict(version=1, encodings=text_encodings, prefix_map=prefix, audio=audio,
                entries=entries, duplicate_aliases=duplicates, diagnostics=warnings)
