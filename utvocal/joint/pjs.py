"""Read the 100 PJS v1.1 songs and UtaUtaUtau's manual v2 labels.

The independent score clock comes from MIDI. MusicXML pitch, tempo,
lyrics and ticks are checked as a second source. No lead-in, rests or
note boundaries are ever estimated from the recording or manual labels.
"""
import hashlib
import io
import xml.etree.ElementTree as ET
import zipfile

from ..dsp import SR
from ..provenance import sha256
from .recordings import Note, Recording, decode, htk, partition


NAME = "PJS_corpus_ver1.1"
SHA = "683c00253ee35a62d50de0375bb9d8e003a74338d4ce3495ac3f7ad096abc1ca"
COMMIT = "022d09bffeda9ca122d59a9e5ebfcedd98f5709a"
LABELS = "26ae51878467e444049b690dbd41181a10fb48d2152efe18f168ff60f909ea80"
CREDIT = dict(title="PJS: Phoneme-balanced Japanese Singing-voice corpus v1.1",
              author="Junya Koguchi and Shinnosuke Takamichi (2020)",
              source="https://sites.google.com/site/shinnosuketakamichi/research-topics/pjs_corpus",
              tags="PJS Manual Labels v2 by UtaUtaUtau",
              labels="https://github.com/UtaUtaUtau/pjs-manual-labels/tree/"+COMMIT,
              license="CC-BY-SA-4.0", license_url="https://creativecommons.org/licenses/by-sa/4.0/")
KEYS = tuple(f"pjs{i:03d}" for i in range(1, 101))
# Every endpoint of the 24 pairs sharing an eight-note relative melody/rhythm
# (prepare_pitch.overlap on the 100 MIDI files) stays in training, plus pjs055 which matches NIT train song 054.
# This rule
# uses symbolic events only and is fixed before fitting or examining targets.
RELATED = frozenset(f"pjs{i:03d}" for i in (18, 19, 45, 48, 51, 52, 55, 69, 73, 74, 77, 79, 84, 96, 100))
SPLIT = partition(sorted(set(KEYS)-RELATED), 15, 15) | dict.fromkeys(RELATED, "train")


def byte(stream):
    raw = stream.read(1)
    if not raw:
        raise ValueError("Truncated MIDI event")
    return raw[0]


def varlen(stream):
    result = 0
    for _ in range(4):
        value = byte(stream)
        result = result*128+(value & 127)
        if value < 128:
            return result
    raise ValueError("Malformed MIDI time or length")


def sequence(raw):
    """Read only the metrical, format-1 MIDI event subset in PJS v1.1."""
    stream = io.BytesIO(raw)
    header = stream.read(14)
    if header[:10] != bytes.fromhex("4d546864000000060001") or len(header) != 14:
        raise ValueError("Unexpected MIDI format")
    tracks = int.from_bytes(header[10:12], "big")
    resolution = int.from_bytes(header[12:14], "big")
    clock, result = [], []
    if tracks not in (2, 3) or resolution != 960:
        raise ValueError("Unexpected track count or clock")
    for i in range(tracks):
        if stream.read(4) != b"MTrk":
            raise ValueError("Missing MIDI track")
        size = int.from_bytes(stream.read(4), "big")
        piece = io.BytesIO(stream.read(size))
        status, tick, ons, rows = None, 0, {}, []
        while piece.tell() < size:
            tick += varlen(piece)
            x = byte(piece)
            if x == 255:
                typ = byte(piece)
                length = varlen(piece)
                value = piece.read(length)
                if len(value) != length:
                    raise ValueError("Truncated MIDI metadata")
                if typ == 81:
                    clock.append((tick, int.from_bytes(value, "big")))
                status = None
                continue
            if x >= 128:
                status = x
                x = byte(piece)
            if status is None or not 128 <= status < 240:
                raise ValueError("Invalid MIDI event")
            cat = status >> 4
            y = byte(piece) if cat not in (12, 13) else None
            key = (status%16, x)
            if cat == 9 and y:
                ons.setdefault(key, []).append(tick)
            elif cat in (8, 9):
                if key not in ons:
                    raise ValueError("MIDI note-off without onset")
                rows.append((ons[key].pop(0), tick, x))
                if not ons[key]:
                    del ons[key]
        if ons or piece.tell() != size:
            raise ValueError("Invalid MIDI duration")
        result.append(sorted(rows))
    if stream.read(1):
        raise ValueError("Trailing MIDI data")
    return clock, result


def score_notes(raw):
    root = ET.fromstring(raw)
    value = int(root.findtext(".//divisions"))
    tempo = float(root.find(".//sound").get("tempo"))
    notes, lyrics = [], []
    pos = 0
    for e in root.findall(".//note"):
        units = 960*int(e.findtext("duration"))
        if units%value:
            raise ValueError("Fractional tick")
        end = pos+units//value
        if e.find("pitch") is not None:
            midi = (int(e.findtext("pitch/octave"))+1)*12
            midi += (0, 2, 4, 5, 7, 9, 11)["CDEFGAB".index(e.findtext("pitch/step"))]
            midi += int(e.findtext("pitch/alter", "0"))
            if e.find("lyric") is None:
                if not notes or notes[-1][1:] != (pos, midi):
                    raise ValueError("Tie without a predecessor")
                notes[-1] = (notes[-1][0], end, midi)
            else:
                lyrics.append(e.findtext("lyric/text"))
                notes.append((pos, end, midi))
        pos = end
    return tempo, notes, lyrics


def score(key, midi, musicxml):
    clock, tracks = sequence(midi)
    if (len(clock) != 1 or clock[0][0] != 0 or not 100000 <= clock[0][1] <= 3000000
            or not tracks[1] or any(r for i, r in enumerate(tracks) if i != 1)):
        raise ValueError("Unexpected tracks or tempo changes")
    tempo, xml, lyrics = score_notes(musicxml)
    notes, edits = [], []
    for event in tracks[1]:
        start, end, pitch = event
        if notes and start < notes[-1][1]:
            a, b, p = notes[-1]
            if key == "pjs033" and notes[-1] == event:
                edits.append("duplicate")
                continue
            if key == "pjs038" and p == pitch and b == end and a < start:
                notes[-1] = (a, start, p)
                edits.append("overlap")
            else:
                raise ValueError("Unrecognized polyphony")
        notes.append(event)
    delta = notes[0][0]-xml[0][0]
    alternate = [(a+delta, b+delta, p) for a, b, p in xml]
    scale = clock[0][1]*SR/(960*1_000_000)
    spans = tuple(Note(round(a*scale), round(b*scale), p) for a, b, p in notes)
    pitches = [n[2] for n in notes] == [n[2] for n in alternate]
    diagnostics = dict(tempo_us=clock[0][1], xml_tempo=tempo, xml_offset_ticks=delta,
                       xml_equal=notes == alternate, xml_pitches=pitches, corrections=edits,
                       xml_onsets=pitches and [a for a, _, _ in notes] == [a for a, _, _ in alternate])
    return spans, tuple(lyrics) if pitches else None, diagnostics


def verified(folder):
    official = folder/(NAME+".zip")
    labels = folder/("manual-"+COMMIT+".zip")
    if (official.stat().st_size != 275179158 or sha256(official) != SHA or sha256(labels) != LABELS):
        raise ValueError("Need PJS v1.1 and the pinned manual v2 labels")
    return official, labels


def load(folder):
    release, manual = verified(folder)
    with zipfile.ZipFile(release) as original, zipfile.ZipFile(manual) as tags:
        for k in KEYS:
            root = f"{NAME}/{k}/{k}"
            notes, _, diagnostic = score(k, original.read(root+".mid"), original.read(root+".musicxml"))
            raw = original.read(root+"_song.wav")
            audio = decode(raw, SR, "PCM_24")
            lines = tags.read(f"pjs-manual-labels-{COMMIT}/v2/{k}.lab").decode("utf-8-sig").splitlines()
            phones = htk(lines)
            row = Recording("pjs", k, k, SPLIT[k], hashlib.sha256(raw).hexdigest(), SR, audio, phones,
                            notes, "written", diagnostic)
            row.check()
            yield row
