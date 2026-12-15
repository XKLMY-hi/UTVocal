"""Create a private local 48 kHz test set. Never redistributes a corpus."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import soundfile as sf

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utvocal.provenance import sha256

SR = 48000
RESEARCH = "https://sython.org/Corpus/OJaMa-Song/"
EXPECTED = "311a4dac59e034eafc4b0be2b81ebec8a50268735ee6018db3ca3f4366661a51"


def synthetic():
    """A short probe containing noise attacks, band-limited saws and metal-like tails."""
    rng = np.random.default_rng(2026)
    t = np.arange(SR // 2) / SR
    edge = np.minimum(1, (0.5 - t) / 0.025)
    for f in (261.63, 329.63, 392, 293.66):
        tone = sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 33))
        note = tone * np.clip((t - 0.04) / 0.03, 0, 1) * np.exp(-2*t)
        hiss = np.diff(rng.normal(size=len(t)+1)) * 0.14 * np.exp(-40*t)
        bell = sum(np.sin(2*np.pi*f*r*t) for r in (2.61, 4.08, 7.13))
        yield (note + hiss + 0.25 * bell * np.exp(-12*t)) * edge


def write_clip(folder, name, x, **info):
    if x.ndim != 1 or not np.isfinite(x).all() or np.max(np.abs(x)) < 1e-6:
        raise ValueError(f"Bad source: {name}")
    y = x * (0.66 / np.max(np.abs(x)))
    path = folder / f"{name}.wav"
    sf.write(path, y, SR, subtype="PCM_24")
    return dict(file=path.name, samples=len(y), sha256=sha256(path), **info)


def prepare(folder, archive=None, multi=False):
    if multi and not archive:
        raise ValueError("--multi requires --archive")
    folder.mkdir(parents=True, exist_ok=True)
    clips, inventory = [], []
    if archive:
        if sha256(archive) != EXPECTED:
            raise ValueError("Not the verified OJaMa-Song take1 archive. Check source and version.")
        with zipfile.ZipFile(archive) as corpus:
            for member in sorted(corpus.namelist()):
                if not member.endswith(".wav"):
                    continue
                # Read by member, never extract arbitrary archive paths.
                data = corpus.read(member)
                with sf.SoundFile(io.BytesIO(data)) as audio:
                    if audio.samplerate != SR or audio.subtype != "PCM_24":
                        raise ValueError(member)
                    inventory.append(dict(member=member, frames=len(audio), channels=audio.channels,
                                          sha256=hashlib.sha256(data).hexdigest()))
                    split = {"take1/sakurasakura.wav": "train",
                             "take1/harugakita.wav": "holdout"}.get(member)
                    if not split:
                        if not multi:
                            continue
                        split = "blind" if member == "take1/hato.wav" else "extra"
                    x = audio.read(dtype="float32", always_2d=True).mean(1)
                # Select the first five seconds of singing, keeping the consonant onset.
                level = np.sqrt(np.mean(x[:len(x)//480*480].reshape(-1, 480)**2, axis=1))
                start = max(0, int(np.argmax(level > level.max()*0.10))*480 - 4800)
                clip = x[start:start+5*SR]
                if len(clip) != 5*SR:
                    raise ValueError(f"Short audio: {member}")
                name = Path(member).stem if split == "extra" else f"vocal_{split}"
                clips.append(write_clip(folder, name, clip, role=split, source=member,
                                        start=start, family="ojama", scope="local-research"))
        if len(inventory) != 27:
            raise ValueError("Incomplete take1")
    clips.append(write_clip(folder, "synth", np.concatenate(list(synthetic())), role="train",
                            source="procedural-v1", family="synthetic", scope="generated"))
    manifest = dict(sample_rate=SR, clips=clips, inventory=inventory)
    if archive:
        manifest.update(source=RESEARCH, archive_sha256=EXPECTED,
                        attribution="Sython, OJaMa-Song, 2019. Local research only. Do not redistribute.")
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(len(inventory), "recordings,", sum(r["frames"] for r in inventory)/SR, "seconds")
    print(json.dumps(clips, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Official take1.zip. Omit for synthetic only.")
    parser.add_argument("--multi", action="store_true", help="25 train songs, one validation and one blind")
    parser.add_argument("--out", type=Path, default=Path("data/phase0"))
    args = parser.parse_args()
    prepare(args.out, args.archive, args.multi)
