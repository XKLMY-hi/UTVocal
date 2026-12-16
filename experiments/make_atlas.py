"""Export isolated vowel predictions from a trained score model, without using a voicebank."""

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from utvocal.joint.scaling import Atlas
from utvocal.performance import PairedVoice
from utvocal.provenance import sha256


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("frame", "temporal", "timing", "tuner", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or a.out.suffix.lower() != ".json":
        p.error("Use a fresh output file")
    torch.set_num_threads(1)
    voice = PairedVoice(a.frame, a.temporal, a.timing, a.tuner)
    table = Atlas.from_voice(voice)
    table.save(a.out)
    print(table.shapes.shape, sha256(a.out))
