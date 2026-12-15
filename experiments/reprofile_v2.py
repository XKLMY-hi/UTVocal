"""Freeze a plain model and change only its deterministic synthesis profile."""
import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from utvocal.provenance import sha256
from utvocal.v2 import EditableCodec, FORMAT, ModelConfig


def switch(checkpoint, dst, profile):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("format") != FORMAT:
        raise ValueError("Expected V2 inference weights")
    info = state["provenance"]
    if "ablation" in info:
        raise ValueError("Use the original checkpoint to compare settings")
    config = info["recipe"]["model"]
    before = config.get("synthesis", "plain")
    if before == profile:
        raise ValueError("Select a different synthesis profile")
    info["ablation"] = dict(parent=sha256(checkpoint), original=before, profile=profile)
    config["synthesis"] = profile
    model = EditableCodec(ModelConfig(**config))
    model.load_state_dict(state["model"], strict=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("xb") as stream:
        torch.save(state, stream)
    print("Frozen", state["step"], before, "->", profile, sha256(dst))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--profile", required=True, choices=("plain", "anchored"))
    args = parser.parse_args()
    switch(args.checkpoint, args.out, args.profile)
