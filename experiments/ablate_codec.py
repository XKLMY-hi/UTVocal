"""Measure the paths carrying the original pitch in the frozen pilot."""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.check_pitch import track
from utvocal.inference import LocalCodec, load_audio


@torch.inference_mode()
def ablate(codec, audio):
    packet = codec.encode(audio)
    model = codec.model
    p = torch.from_numpy(packet.frames)[None]
    z = torch.from_numpy(packet.z)[None]
    controls = model.controls(p)
    sources = model.sources(p, torch.Generator().manual_seed(421))
    free, tone, noise = model.components(z, controls, *sources)

    def render(spec):
        return model.synthesize(spec * model.scale)[0, :len(audio)].numpy()

    full = render(free + tone + noise)
    ref = track(full)
    rms = np.linalg.norm(full)
    results = {}
    for name, reduced in [
        ("drop_pitch_source", render(free + noise)),
        ("drop_free", render(tone + noise)),
        ("drop_noise", render(free + tone)),
        ("zero_z", model.decode(torch.zeros_like(z), controls, *sources)[0, :len(audio)].numpy())
    ]:
        diff = 1200*np.log2(track(reduced) / ref)
        results[name] = dict(
            level_db=float(20*np.log10(max(np.linalg.norm(reduced)/rms, 1e-9))),
            change_db=float(20*np.log10(max(np.linalg.norm(reduced-full)/rms, 1e-9))),
            reference_frames=int(np.isfinite(ref).sum()),
            detected=int(np.isfinite(diff).sum()),
            retained=int((np.abs(diff) <= 50).sum()))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("sources", nargs="+", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    codec = LocalCodec(args.checkpoint)
    print(json.dumps({p.name: ablate(codec, load_audio(p)) for p in args.sources}, indent=2))
