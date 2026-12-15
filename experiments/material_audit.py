"""Independent aperiodic and inharmonic reconstruction checks. Writes metrics only."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.signal import stft
import torch

from experiments.compare_codec import measure
from utvocal.analysis_v2 import ACTIVE, STRENGTH
from utvocal.dsp import HOP, SR
from utvocal.inference import LocalCodec, load_audio
from utvocal.pretrain.materials import generate
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.voicebank import scan


# External bank for local evaluation only. Never include it in the training store.
ANNE = "bae968dafeb462b19166282c4240ae6a4a0660e718b0be0aef869d6e7aeb9223"
AUTHORS = "UTAU アンネ・マティコート / project UTAO! / 橘王子（電花類。）"
FAMILIES = {"ｶﾞﾘｯ": "strike", "ｼｭﾎﾞｯ": "ignition", "ｼﾞｬﾗｯ": "shake", "ｼﾞｭｳｯ": "sizzle"}


@contextmanager
def open_bank(archive):
    if sha256(archive) != ANNE:
        raise ValueError("Expected the original project UTAO! アンネ・マティコート archive")
    with TemporaryDirectory() as temp, ZipFile(archive, metadata_encoding="cp932") as source:
        root = Path(temp).resolve()
        for info in source.infolist():
            parts = info.filename.split("/")
            if len(parts) != 3 or parts[1] not in FAMILIES:
                continue
            name = parts[2]
            if (name != "oto.ini" and not name.endswith(".wav")) or Path(name).name != name:
                continue
            dest = root/FAMILIES[parts[1]]/name
            if not dest.resolve().is_relative_to(root) or info.file_size > 16 << 20:
                raise ValueError("Invalid bank entry")
            dest.parent.mkdir(exist_ok=True)
            with dest.open("xb") as stream:
                stream.write(source.read(info))
        inventory = scan(root, "cp932")
        if inventory["diagnostics"] or len(inventory["audio"]) != 86 or len(inventory["entries"]) != 520:
            raise ValueError("Unexpected UTAU bank layout")
        yield root, inventory


def recordings(archive, *, resampler=None):
    with open_bank(archive) as (bank, inventory):
        aliases = Counter((r["wav"], r["start_sample"], r["end_sample"]) for r in inventory["entries"])
        if len(aliases) != 86:
            raise ValueError("Untested alias grouping")
        for (wav, start, stop), count in sorted(aliases.items()):
            path = bank/wav
            x = load_audio(path, start=start, stop=stop, resampler=resampler)
            yield dict(family=wav.split("/")[0], source=sha256(path), aliases=count), x


def fixtures():
    # Additional glass takes, different from the validation panel. Never use test families here.
    for index in range(100, 108):
        yield dict(family="glass", index=index), generate("glass", index)
    t = np.arange(SR)/SR
    for i, hz in enumerate((177, 245, 420, 614)):
        wave = sum(np.sin(2*np.pi*hz*r*t+.3*j)*np.exp(-(.8+j*.22)*t)/(j+1)**.6
                   for j, r in enumerate((1., 1.41, 2.13, 3.91, 6.18, 9.87)))
        yield dict(family="chime", index=i), np.pad(.7*wave/abs(wave).max(), SR//8).astype("float32")


def texture(x, y):
    if len(x) != len(y) or len(x) < 1024 or not np.isfinite(y).all():
        raise ValueError("Expected aligned finite signals")
    result = measure(x, y)
    pair = np.stack((x, y)).astype(float)
    # Independent 1 ms envelopes, no fitted lag correction.
    energy = np.add.reduceat(pair**2, np.arange(0, len(x), SR//1000), axis=1)
    total = energy.sum(1).clip(1e-15)
    cumulative = energy.cumsum(1)/total[:, None]
    for level in (.1, .5, .9):
        times = (cumulative >= level).argmax(1)
        result[f"t{round(100*level)}_error_ms"] = int(abs(np.diff(times)[0]))
    result["contour_l1"] = float(abs(np.sqrt(energy[0])-np.sqrt(energy[1])).sum()
                                  / max(1e-8, np.sqrt(energy[0]).sum()))
    result["gain_error_db"] = float(abs(10*np.log10(total[0]/total[1])))
    result["peak"] = float(abs(y).max())
    f, _, z = stft(pair, SR, nperseg=1024, noverlap=784)
    mag = abs(z)
    result["spectral_convergence"] = float(np.linalg.norm(mag[1]-mag[0])/np.linalg.norm(mag[0]))
    spectrum = np.sum(mag**2, axis=2)
    unit = spectrum/np.maximum(1e-16, spectrum.sum(1, keepdims=True))
    result["shape_tv"] = float(.5*abs(unit[0]-unit[1]).sum())
    result["centroid_error_hz"] = float(abs((unit[0]-unit[1])@f))
    active = (mag[0]**2).sum(0) > 1e-4*(mag[0]**2).sum(0).max()
    floor = np.maximum(1e-14, (mag**2).mean(1, keepdims=True)*1e-6)
    power = mag**2+floor
    flat = np.exp(np.log(power).mean(1))/power.mean(1)
    result["flatness_error"] = float(abs(flat[0]-flat[1])[active].mean())
    return result


def summarize(rows):
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["family"]].append(row)
        by_group["utau" if "aliases" in row else "analytic"].append(row)
    summary = {}
    for group, members in by_group.items():
        data = {"units":len(members), "systems":{}}
        for system in members[0]["systems"]:
            inputs = [row["systems"][system] for row in members]
            data["systems"][system] = {
                k:float(np.median([item[k] for item in inputs if item[k] is not None]))
                for k in inputs[0] if any(item[k] is not None for item in inputs)}
            data["systems"][system]["clipped_units"] = sum(item["peak"]>1 for item in inputs)
        data["active_fraction"] = float(np.mean([r["active_fraction"] for r in members]))
        data["strength"] = float(np.mean([r["strength"] for r in members]))
        summary[group] = data
    return summary


@torch.inference_mode()
def assess(row, x, codec, auto, base=None):
    # Never peak-normalize a reconstruction. The exact same input feeds all systems.
    packet = codec.encode(x)
    automatic = auto.encode(x)
    p, z = codec.tensors(packet)
    generator = torch.Generator(device=codec.device).manual_seed(421)
    noise = torch.randn((1, p.shape[1]*HOP), device=codec.device, generator=generator)
    model = codec.model
    # Fixed band-shaped white noise, using only the 12 measured band levels.
    spectrum = model.amplitude(p)*model.spectrum(noise)*np.sqrt(8/3)
    shaped = model.render(spectrum, p, torch.zeros_like(p[..., :1]))[0, :len(x)].cpu().numpy()
    outputs = {"material":codec.decode(packet), "auto":auto.decode(automatic),
               "muted":codec.decode(replace(packet, z=np.zeros_like(packet.z))), "noise":shaped}
    if base:
        outputs["v1"] = base.decode(base.encode(x))
    return dict(**row, samples=len(x), active_fraction=float(automatic.frames[:, ACTIVE].mean()),
                strength=float(automatic.frames[:, STRENGTH].mean()),
                systems={k:texture(x, y) for k, y in outputs.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--base", type=Path, help="Optional V1 baseline without a pitch head")
    parser.add_argument("--archive", type=Path, help="Optional local-only project UTAO! test bank")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output report")
    torch.set_num_threads(2)
    codec = V2Codec(args.checkpoint, args.device, mode="material")
    auto = V2Codec(args.checkpoint, args.device)
    base = LocalCodec(args.base, args.device) if args.base else None
    rows = [assess(row, wave, codec, auto, base) for row, wave in fixtures()]
    if args.archive:
        print(AUTHORS, flush=True)
        rows.extend(assess(row, wave, codec, auto, base)
                    for row, wave in recordings(args.archive, resampler=codec.resampler))
    info = dict(checkpoint=codec.checkpoint, step=codec.step, base=base.checkpoint if base else None,
                common_resampler=codec.resampler,
                device=args.device, torch=str(torch.__version__), numpy=np.__version__,
                credits=AUTHORS if args.archive else None, archive=ANNE if args.archive else None,
                summary=summarize(rows), cases=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(info, stream, ensure_ascii=False, indent=2, allow_nan=False)
    for k,r in info["summary"].items():
        print(k, r["units"], "spectral convergence",
              {m:round(v["spectral_convergence"], 4) for m,v in r["systems"].items()})
