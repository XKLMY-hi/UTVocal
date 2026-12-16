"""Compare Japanese banks on the same Sora performance without saving profiles.

By default use the exported pair. For an end-of-training comparison, supply
the matching final wave checkpoint. Neither operation updates the export.
"""
import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from utvocal import bank_timbre, score, voicebank
from utvocal.__main__ import export_wave
from utvocal.dsp import SR
from utvocal.joint.profile import Profile
from utvocal.svs import runtime, storage, training


def references(bank, layers, *, isolated_only=False):
    """Prefer isolated vowels. Only fill holes with same-vowel VCV segments."""
    if not layers or len(set(layers)) != len(layers):
        raise ValueError("Choose distinct register suffixes")
    index = voicebank.scan(bank)
    refs = {}
    gaps = []
    for suffix in layers:
        isolated, missing = bank_timbre.collect(bank, index, suffix=suffix)
        for ref in isolated:
            refs.setdefault(ref.source, ref)
        for vowel, kana in zip("aiueo", bank_timbre.KANA, strict=True):
            if vowel in missing:
                gaps.append((vowel, vowel + " " + kana + suffix))
    # An isolated reference in another register takes priority over any
    # supplemental segment of the same recording. Never count a WAV twice.
    if not isolated_only:
        for vowel, alias in gaps:
            try:
                entry = voicebank.resolve_entry(index, alias)
            except voicebank.MissingAlias:
                continue
            ref = bank_timbre.read_entry(bank, entry, vowel)
            if ref is not None and ref.source not in refs:
                refs[ref.source] = ref
                print("VCV support:", alias)
    return tuple(refs.values())


def last_wave(engine, path):
    """Select the final EMA explicitly, even if another step won validation."""
    state = training.read_state(path)
    training.verify_checkpoint(state)
    proof = state["proof"]
    meta = engine.metadata
    if (proof["stage"] != "wave" or state["step"] != proof["recipe"]["wave"]["steps"]
            or state["pending"] or state["history"][-1]["step"] != state["step"]
            or storage.digest(proof["code"]) != meta["selection"]["wave"]["code"]
            or any(proof[k] != meta[k] for k in ("recipe", "source", "data", "partition"))):
        raise ValueError("Expected a completed wave checkpoint matching this export")
    weights = state["networks"]["average"]
    if any(not torch.isfinite(w).all() for w in weights.values()):
        raise ValueError("Nonfinite final wave EMA")
    engine.wave.load_state_dict(weights, strict=True)
    return state["step"]


@torch.inference_mode()
def render(model, bank=None, *, layers=("",), isolated_only=False, checkpoint=None, device="cpu"):
    engine = runtime.Engine(model, device=device)
    step = last_wave(engine, checkpoint) if checkpoint else engine.metadata["selection"]["wave"]["selected"]
    print("Wave EMA step:", step)
    sheet = score.read_ust(training.ROOT / "examples/sora.ust")
    plan = engine.preview(sheet)
    if bank is not None:
        refs = references(bank, layers, isolated_only=isolated_only)
        profile = Profile.fit(engine.projection.field, engine.proof["field"], refs)
        print("Coverage a i u e o:", *profile.coverage)
        if not all(profile.coverage):
            print("Warning: incomplete vowel coverage may affect pronunciation")
        engine.set_profile(profile)
        if plan != engine.preview(sheet):
            raise ValueError("Changing the voice altered the score preview")
    y = engine.synthesize(engine.prepare(sheet, plan), seed=421)
    if y.shape != (5 * SR,) or not np.isfinite(y).all():
        raise ValueError("Expected five seconds of finite audio")
    rms = np.sqrt(np.mean(y.astype(float)**2))
    if rms <= 1.e-5:
        raise ValueError("Empty preview")
    return y * min(.085 / rms, .87 / np.max(np.abs(y)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--bank", type=Path, help="Omit to hear the mean voice")
    p.add_argument("--suffix", action="append", help="Repeat for multiple registers")
    p.add_argument("--isolated-only", action="store_true", help="Disable same-vowel VCV support")
    p.add_argument("--last-wave", type=Path, help="Local final wave resume.pt from the same run")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    a = p.parse_args(argv)
    if not a.bank and (a.suffix or a.isolated_only):
        p.error("Vowel selection requires --bank")
    protected = (a.model, a.bank, training.ROOT / "data")
    if (a.out.suffix.lower() != ".wav" or a.out.exists() or a.out.is_symlink()
            or any(a.out.resolve().is_relative_to(k.resolve()) for k in protected if k)):
        p.error("Choose a new WAV outside the model, voicebank and data directories")
    torch.set_num_threads(1)
    y = render(a.model, a.bank, layers=a.suffix or [""], isolated_only=a.isolated_only,
               checkpoint=a.last_wave, device=a.device)
    export_wave(a.out, y, None)
    print("Saved", a.out)


if __name__ == "__main__":
    main()
