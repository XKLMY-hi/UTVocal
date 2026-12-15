"""Verify local A/B exports and report spectral energy deviations."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import welch

from prepare_phase0 import SR


def verify(folder):
    scores = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))["scores"]
    for key, metrics in scores.items():
        signals = []
        for suffix in ("original", "recon", "ab"):
            signal, rate = sf.read(folder / f"{key}_{suffix}.wav")
            if rate != SR or signal.ndim != 1 or not np.isfinite(signal).all():
                raise ValueError(f"Invalid WAV: {key}_{suffix}")
            signals.append(signal)
        x, y, pair = signals
        if (x.shape != y.shape or np.max(np.abs(pair)) >= 1 - 2**-23
                or not np.array_equal(pair, np.concatenate([x, np.zeros(SR//2), y]))):
            raise ValueError(f"Invalid A/B export: {key}")
        snr = 10*np.log10(np.mean(x*x) / max(np.mean((x-y)**2), 1e-12))
        if abs(snr - metrics["snr_db"]) > 0.01:
            raise ValueError(f"Unexpected SNR: {key}")
        freq, psd = welch(np.stack((x, y)), SR, nperseg=2048)
        bands = {}
        for lo, hi in ((0, 4000), (4000, 10000), (10000, 16000), (16000, 24000)):
            power = psd[:, (freq >= lo) & (freq < hi)].sum(1)
            delta = np.diff(10 * np.log10(np.maximum(power, 1e-15)))[0]
            bands[f"{lo}-{hi}Hz"] = round(float(delta), 1)
        print(f"{key}: {len(x)} samples, SNR {snr:.2f} dB, energy delta dB {bands}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder)
