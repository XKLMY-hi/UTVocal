"""Cross source F0, target F0, filter shape and spectral tilt with known ground truth."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments.numeric_audit import PROFILE
from experiments.vowel_probe import trace
from utvocal.dsp import SR
from utvocal.inference import LocalCodec
from utvocal.provenance import sha256


# Test functions, not physiological parameters or models of known singers.
PEAKS = [(750, 1250, 2600), (280, 2300, 3150), (370, 1050, 2150),
         (530, 1900, 2750), (490, 870, 2600)]
F0 = (180, 220, 270, 320, 360)
TILTS = (-8, -4)
SEEDS = (17, 59)


def response(freq, peaks, tilt):
    """An analytic magnitude envelope in dB evaluated at arbitrary absolute frequencies."""
    signal = tilt * np.log2(freq/500)
    for center, width, gain in zip(peaks, (145, 190, 250), (15, 16, 12)):
        signal += gain*np.exp(-.5*((freq-center)/width)**2)
    return signal


def fixture(f0, peaks, tilt, seed):
    t = np.arange(12*SR//50)/SR
    hz = np.arange(1, 41)*f0
    amps = 10**(response(hz, peaks, tilt)/20)
    amps[hz > 6000] = 0
    phase = np.random.default_rng(seed).uniform(0, 2*np.pi, len(hz))
    x = (amps * np.sin(2*np.pi*t[:, None]*hz+phase)).sum(1)
    return (x*.1/np.sqrt(np.mean(x*x))).astype("float32")


def centered(values):
    return values - np.mean(values, axis=-1, keepdims=True)


def measure_lines(signal, hz, *, bands=False):
    """Central 100 ms; the probe frequencies are integer multiples of the 10 Hz bin."""
    width = SR//10
    start = (len(signal)-width)//2
    if start < 0 or (hz % 10).any():
        raise ValueError("Incompatible signal length or measurement grid")
    x = signal[start:start+width].astype(float)
    if bands:
        # Integrate +/- 50 Hz around each partial. The minimum spacing is 180 Hz.
        fft = np.fft.rfft(x*np.hanning(width))
        indices = (hz//10)[:, None] + np.arange(-5, 6)
        magnitude = np.linalg.norm(fft[indices], axis=1)
    else:
        magnitude = abs(np.fft.rfft(x))[hz//10]
    return centered(20*np.log10(np.maximum(magnitude, 1e-9)))


def analyze_group(pred, reference, hz):
    """Shape: filter, tilt, phase seed, source F0, harmonic."""
    if pred.shape != reference.shape or not np.isfinite(pred).all():
        raise ValueError("Incomplete or invalid cross")
    # At fixed output F0, a source-independent envelope should have zero spread.
    source_sd = pred.std(axis=3)
    tilt_change = pred[:, 1]-pred[:, 0]
    per_octave = centered(np.log2(hz))
    tilt_gain = (tilt_change @ per_octave) / (per_octave @ per_octave) / (TILTS[1]-TILTS[0])
    # Compare differences of filter shapes so a collapsed output cannot score well.
    shape_err = (pred-pred.mean(0)) - (reference-reference.mean(0))
    return dict(mae_db=float(np.abs(pred-reference).mean()),
                source_sd_db=float(source_sd.mean()),
                shape_contrast_error_db=float(np.abs(shape_err).mean()),
                tilt_gain=float(tilt_gain.mean()),
                tilt_gain_abs_error=float(np.abs(tilt_gain-1).mean()))


def run(codec):
    targets = {f:1200*np.log2(f/440) for f in F0}
    grid = {f: np.arange(f, 4001, f) for f in F0}
    cubes = {f:defaultdict(list) for f in F0}
    pitch = defaultdict(lambda: np.zeros(2, dtype=int))
    calib = []
    for peaks in PEAKS:
        for tilt in TILTS:
            for seed in SEEDS:
                for src in F0:
                    signal = fixture(src, peaks, tilt, seed)
                    calib.append(np.max(abs(measure_lines(signal, grid[src]) -
                                            centered(response(grid[src], peaks, tilt)))))
                    for target, hz in grid.items():
                        cubes[target]["truth"].append(centered(response(hz, peaks, tilt)))
                        source_grid = np.arange(1, 41)*src
                        ideal = np.interp(hz, source_grid, response(source_grid, peaks, tilt))
                        cubes[target]["interpolation"].append(centered(ideal))

                    def observe(arm, target, log_amp, audio):
                        hz = grid[target]
                        before = np.median(log_amp[:, :len(hz)], axis=0)*20/np.log(10)
                        cubes[target][arm+"_amp"].append(centered(before))
                        cubes[target][arm+"_wav"].append(measure_lines(audio, hz))
                        cubes[target][arm+"_band"].append(measure_lines(audio, hz, bands=True))

                    _, scores, _ = trace(codec, signal, 0, None, observer=observe, targets=targets)
                    for key, pair in scores.items():
                        pitch[key.split(":")[0]] += pair
        print("completed", peaks, flush=True)
    if max(calib) > .001:
        raise ValueError("Analytic measurement failed")
    results = {}
    for target, data in cubes.items():
        arrays = {k:np.reshape(v, (len(PEAKS), len(TILTS), len(SEEDS), len(F0), -1))
                  for k,v in data.items()}
        results[target] = {k:analyze_group(v, arrays["truth"], grid[target]) for k,v in arrays.items()}
    avg = {k:{field:float(np.mean([group[k][field] for group in results.values()]))
              for field in values} for k,values in results[F0[0]].items()}
    return dict(f0=F0, peaks=PEAKS, tilts=TILTS, seeds=SEEDS, max_calibration_db=float(max(calib)),
                pitch_hits_total={k:v.tolist() for k,v in pitch.items()}, by_target=results, mean=avg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("outputs/foundation/light/checkpoint.pt"))
    parser.add_argument("--head", type=Path, default=Path("outputs/harmonics/v1/paired/head.pt"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    profile = json.loads(PROFILE.read_text(encoding="utf8"))
    if (sha256(args.base), sha256(args.head)) != (profile["base_sha256"], profile["head_sha256"]):
        parser.error("Expected the frozen baseline")
    if args.out.exists():
        parser.error("Use a new path")
    torch.set_num_threads(4)
    report = run(LocalCodec(args.base, args.device, pitch_head=args.head))
    report.update(base=profile["base_sha256"], head=profile["head_sha256"], device=args.device,
                  torch=str(torch.__version__), numpy=np.__version__)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(report["mean"], report["pitch_hits_total"])
