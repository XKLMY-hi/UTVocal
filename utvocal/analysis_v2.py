"""Frame-synchronous analysis for editable synthesis. No V1 weights or external pitch models."""
import numpy as np
from scipy import fft

from .dsp import BINS, FFT, HOP, SR


VERSION = "utvocal.analysis.v2"
KNOTS = tuple(range(125, 2751, 125)) + (2950, 3150, 3350, 3550, 3800, 4100, 4500, 5000, 5600, 6400)
EDGES = (0, 500, 1500, 2750, 4000, 5500, 6500, 8000, 10000, 13000, 16000, 20000, 24000)
LIMITS = tuple((h*FFT+SR-1)//SR for h in EDGES[:-1]) + (BINS,)
LEVEL, STRENGTH, ONSET = 0, 1, 2
ENV = slice(3, 3+len(KNOTS))
BANDS = slice(ENV.stop, ENV.stop+len(EDGES)-1)
FLAT = slice(BANDS.stop, BANDS.stop+4)
PITCH, ACTIVE = FLAT.stop, FLAT.stop+1
CHANNELS = ACTIVE+1
WINDOW = 2048
NFFT = 4096
LOG_SPAN = 4*np.log(10.)   # 80 dB relative amplitude


def periodic(frames):
    """Cumulative mean normalized difference, with fractional-lag refinement."""
    lo, hi = 40, 686
    x = frames-frames.mean(1, keepdims=True)
    corr = fft.irfft(np.abs(fft.rfft(x, n=NFFT))**2, axis=1)[:, :hi+2]
    energy = np.pad(np.cumsum(x*x, axis=1, dtype=np.float64), ((0, 0), (1, 0)))
    # Compare only overlapping pairs, with compensation for the changing pair count.
    lag = np.arange(hi+2)
    total = energy[:, WINDOW-lag] + energy[:, -1:] - energy[:, lag]
    diff = np.maximum(0, total-2*corr)/(WINDOW-lag)
    cmnd = diff[:, 1:] * lag[1:] / np.maximum(np.cumsum(diff[:, 1:], axis=1), 1e-12)
    center = cmnd[:, lo-1:hi]
    valley = (center < cmnd[:, lo-2:hi-1]) & (center <= cmnd[:, lo:hi+1])
    cost = np.where(valley, center, np.inf)
    # The first near-best minimum avoids octave-down jumps on periodic signals.
    best = cost.min(1, keepdims=True)
    pick = np.argmax(cost <= np.minimum(.65, best+.07), 1) + lo
    row = np.arange(len(x))
    a, b, c = (cmnd[row, pick+i-1] for i in (-1, 0, 1))
    dx = (.5*(a-c) / np.maximum(a+c-2*b, 1e-12)).clip(-.5, .5)
    hz = SR/(pick+dx)
    confidence = np.where(best[:, 0] <= .65, np.clip(1-b, 0, 1), 0.)
    return hz, confidence


def at(values, positions):
    pos = positions.clip(0, values.shape[1]-1)
    i = pos.astype(np.int32)
    j = np.minimum(i+1, values.shape[1]-1)
    row = np.arange(len(values))[:, None]
    return values[row, i]*(1-(pos-i))+values[row, j]*(pos-i)


def analyze_frames(frames, mode):
    # Short-window power estimates use the same centers as the synthesis FFT.
    margin = (WINDOW-FFT)//2
    short = frames[:, margin:margin+FFT]
    w = np.hanning(FFT+1)[:-1].astype(np.float32)
    power = np.abs(fft.rfft(short*w))**2 * (2./(FFT*(w@w)))
    power[:, [0, -1]] *= .5
    energy = np.add.reduceat(power, LIMITS[:-1], axis=1)
    rms = np.sqrt(energy.sum(axis=1)+1e-12)
    band = np.log(energy+1e-12)/10
    if mode == "material":
        hz, score = np.full(len(frames), 440.), np.zeros(len(frames))
    else:
        hz, score = periodic(frames)
    active = (rms > .001) & (score > .4)
    strength = np.clip((score-.4)/.45, 0, 1)*active
    strength = strength**2*(3-2*strength)
    cents = np.where(active, 1200*np.log2(hz/440), 0.)

    window = np.hanning(WINDOW+1)[:-1].astype(np.float32)
    spectrum = np.abs(fft.rfft(frames*window, n=NFFT))
    partials = at(spectrum, hz[:, None]*(np.arange(1, 97)*NFFT/SR))
    log_amp = np.log(np.maximum(partials, 1e-6))
    knots = np.array(KNOTS)[None, :]
    profile = at(log_amp, knots/hz[:, None]-1)
    # Use a smoothed spectrum where a harmonic grid is ill-defined.
    center = np.rint(np.array(KNOTS)*NFFT/SR).astype(int)
    areas = np.pad(np.cumsum(spectrum[:, :center[-1]+9], axis=1), ((0, 0), (1, 0)))
    smooth = np.log(np.maximum((areas[:, center+9]-areas[:, center-8])/17, 1e-6))
    mixed = strength[:, None]*profile + (1-strength[:, None])*smooth
    envelope = (mixed-mixed.max(axis=1, keepdims=True)).clip(-LOG_SPAN, 0)/5

    flatness = []
    for region in np.split(power+1e-12, [(h*FFT+SR-1)//SR for h in (1000, 4000, 10000)], axis=1):
        flatness.append(np.exp(np.log(region).mean(1))/region.mean(1))
    return np.column_stack((np.log(rms)/5, strength, np.zeros(len(frames)), envelope,
                            band, *flatness, cents, active)).astype(np.float32)


def analyze(x, mode="auto", *, chunk=512):
    """Inputs are mono at 48 kHz. Chunks share window context, including at onsets."""
    if mode not in ("auto", "material") or chunk <= 0:
        raise ValueError("Invalid analysis mode or chunk size")
    if x.ndim != 1 or not len(x) or len(x) % (4*HOP) or not np.isfinite(x).all():
        raise ValueError("Expected finite mono samples padded to 20 ms")
    pad = (WINDOW-HOP)//2
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(np.asarray(x, np.float32), pad), WINDOW)[::HOP]
    out = np.concatenate([analyze_frames(frames[i:i+chunk], mode)
                          for i in range(0, len(frames), chunk)])
    out[1:, ONSET] = np.maximum(np.diff(out[:, BANDS], axis=0), 0).mean(1)
    if out.shape != (len(x)//HOP, CHANNELS) or not np.isfinite(out).all():
        raise ValueError("Invalid analysis result")
    return out
