"""Analytic instrument and vocal-like fixtures. Each split has its own source families."""
import numpy as np
from scipy.signal import butter, sosfilt

from ..dsp import SR


FAMILIES = {
    "bronze": "train", "wood": "train", "reed": "train", "air": "train",
    "strings": "train", "chip": "train", "glass": "valid", "tube": "valid",
    "tines": "test", "paper": "test",
}


def narrow_noise(rng, freq, width, length):
    filt = butter(3, [max(40, freq-width), min(22000, freq+width)],
                  btype="bandpass", fs=SR, output="sos")
    signal = sosfilt(filt, rng.normal(size=length))
    return signal/np.sqrt(np.mean(signal**2)+1e-12)


def strike(rng, name, t, fund):
    # Inharmonic partials and instantaneous broadband attacks.
    if name == "bronze":
        ratios = [1., 1.35, 2.13, 2.7, 3.17, 4.1, 5.82, 8.06, 11.7, 15.4, 21.5]
        decay = rng.uniform(1., 3.)
    elif name == "wood":
        ratios = [1., 2.8, 5.4, 8.93, 13.4, 18.7]
        decay = rng.uniform(8., 20.)
    elif name == "glass":
        ratios = [1., 1.007, 2.32, 4.05, 6.4, 9.64, 13.1]
        decay = rng.uniform(.5, 1.)
    elif name == "tines":
        ratios = [1., 1.012, 6.26, 17.54, 34.38, 56.8]
        decay = rng.uniform(2., 6.)
    elif name == "strings":
        b = rng.uniform(.00001, .002)
        orders = np.arange(1., 47.)
        ratios = orders*np.sqrt(1+b*orders**2)
        decay = rng.uniform(2., 4.)
    else:
        raise ValueError(name)
    x = np.zeros(len(t))
    for ratio in ratios:
        hz = fund * ratio * rng.uniform(.997, 1.003)
        if hz < .46 * SR:
            amp = rng.uniform(.4, 1)/(ratio**rng.uniform(.35, 1.1))
            rate = decay * ratio**rng.uniform(.2, .65)
            x += amp * np.sin(2*np.pi*hz*t+rng.uniform(-np.pi, np.pi))*np.exp(-rate*t)
    x += rng.normal(0., rng.uniform(.03, .5), len(t))*np.exp(-rng.uniform(80, 600)*t)
    return x


def sustain(rng, name, t, fund):
    # Independent spectral peaks and changing excitation. No actual singer samples.
    centers = rng.uniform([260, 900, 2200, 3800], [820, 2300, 3500, 6200])
    widths = rng.uniform([70, 105, 140, 250], [190, 220, 350, 750])
    x = np.zeros(len(t))
    if name in ("air", "paper"):
        for c, w in zip(centers, widths):
            x += narrow_noise(rng, c, w, len(t))*rng.uniform(.3, 1.)
        if name == "paper":
            grains = np.zeros(len(t))
            for i in rng.integers(0, len(t), 18):
                grains[i:] += rng.uniform(.1, 1.)*np.exp(-rng.uniform(75, 420)*t[:len(t)-i])
            x = (x+rng.normal(0, 2., len(t)))*grains
    else:
        phase = np.cumsum(2*np.pi*fund/SR * 2**((rng.uniform(0, 65)*np.sin(
            2*np.pi*t*rng.uniform(4., 7.))+rng.uniform(-210, 210)*t)/1200))
        slope = rng.uniform(.4, 1.2)
        phase0 = rng.uniform(0., 2*np.pi)
        for k in range(1, 1+min(90, int(.38*SR/fund))):
            if name == "tube" and k % 2 == 0:
                continue
            peak = np.exp(-.5*((k*fund-centers)/widths)**2).sum()
            gain = (.03+peak) / k**slope
            x += np.sin(k*(phase+phase0))*gain
        if name == "chip":
            # Simulate a low-resolution oscillator with a sample-and-hold stage.
            levels = rng.choice([8, 16, 64])
            skip = int(rng.choice([2, 3, 4]))
            x = np.round(x*levels)[::skip].repeat(skip)[:len(t)]/levels
        else:
            x += .035*narrow_noise(rng, centers[1], 850, len(t))
    attack = 1 - np.exp(-rng.uniform(25, 180)*t)
    release = 1 - np.exp(-rng.uniform(20, 80)*(t[-1]-t))
    return x*attack*release


def generate(name, index, seconds=3):
    if name not in FAMILIES or index < 0 or seconds < 1:
        raise ValueError("Invalid synthetic family or duration")
    rng = np.random.default_rng([104729, tuple(FAMILIES).index(name), index])
    x = np.zeros(round(SR*seconds))
    starts = np.arange(rng.uniform(.04, .2), seconds-.2, rng.uniform(.43, 1.05))
    for start in starts:
        pos = int(round(start*SR))
        freq = np.exp(rng.uniform(np.log(100), np.log(780)))
        if name in {"reed", "air", "chip", "tube", "paper"}:
            n = min(len(x)-pos, round(rng.uniform(.25, .84)*SR))
            event = sustain(rng, name, np.arange(n)/SR, freq)
        else:
            event = strike(rng, name, np.arange(len(x)-pos)/SR, freq)
        x[pos:pos+len(event)] += event*rng.uniform(.4, 1.)
    return (x * (.72 / max(1e-6, abs(x).max()))).astype("float32")
