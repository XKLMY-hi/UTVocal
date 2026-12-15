"""Optional offline analysis for noisy, pitched sources.

Detect a coherent low-band period independently of the original wide-band
estimate. Estimated broadband levels stay intact in the packet. Only the bottom
six bands can be divided between periodic and diffuse signals at rendering.
"""
import math

import numpy as np
from scipy import fft
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, sosfiltfilt
import torch

from . import analysis_v2 as ac
from .dsp import FFT, HOP, SR


VERSION = "low-period-power-v1"
LOW = butter(6, 3500, fs=SR, output="sos")
DIM = 6
BANDS = slice(ac.BANDS.start, ac.BANDS.start+DIM)


def frames(x):
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(x, (ac.WINDOW-HOP)//2), ac.WINDOW)[::HOP]


def power(x, hz):
    """Half the difference power one fractional period apart estimates noise power."""
    positions = np.arange(FFT)+(ac.WINDOW-FFT)//2
    half = SR/(2*hz[:,None])
    pairs = ac.at(x, positions+half)-ac.at(x, positions-half)
    w = np.hanning(FFT+1)[:-1]
    energy = abs(fft.rfft(pairs*w))**2/(FFT*(w@w))
    energy[:,[0,-1]] *= .5
    return np.add.reduceat(energy, ac.LIMITS[:-1], axis=1)[:, :DIM]


def smooth(x):
    x = x.clip(0,1)
    return x*x*(3-2*x)


def analyze(wave, original, chunk=256, *, version=ac.VERSION):
    """Return lifted controls and the nonnegative power assigned to diffuse sound."""
    if (chunk < 1 or wave.ndim != 1 or len(wave) != len(original)*HOP or len(wave)<4*HOP
            or original.shape != (len(wave)//HOP, ac.CHANNELS)):
        raise ValueError("Expected an aligned waveform and complete controls")
    x = frames(wave)
    low = frames(sosfiltfilt(LOW, wave).astype("float32"))
    pitches, strengths, powers = [], [], []
    for i in range(0, len(x), chunk):
        hz, score = ac.periodic(low[i:i+chunk],version=version)
        pitches.append(1200*np.log2(hz/440))
        strengths.append(score)
        powers.append(power(x[i:i+chunk], hz))
    cents = np.concatenate(pitches)
    score = np.concatenate(strengths)
    measured = uniform_filter1d(np.concatenate(powers), 5, axis=0, mode="nearest")
    total = np.exp(10*original[:,BANDS])
    ratio = measured.sum(1)/np.maximum(total.sum(1), 1e-9)
    center = median_filter(cents, size=9, mode="nearest")
    stable = (abs(cents-center) < 70) & (score > .50)
    neighborhood = uniform_filter1d(stable.astype(float), 9, mode="nearest")
    # A noisy high band can erase wide-band pitch. Require stronger support
    # and a stable neighborhood to reactivate it. Never lift a very quiet tail.
    agrees = (abs(cents-original[:,ac.PITCH]) < 95) & (original[:,ac.ACTIVE] == 1)
    supported = agrees | ((score > .70) & (neighborhood >= .88))
    trust = (stable & supported & (neighborhood >= .66) & (total.sum(1) > 2.5e-5))
    weight = smooth((score-.50)/.155)*trust
    weight = np.minimum(weight, median_filter(weight, size=5, mode="nearest"))
    # Discard implausibly small difference powers and modulation in clean takes.
    weight *= smooth((median_filter(ratio, size=5, mode="nearest")-.002)/.011)
    active = (original[:,ac.ACTIVE] == 1) | (weight >= .8)
    weight = weight*active
    out = original.copy()
    out[:,ac.ACTIVE] = active
    out[:,ac.STRENGTH] = np.maximum(weight, original[:,ac.STRENGTH])
    # Never interpolate from zero cents in a previously inactive frame.
    switch = np.where((original[:,ac.ACTIVE] == 0) & active, 1., weight)
    out[:,ac.PITCH] += switch*(cents-out[:,ac.PITCH])
    # The learned residual already carries diffuse sound in weakly voiced regions.
    floor = np.minimum(measured, total*.98)*weight[:,None]**2
    return out, floor.astype("float32")


def separate(model, p, residual, floor, seed):
    """Keep the low-frequency energy budget once. Random phase cannot copy source F0."""
    tone = p.clone()
    energy = torch.exp(10*p[...,BANDS])
    tone[...,BANDS] = torch.where(floor > 0, (energy-floor).clamp_min(1e-12).log()*.1, p[...,BANDS])
    amplitude = torch.zeros_like(p[...,ac.BANDS])
    amplitude[...,:DIM] = floor.sqrt()
    shape = (amplitude*model.scale).index_select(-1, model.index)
    generator = torch.Generator(device=p.device).manual_seed(seed)
    noise = torch.randn((len(p), p.size(1)*HOP), device=p.device, generator=generator)
    texture = shape*model.low*model.spectrum(noise)*math.sqrt(8/3)
    return tone, residual+texture
