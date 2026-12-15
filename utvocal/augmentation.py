"""Deterministic, procedurally generated resonance probes for training only."""
import numpy as np

from .dsp import SR


def resonance(seed, seconds=1):
    """Damped partials with independent decay, random onset, noise and detuning."""
    rng = np.random.default_rng(seed)
    x = np.zeros(int(SR*seconds))
    for onset in (rng.uniform(0, .08), rng.uniform(.35, .78)):
        offset = round(onset*SR)
        t = np.arange(len(x)-offset) / SR
        base = rng.uniform(130, 900)
        count = int(rng.integers(4, 12))
        frequencies = np.r_[base, np.exp(rng.uniform(np.log(400), np.log(20000), count))]
        decay = rng.uniform(2, 13, count+1) * (frequencies/base)**.23
        gains = (frequencies/base)**(-rng.uniform(.12, .85))
        phases = rng.uniform(-np.pi, np.pi, count+1)
        y = np.zeros_like(t)
        for f, d, a, phi in zip(frequencies, decay, gains, phases):
            y += a*np.sin(2*np.pi*f*t + phi)*np.exp(-d*t)
        y += rng.normal(0, rng.uniform(.05, .75), len(t))*np.exp(-rng.uniform(25, 180)*t)
        x[offset:] += y
    return (x * (rng.uniform(.35, .75) / np.max(np.abs(x)))).astype("float32")
