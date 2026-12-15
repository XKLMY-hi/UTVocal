"""One explicit anti-alias filter for PCM import at 48 kHz."""
from functools import lru_cache
import math

import numpy as np
from scipy.signal import firwin, resample_poly

from .dsp import SR


VERSION = "kaiser96-0.963-beta10-v1"


@lru_cache(maxsize=8)
def kernel(factor):
    # 96 input periods on either side. Leave the last 3.7% of the lower
    # Nyquist limit for the transition, including 44.1 -> 48 kHz imaging.
    taps = firwin(2*96*factor+1, .963/factor, window=("kaiser", 10.))
    taps.setflags(write=False)
    return taps


def to_48k(x, rate):
    if not isinstance(rate, (int, np.integer)) or not 1000 <= rate <= 768000:
        raise ValueError("Unsupported sample rate")
    if x.ndim != 1 or not len(x):
        raise ValueError("Expected nonempty mono input")
    if rate == SR:
        return np.ascontiguousarray(x, dtype=np.float32)
    divisor = math.gcd(SR, rate)
    up, down = SR//divisor, int(rate)//divisor
    factor = max(up, down)
    # Avoid an unbounded FIR allocation on malformed or exotic file headers.
    if factor > 4096:
        raise ValueError("Unsupported resampling ratio")
    y = resample_poly(x, up, down, window=kernel(factor))
    return np.ascontiguousarray(y, dtype=np.float32)
