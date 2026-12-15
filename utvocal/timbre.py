"""An experimental additive envelope prior for a completely unrecorded vowel.

The reference grid is estimated on separate singers. A single singer's support
can contain only the actually observed vowels. No query audio or pitch curve is
needed. Output is a shape prior, not loudness, articulation or a waveform.
"""
import numpy as np

from .analysis_v2 import KNOTS, LOG_SPAN


def centered(x):
    data = np.asarray(x, dtype=np.float64)
    if data.shape[-1:] != (len(KNOTS),) or not np.isfinite(data).all():
        raise ValueError("Expected complete finite envelope measurements")
    return data-data.mean(-1, keepdims=True)


def identity(measured, prototype):
    """Match vowel and register on the final observation axis. Pool after subtraction."""
    if np.shape(measured)!=np.shape(prototype) or np.ndim(measured)<2 or np.shape(measured)[-2]<1:
        raise ValueError("Expected paired vowel/register measurements and population means")
    return (centered(measured)-centered(prototype)).mean(-2)


def transfer(prototype, signature, amount):
    """Bring a pooled deviation into another vowel or register. Return V2 envelope scale."""
    level = np.asarray(amount,dtype=float)
    if not np.isfinite(level).all() or (level < 0).any() or (level > 1).any():
        raise ValueError("Invalid transfer strength")
    x = centered(prototype)+level*centered(signature)
    x = x-x.max(-1, keepdims=True)
    return np.maximum(x, -LOG_SPAN/5)
