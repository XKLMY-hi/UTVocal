"""Shared spectra for vowel motion with less drift in short-window means."""
import numpy as np

from ..dsp import SR,HOP
from . import variation as var


METHODS = ("flat","shelf","band")
FREQ = np.arange(1,var.N)*SR/(2.*HOP*var.N)


def modes(model,method):
    """Match pre-taper power for every vowel. Never read a query pitch."""
    roots = model.roots.astype(float)
    if method in ("trained","white"):
        return model.baseline(method)
    if method not in METHODS:
        raise ValueError("Unknown temporal shaping")
    cov = roots@roots.swapaxes(-1,-2)
    if method=="flat":
        # Keep the pooled covariance across frequencies while assigning
        # equal expected power to each nonconstant temporal mode.
        average = var.factor(cov.mean(1))
        result = np.broadcast_to(average[:,None],roots.shape)
    else:
        if method=="shelf":
            gain = FREQ**2/(FREQ**2+15.**2)
        else:
            # Broad taper, to avoid specifying a periodic modulation.
            gain = (FREQ/25.)**2*np.exp(1.-(FREQ/25.)**2)
        result = roots*gain[None,:,None,None]
        power = lambda q:(q*q).sum((1,2,3),keepdims=True)
        before,after = power(roots),power(result)
        if np.any((after==0)&(before>0)):
            raise ValueError("Cannot retain all vowel powers")
        result *= np.sqrt(before/np.maximum(after,1.e-35))
    return var.Model(result,model.proof)
