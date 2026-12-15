"""Partition the measured 20–24 kHz energy without assuming a native sample rate."""
import torch

from .analysis_v2 import BANDS, LEVEL, LIMITS
from .dsp import FFT, SR


VERSION = "upper-share-20ms-v1"
START = LIMITS[-2]
SPLIT = (22050*FFT+SR-1)//SR
FACTOR = FFT*3/16


def power(spectrum):
    """Total and upper energy averaged over four STFT frames. DC is outside this band."""
    bins = spectrum[..., START:].abs().square()
    bins = bins.reshape(len(bins), -1, 4, bins.shape[-1]).mean(2)
    total = bins.sum(-1) - .5*bins[..., -1]
    upper = bins[..., SPLIT-START:].sum(-1) - .5*bins[..., -1]
    return total, upper


def analyze(source_spectrum):
    """One scalar per 20 ms. The original control stream already stores total power."""
    if source_spectrum.ndim != 3 or source_spectrum.shape[1]%4 or source_spectrum.shape[2] != FFT//2+1:
        raise ValueError("Invalid spectrum for bandwidth analysis")
    total, upper = power(source_spectrum)
    share = (upper/total.clamp_min(1e-20)).clamp(0,1)
    if source_spectrum.shape[1] > 4:
        # Zero-padding at the edges creates broadband energy in a cropped unit.
        # Detect an empty stopband on complete windows, independently per clip.
        interior = source_spectrum[:,2:-2].abs().square()
        ratio = interior[...,SPLIT:].sum((1,2))/interior.sum((1,2)).clamp_min(1e-15)
        share = share*((ratio-1e-10)/9e-10).clamp(0,1)[:,None]
    return share


def restore(model, residual, p, share):
    """Calibrate only high frequencies. Use the realized levels after overlap-add."""
    if share.shape != (p.shape[0], p.shape[1]//4):
        raise ValueError("Expected one upper-band share per block")
    estimate, upper = power(model.spectrum(model.synthesize(residual)))
    band = (torch.exp(10*p[..., BANDS.stop-1])-1e-12).clamp_min(0)
    target = band.reshape(len(band), -1, 4).mean(2)*FACTOR
    total = torch.exp(10*p[..., LEVEL]).reshape(len(p), -1, 4).mean(2)*FACTOR

    def gain(value, observed):
        # Avoid boosting roundoff or truncation energy in otherwise empty bands.
        weight = value/(value + 1e-9*total + 1e-16)
        ratio = (value/observed.clamp_min(1e-18)).sqrt().clamp(max=48.)
        return (ratio*weight).repeat_interleave(4, dim=1)[..., None]

    low_gain = gain(target*(1-share), estimate-upper)
    high_gain = gain(target*share, upper)
    # Taper the last 12 bins below the split only when there is a deep stopband.
    # Suppresses overlap-add leakage from the other side of a sharp 22.05 kHz cutoff.
    taper = torch.linspace(0.,1.,12,device=p.device)
    mix = (1-1000*share).clamp(0,1).repeat_interleave(4,dim=1)[...,None]
    edge_gain = low_gain*(1-mix*taper)
    return torch.cat((residual[..., :START],
                      residual[..., START:SPLIT-12]*low_gain,
                      residual[..., SPLIT-12:SPLIT]*edge_gain,
                      residual[..., SPLIT:]*high_gain), dim=-1)
