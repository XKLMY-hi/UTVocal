"""Optional non-periodic mappings of the five editor controls.

These operations act on reconstructed material only. They have no pitch,
human harmonic priors, reference bank access or persistent per-note state.
"""

import torch
import torch.nn.functional as F

from .dsp import FFT, HOP, SR, expand
from .expression import BREATH, GENDER, PRESSURE, TENSION


def mean(x, width):
    return F.avg_pool1d(x, width, stride=1, padding=width//2, count_include_pad=False)


def rms(x):
    energy = x.unfold(1, HOP, HOP).square().mean(-1, keepdim=True)
    return mean(energy.transpose(1, 2), 5).transpose(1, 2).clamp_min(1.e-12).sqrt()


def match_level(template, y):
    t = (rms(template)/rms(y)).clamp(.5, 2.)
    return y*expand(t, y.size(1)).squeeze(-1)


def color(model, x, gesture, seed):
    z = model.spectrum(x)
    energy = z.abs().square()
    bins = torch.arange(z.size(-1), device=x.device, dtype=x.dtype)
    hz = bins*(SR/FFT)
    if gesture.enabled[GENDER]:
        # Move a smoothed spectral envelope by reweighting existing energy.
        # The complex phase of each bin stays on its original frequency.
        env = mean(mean(energy, 9), 9)
        position = bins*torch.exp2(-gesture.col(GENDER)*.13)
        bound = position.clamp_max(z.size(-1)-1)
        left = bound.long()
        right = (left+1).clamp_max(z.size(-1)-1)
        moved = torch.lerp(env.gather(-1, left), env.gather(-1, right), bound-left)
        floor = env.amax(-1, keepdim=True)*.0001+1.e-12
        gain = ((moved+floor)/(env+floor)).clamp(.25, 4.).sqrt()
        z = z*gain
    if gesture.enabled[TENSION]:
        tilt = ((hz-750.)/4700.).clamp(0., 1.)
        db = gesture.col(TENSION)*tilt*(4.+2.*gesture.attack)
        z = z*torch.pow(10., db/20.)
    if gesture.enabled[BREATH]:
        air = gesture.col(BREATH)
        # Suppress low spectral valleys for negative values. A small amount
        # of diffuse energy broadens the input texture for positive values.
        e = z.abs().square()
        detail = (e/(mean(e, 13)+1.e-12)).clamp(0., 1.)
        z = z*(1.+.75*air.clamp_max(0.)*(1.-detail))
        rng = torch.Generator(device=x.device).manual_seed((seed+31*gesture.offset+4157) % 2**64)
        white = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=rng)
        shape = mean(e, 31)+e.mean(-1, keepdim=True)*.07
        band = ((hz-400.)/1900.).clamp(0., 1.)*((19000.-hz)/3200.).clamp(0., 1.)
        diffuse = model.spectrum(white)*shape.sqrt()*band
        scale = (e.sum(-1, keepdim=True)/diffuse.abs().square().sum(-1, keepdim=True).clamp_min(1.e-12))
        z = z+diffuse*(.24*air.clamp_min(0.)*scale.clamp_max(100.).sqrt())
    y = model.synthesize(z)
    # Constrain the effect to the nonzero control span. Preserve digital
    # silence even within an edited note and avoid changing unedited tails.
    gate = expand(rms(x), x.size(1)).squeeze(-1)
    mask = gesture.curves[..., [TENSION, GENDER, BREATH]].abs().amax(-1, keepdim=True) > 0
    wet = expand(mask.to(x.dtype), x.size(1)).squeeze(-1)
    wet = wet*((gate-1.e-6)/1.e-4).clamp(0., 1.)
    return x+(match_level(x, y)-x)*wet


def apply(model, x, gesture, *, seed=421):
    """Apply one non-periodic gesture to [batch, frames * 240] material."""
    if (x.ndim != 2 or x.shape != (gesture.curves.size(0), gesture.curves.size(1)*HOP)
            or x.device != gesture.curves.device):
        raise ValueError("Material controls must share the render clock")
    if any(gesture.enabled[k] for k in (TENSION, GENDER, BREATH)):
        x = color(model, x, gesture, seed)
    if gesture.enabled[PRESSURE]:
        # Positive pressure tames peaks, negative pressure emphasizes them.
        p = expand(gesture.col(PRESSURE), x.size(1)).squeeze(-1)
        level = expand(rms(x), x.size(1)).squeeze(-1)
        gain = (x.abs()/level).clamp(.2, 4.).pow(-.38*p)
        compressed = match_level(x, x*gain)
        x = x+(compressed-x)*(p.abs()*12.).clamp_max(1.)
    return gesture.finish(x)
