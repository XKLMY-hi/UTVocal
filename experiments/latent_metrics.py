"""Phase-insensitive comparisons of generated residuals against matching recordings."""

import math

import torch

from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP, SR


def grouped(values, size):
    """Pool short intervals, retaining a final shorter group when present."""
    n = values.shape[1]
    stop = n-n%size
    parts = []
    if stop:
        parts.append(values[:, :stop].unflatten(1, (-1, size)).mean(2))
    if stop < n:
        parts.append(values[:, stop:].mean(1, keepdim=True))
    return torch.cat(parts, 1)


def concentration(model, waves, p):
    """Energy near commanded harmonics from 6.5 to 16 kHz in stable voiced windows.

    No source phase or cross-spectrum is used. Aperiodic recordings can
    legitimately have no eligible windows. Do not score them as perfect.
    """
    if p.shape != (1, waves.shape[1]//HOP, ac.CHANNELS):
        raise ValueError("Supply controls from exactly one matching recording")
    if p.size(1) < 10:
        return None, 0
    freq = p[0, :, ac.PITCH].unfold(0, 10, 4)
    gate = p[0, :, ac.STRENGTH].unfold(0, 10, 4).amin(-1)
    hz = 440.*torch.exp2(freq.mean(-1)/1200.)
    active = (gate > .9) & ((freq.amax(-1)-freq.amin(-1)) < 60.) & (hz >= 120.) & (hz <= 1200.)
    if not active.any():
        return None, 0
    frames = waves.unfold(1, 10*HOP, 4*HOP)[:, active]
    window = torch.hann_window(frames.size(-1), device=p.device)
    n = 4096
    mag = torch.fft.rfft(frames*window, n=n, norm="ortho").abs().square()
    bands = torch.arange(mag.size(-1), device=p.device)*(SR/n)
    sel = (bands >= 6500.) & (bands < 16000.)
    high = mag[..., sel]
    total = high.sum(-1)
    level = total[0] > 1.e-8
    if not level.any():
        return None, 0
    f = hz[active, None]
    bins = bands[sel][None, :]
    distance = (bins-f*torch.round(bins/f)).abs()
    near = distance <= (.15*f).clamp_min(40.)
    frac = (high*near[None]).sum(-1)/total.clamp_min(1.e-10)
    return (frac[1:]-frac[:1]).abs()[:, level].mean(-1), int(level.sum())


def texture(model, reference, predictions, controls):
    """12-band dynamics, within-band concentration, spectral texture and transients.

    Measured on the **residual** signal after overlap/add. Clip-relative floors
    and masks are determined by the reference only. Error uses each output at
    its own level. Gain and spurious extra energy both count.
    """
    waves = torch.cat((reference, *predictions.values()), 0)
    if (reference.shape[0] != 1 or not predictions or waves.shape[1] < HOP
            or waves.shape[1] % HOP or not torch.isfinite(waves).all()):
        raise ValueError("Expected nonempty, finite 5 ms aligned residuals")
    power = model.spectrum(waves).abs().square()
    bands = power@model.band_map
    pooled = grouped(bands, 8)
    floor = (pooled[0].sum(-1).mean()*1.e-7).clamp_min(1.e-11)
    factor = 10./math.log(10.)

    def err(x, target=False):
        y = x[1:]-x[:1]
        if target:
            y = y/x[:1].abs().mean().clamp_min(1.e-7)
        return y.abs().flatten(1).mean(1)

    level = bands.sum(-1).sqrt()
    log_energy = (pooled+floor).log()*factor
    # Time-collapsed band balance and coupled time-frequency contour.
    mean_energy = (pooled.mean(1)+floor).log()*factor
    shape = mean_energy-mean_energy.mean(-1, keepdim=True)
    # Within-band spectral flatness, limited to non-negligible reference
    # energy. Ignore the two real-only rFFT endpoints in this statistic.
    membership = model.band_map.clone()
    membership[[0, -1]] = 0.
    avg = membership/membership.sum(0, keepdim=True).clamp_min(1.)
    cell = (power+floor/512.)
    flatness = ((cell@avg).clamp_min(1.e-20).log()-cell.log()@avg)*factor
    active = bands[0] > 10.*floor
    err_flat = ((flatness[1:]-flatness[:1]).abs()*active).sum((1, 2))/active.sum().clamp_min(1)
    # Total variation of time-averaged fine spectra in [0,1]. Distinguishes
    # narrow stable lines from broad noise even with similar 12-band energy.
    avg_power = power.mean(1)
    normal = avg_power/avg_power.sum(1, keepdim=True).clamp_min(1.e-11)
    tv = .5*(normal[1:]-normal[:1]).abs().sum(1)
    # Match envelope derivatives in addition to levels. A smooth sustained
    # energy contour alone does not establish transient reconstruction.
    slew = torch.diff(level, dim=1)
    delta = err(slew, True) if slew.size(1) else level.new_zeros(len(waves)-1)
    out = dict(bands_db=err(log_energy), shape_db=err(shape), flatness_db=err_flat,
               fine_tv=tv, envelope_5ms=err(level, True), attack_error=delta)
    harmonics, n = concentration(model, waves, controls)
    if harmonics is not None:
        out["upper_harmonics"] = harmonics
    data = torch.stack(list(out.values()), 1)
    if not torch.isfinite(data).all():
        raise ValueError("Nonfinite residual metric")
    return {k:dict(zip(out, row)) for k, row in zip(predictions, data.cpu().tolist(), strict=True)}, n
