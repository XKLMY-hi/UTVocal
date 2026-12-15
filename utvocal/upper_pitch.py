"""Move voiced high-band periodicity to the requested pitch, preserving diffuse energy."""
import numpy as np
from scipy import fft, ndimage, signal
import torch

from . import analysis_v2 as ac
from .dsp import FFT, HOP, SR
from .harmonics import phase_track
from .v2 import strength


VERSION = "utvocal.upper-pitch.v1"
FIRST, LAST = 6,11
DIM = LAST-FIRST
N = 2048
FREQ = fft.rfftfreq(N,1/SR)
WINDOW = np.hanning(N+1)[:-1]
LAG = np.correlate(WINDOW,WINDOW,"full")[N-1:]
LAG /= LAG[0]


def tracked_windows(source,p,frames,chunk):
    """Remove local chirp during analysis, without changing the coded audio or F0."""
    pitch = p[:,ac.PITCH].astype(float)
    hz = 440*np.exp2(pitch/1200)
    centers = np.arange(len(p))*HOP+HOP//2
    # Avoid extrapolating pitch at transitions and through unvoiced regions.
    stable = (ndimage.minimum_filter1d(p[:,ac.STRENGTH],11,mode="constant")>.85)
    stable &= (ndimage.maximum_filter1d(pitch,11)-ndimage.minimum_filter1d(pitch,11))<200
    offsets = np.arange(-N//2,N//2)
    if stable.any():
        t = np.arange(len(source))
        phase = np.interp(t,centers,hz).cumsum()
        fine = signal.resample_poly(source,4,1)
    for i in range(0,len(frames),chunk):
        block = frames[i:i+chunk]
        keep = stable[i:i+chunk]
        if keep.any():
            ids = i+np.flatnonzero(keep)
            # Integrate from the center, then invert the monotonic phase trajectory.
            desired = phase[centers[ids],None]+hz[ids,None]*offsets
            pos = np.interp(desired,phase,t)*4
            lo = pos.astype(int)
            block = block.copy()
            block[keep] = fine[lo]+(pos-lo)*(fine[lo+1]-fine[lo])
        yield block,hz[i:i+chunk]


def analyze(wave, p, *, chunk=256):
    """Estimate the periodic fraction separately in five upper bands."""
    source = np.asarray(wave,dtype=np.float32)
    if not len(p) or source.shape != (len(p)*HOP,) or chunk<1:
        raise ValueError("Incompatible source length")
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(source,(N-HOP)//2),N)[::HOP]
    out = []
    edges = np.searchsorted(FREQ,ac.EDGES[FIRST:LAST+1])
    bins = FREQ[edges[0]:edges[-1]]
    for block,hz in tracked_windows(source,p,frames,chunk):
        power = abs(fft.rfft(block*WINDOW))[:,edges[0]:edges[-1]]**2
        match = power*np.cos(2*np.pi*bins[None,:]/hz[:,None])
        weight = np.interp(SR/hz,np.arange(len(LAG)),LAG).clip(.25,1.)
        draw = np.add.reduceat(match,edges[:-1]-edges[0],axis=1) / weight[:,None]
        denom = np.add.reduceat(power,edges[:-1]-edges[0],axis=1)
        out.append(np.stack([draw,denom]))
    stats = np.concatenate(out,axis=1)
    w = p[:,ac.STRENGTH].astype(float)
    corr,energy = ndimage.gaussian_filter1d(stats*w[None,:,None],2.,axis=1,mode="nearest")
    fraction = np.clip(corr/(energy+1e-8),0.,1.)
    return np.asarray(fraction*w[:,None],np.float32)


def harmonic_lines(target, gate):
    """Nearest line in each FFT bin. Approximate Hann transform centered on each frame."""
    n = target.shape[1]
    device = target.device
    hz = 440*torch.exp2(target/1200)
    phase = phase_track(hz,gate,n*HOP)[:,HOP//2::HOP]
    bins = torch.arange(ac.LIMITS[FIRST],ac.LIMITS[LAST],device=device,dtype=torch.float32)
    j = (bins*(SR/FFT)/hz).round().clamp_min(1)
    u = (bins-j*hz*(FFT/SR)).abs()
    # sinc(u)/(1-u^2) analytically continued at one.
    near = (u-1).abs()<1e-3
    den = torch.where(near,1.,1-u.square())
    kernel = torch.where(near,.5-.75*(u-1),torch.sinc(u)/den)
    kernel = torch.where(u<2.,kernel,0.)
    # Deterministic quadratic phase avoids a pulse when many harmonics align.
    rotation = torch.frac(j*torch.frac(.371391*j))*torch.pi*2
    angle = phase*j + rotation
    return torch.complex(torch.cos(angle),torch.sin(angle))*kernel*(1-2*bins.remainder(2))


def shaped(model,spec,p):
    band_map = model.band_map[ac.LIMITS[FIRST]:ac.LIMITS[LAST],FIRST:LAST]
    index = model.index[ac.LIMITS[FIRST]:ac.LIMITS[LAST]]-FIRST
    power = spec.abs().square()@band_map
    wanted = torch.exp(10*p[...,ac.BANDS][...,FIRST:LAST])*(FFT*3/16)
    scale = (wanted/power.clamp_min(1e-8)).sqrt()
    return spec*scale.index_select(-1,index)


def components(model,p,residual,target,amount,noise):
    sl = slice(ac.LIMITS[FIRST],ac.LIMITS[LAST])
    idx = model.index[sl]-FIRST
    original = residual[...,sl]
    tone = shaped(model,harmonic_lines(target,strength(p)),p)
    air = shaped(model,model.spectrum(noise)[...,sl],p)
    h = amount.index_select(-1,idx).clamp(0,1)
    return sl,original,tone,air,h


def combine(original,tone,air,h,edit=1.):
    # Reusing only the original spectrogram for the aperiodic part leaks
    # source harmonics. Crossfade only when periodicity is clearly present.
    mask = ((h-.07)/.20).clamp(0.,1.)*edit
    full = air*(1-h).sqrt()+tone*h.sqrt()
    return original*(1-mask).sqrt()+full*mask.sqrt(),mask


def calibrate(model,p,sl,cleaned,mask):
    # Correct for overlap-add, phase interference and moving harmonic spacing.
    corrected = model.spectrum(model.synthesize(cleaned))
    power = corrected.abs().square()@model.band_map[:,FIRST:LAST]
    wanted = torch.exp(10*p[...,ac.BANDS][...,FIRST:LAST])*(FFT*3/16)
    gain = ((wanted+1e-9)/(power+1e-9)).clamp(.25,16.).sqrt().index_select(-1,model.index[sl]-FIRST)
    cleaned[...,sl] *= 1+mask*(gain-1)
    return cleaned


def retune(model,p,residual,target,amount,seed):
    if amount is None:
        return residual
    if (amount.shape!=(*p.shape[:2],DIM) or target.shape!=(*p.shape[:2],1)
            or residual.shape[:2]!=p.shape[:2]):
        raise ValueError("Invalid upper harmonic control dimensions")
    rng = torch.Generator(device=p.device).manual_seed((seed+3281)%2**64)
    noise = torch.randn((len(p),p.size(1)*HOP),generator=rng,device=p.device)
    sl,orig,tone,air,h = components(model,p,residual,target,amount,noise)
    cleaned = residual.clone()
    # At the original F0 keep the phase-coherent neural reconstruction.
    # A continuous crossfade spans about two FFT bins at 8 kHz.
    edit = ((target-p[...,ac.PITCH:ac.PITCH+1]).abs()/24.).clamp(0.,1.)
    edit = edit.square()*(3-2*edit)
    cleaned[...,sl],mask = combine(orig,tone,air,h,edit)
    return calibrate(model,p,sl,cleaned,mask)
