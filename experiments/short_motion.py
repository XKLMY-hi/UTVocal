"""Time-domain diagnostics for matching voiced windows. No model fitting."""
from collections import defaultdict

import numpy as np
from scipy import fft

from utvocal import analysis_v2 as ac
from utvocal.dsp import SR,HOP
from utvocal.joint import tract as tr


def shape(x):
    return tr.zero_gain(np.asarray(x,dtype=float))*tr.DB


def delta(x,lag=2):
    if x.ndim!=2 or type(lag)!=int or not 1<=lag<len(x):
        raise ValueError("Need two comparable frames in a valid window")
    return x[lag:]-x[:-lag]


def mag(x):
    return float(np.mean(abs(x)))


def parts(x):
    # Orthogonal projection on a straight line over this one vowel.
    t = np.arange(len(x))-(len(x)-1)/2.
    offset = x.mean(0)
    trend = np.outer(t,t@x)/(t@t)
    return trend,x-offset-trend


def direction(x,y):
    return float(np.sum(x*y)/max(np.linalg.norm(x)*np.linalg.norm(y),1.e-12))


def measures(frames,target):
    if (frames.shape!=target.shape or frames.ndim!=2 or frames.shape[1]!=ac.CHANNELS
            or len(frames)<8 or not np.isfinite(frames).all() or not np.isfinite(target).all()):
        raise ValueError("Need matched, finite, stable windows of at least 40 ms")
    x,y = (shape(z[:,ac.ENV]) for z in (frames,target))
    change,observed = delta(x),delta(y)
    low = tr.FREQ<=1500
    high = tr.FREQ>=3500
    trend,jitter = parts(x)
    goal,detail = parts(y)
    relative = x-x.max(1,keepdims=True)
    # Separate broad energy movements and the fine harmonic envelope.
    bands = shape(frames[:,ac.BANDS][:,:6])
    result = dict(d5=mag(delta(x,1)),d10=mag(change),d25=mag(delta(x,5)),
                  db=mag((x-y).mean(0)),step_error=abs(mag(change)-mag(observed)),
                  vector_error=mag(change-observed),direction=direction(change,observed),
                  trend=mag(delta(trend)),trend_cos=direction(trend,goal),
                  other=mag(delta(jitter)),other_cos=direction(jitter,detail),
                  slope_error=mag(delta(trend-goal)),low=mag(change[:,low]),
                  mid=mag(change[:,~(low|high)]),high=mag(change[:,high]),
                  pitch=mag(delta(frames[:,ac.PITCH,None])),
                  rms=mag(delta(frames[:,ac.LEVEL,None]))*tr.DB,bands=mag(delta(bands)),
                  periodic=float(frames[:,ac.STRENGTH].mean()))
    for depth in (20,40,60):
        result["clip"+str(depth)] = mag(delta(tr.zero_gain(np.maximum(relative,-depth))))
    if len(x)>=12:
        result["d50"] = mag(delta(x,10))
    return result


def summarize(rows):
    bins = defaultdict(list)
    for r in rows:
        for k,v in r.items():
            if not np.isfinite(v):
                raise ValueError("Nonfinite motion statistic")
            bins[k].append(v)
    if not bins:
        raise ValueError("No valid trajectories")
    return dict(mean={k:float(np.mean(v)) for k,v in bins.items()},
                median={k:float(np.median(v)) for k,v in bins.items()},
                n={k:len(v) for k,v in bins.items()})


def harmonic(spectrum,hz):
    p = ac.at(spectrum,hz[:,None]*(np.arange(1,97)*ac.NFFT/SR))
    profile = ac.at(np.log(np.maximum(p,1.e-6)),tr.FREQ[None,:]/hz[:,None]-1.)
    return shape((profile-profile.max(-1,keepdims=True)).clip(-ac.LOG_SPAN,0.)/5.)


def crossed(aa,ab,ba,bb):
    """First letter selects the spectrum. Second letter selects the analyzer F0 grid."""
    if len({x.shape for x in (aa,ab,ba,bb)})!=1:
        raise ValueError("Paired comparisons must share shape")
    grid = .5*((ab-aa)+(bb-ba))
    spectrum = .5*((ba-aa)+(bb-ab))
    return grid,spectrum


def split_grid(signal,frames,windows):
    """Change just the frequency sampler while holding each physical waveform fixed."""
    if len(signal)!=len(frames)*HOP or signal.ndim!=1 or not np.isfinite(signal).all():
        raise ValueError("Require a shared finite waveform and feature clock")
    pad = (ac.WINDOW-HOP)//2
    slices = np.lib.stride_tricks.sliding_window_view(np.pad(signal,(pad,pad)),ac.WINDOW)[::HOP]
    hann = np.hanning(ac.WINDOW+1)[:-1].astype(np.float32)
    a = np.concatenate([np.arange(i,j-2) for _,i,j in windows])
    if a.min()<0 or a.max()+2>=len(frames):
        raise ValueError("Off-clock motion slice")
    keep = (frames[a,ac.STRENGTH]==1.) & (frames[a+2,ac.STRENGTH]==1.)
    groups = np.repeat(np.arange(len(windows)),[j-i-2 for _,i,j in windows])[keep]
    a = a[keep]
    b = a+2
    if not len(a):
        return {}
    hz = 440.*np.exp2(frames[:,ac.PITCH].astype(float)/1200.)
    grid,content,observed = [],[],[]
    for pos in range(0,len(a),256):
        i,j = a[pos:pos+256],b[pos:pos+256]
        sa,sb = (np.abs(fft.rfft(slices[k]*hann,n=ac.NFFT)) for k in (i,j))
        aa,ab = harmonic(sa,hz[i]),harmonic(sa,hz[j])
        ba,bb = harmonic(sb,hz[i]),harmonic(sb,hz[j])
        first,second = crossed(aa,ab,ba,bb)
        measured = shape(frames[j,ac.ENV])-shape(frames[i,ac.ENV])
        if not np.allclose(first+second,measured,atol=.003,rtol=0.):
            raise ValueError("Reanalysis does not reproduce harmonic movement")
        grid.append(first)
        content.append(second)
        observed.append(bb-aa)
    g,c,d = (np.vstack(x) for x in (grid,content,observed))
    result = {}
    for k in np.unique(groups):
        mask = groups==k
        total = float(np.sum(d[mask]**2))
        info = dict(grid=mag(g[mask]),content=mag(c[mask]),d10=mag(d[mask]),steps=int(mask.sum()))
        if total>1.e-6:
            info["projected_grid"] = float(np.sum(g[mask]*d[mask])/total)
        result[int(k)] = info
    return result
