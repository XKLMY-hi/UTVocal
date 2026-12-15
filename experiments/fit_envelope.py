"""Does inversion of the two linear interpolation steps help or hurt source-F0 invariance?"""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy import fft

from experiments.factorial_pitch import (F0, PEAKS, SEEDS, TILTS, analyze_group, centered,
                                         fixture, response)
from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP, SR


def levels(x, p):
    """Revisit the same import-only harmonic observations as the frozen extractor."""
    n = len(p)
    x = np.pad(np.asarray(x,np.float32),(0,n*HOP-len(x)))
    m = (ac.WINDOW-HOP)//2
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, m), ac.WINDOW)[::HOP]
    hz = 440*np.exp2(p[:,ac.PITCH].astype(float)/1200)
    window = np.hanning(ac.WINDOW+1)[:-1].astype(np.float32)
    log_amp = []
    for i in range(0, n, 256):
        spec = abs(fft.rfft(frames[i:i+256]*window, n=ac.NFFT))
        partials = ac.at(spec, hz[i:i+256,None]*(np.arange(1,97)*ac.NFFT/SR))
        log_amp.append(np.log(np.maximum(partials,1e-6)))
    return hz, np.concatenate(log_amp,0)


def hermite(y, t, scale):
    """Locally cubic interpolation. Extend constantly beyond the measured range."""
    slope = np.zeros_like(y)
    slope[:,1:-1] = (y[:,2:]-y[:,:-2])*.5*scale
    t = t.clip(0, y.shape[1]-1)
    lo = t.astype(int)
    hi = np.minimum(lo+1,y.shape[1]-1)
    i = np.arange(len(y))[:,None]
    u = t-lo
    v = u*u*(3-2*u)
    return (y[i,lo]+v*(y[i,hi]-y[i,lo]) + u*(1-u)*((1-u)*slope[i,lo]-u*slope[i,hi]))


def solve_tridiagonal(diag, off, rhs):
    # Independent right hand sides for all the frames. Positive ridge guarantees SPD.
    diag, rhs = diag.copy(), rhs.copy()
    for j in range(1, diag.shape[1]):
        ratio = off[:,j-1]/diag[:,j-1]
        diag[:,j] -= ratio*off[:,j-1]
        rhs[:,j] -= ratio*rhs[:,j-1]
    rhs[:,-1] /= diag[:,-1]
    for j in range(diag.shape[1]-2,-1,-1):
        rhs[:,j] = (rhs[:,j]-off[:,j]*rhs[:,j+1])/diag[:,j]
    return rhs


def invert(hz, obs, prior, ridge):
    """Per frame, minimize ||W(f0) x - y||² + ridge ||x - prior||² for linear synthesis W."""
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Expected a positive regularizer")
    knots = np.array(ac.KNOTS)
    valid = hz[:,None]*np.arange(1,obs.shape[1]+1) <= knots[-1]
    row, order = np.nonzero(valid)
    f = hz[row]*(order+1)
    hi = np.searchsorted(knots,f).clip(1,len(knots)-1)
    lo = hi-1
    b = ((f-knots[lo])/(knots[hi]-knots[lo])).clip(0,1)
    a = 1-b
    diag = np.full(prior.shape,float(ridge))
    off = np.zeros((len(prior), len(knots)-1))
    err = obs[row,order]-a*prior[row,lo]-b*prior[row,hi]
    # Outlier robustness to near-null and badly detuned partials.
    err = err.clip(-2,2)
    rhs = np.zeros_like(prior)
    np.add.at(diag,(row,lo),a*a)
    np.add.at(diag,(row,hi),b*b)
    np.add.at(off,(row,lo),a*b)
    np.add.at(rhs,(row,lo),a*err)
    np.add.at(rhs,(row,hi),b*err)
    return prior + solve_tridiagonal(diag,off,rhs)


@lru_cache(maxsize=512)
def weights(fundamental, sigma, noise):
    """Use the covariance of integrated white noise with a free spectral offset."""
    freq = fundamental*np.arange(1,97,dtype=float)
    f = freq[freq<=7400]
    k = np.array(ac.KNOTS,dtype=float)

    def cov(x, y):
        # A local smoothing spline. Limit extrapolation below the lowest measured harmonic.
        a,b = np.maximum(x[:,None],f[0])/sigma, np.maximum(y[None,:],f[0])/sigma
        top = np.maximum(a,b)
        low = np.minimum(a,b)
        return low*low*(3*top-low)/6

    data = cov(f,f) + noise**2*np.eye(len(f))
    g = np.linalg.solve(data, cov(f,k)).T
    # A constant gain must be reconstructed exactly. Solve for a free intercept.
    intercept = np.linalg.solve(data,np.ones(len(f)))
    g += (1-g.sum(axis=1,keepdims=True))*(intercept/intercept.sum())
    return g


def krige(hz, obs, sigma, noise):
    out = np.zeros((len(hz),len(ac.KNOTS)))
    floor = hz.astype(int)
    for h in np.unique(floor):
        sel = floor==h
        for i in (0,1):
            w = weights(int(h)+i,sigma,noise)
            power = obs[sel,:w.shape[1]] @ w.T
            amount = 1-abs(hz[sel,None]-(h+i))
            out[sel] += amount*power
    return out


@lru_cache(maxsize=768)
def local_weights(fundamental, noise):
    """Smooth log magnitudes on a warped frequency axis, fit a free intercept.

    Keep this low-band prior separate from upper-band noise / sensor rolloff.
    Do not extrapolate downward from the lowest observable partial.
    """
    f = fundamental*np.arange(1,97,dtype=float)
    f = f[f<=4800]
    k = np.array(ac.KNOTS,dtype=float).clip(f[0],f[-1])

    def logfreq(x):
        return np.log2(x/1000.)

    def cov(x,y):
        d = (np.log1p(x[:,None]/1800)-np.log1p(y[None,:]/1800))*(2900/250)
        return 1/(1+.5*d*d) + .09*logfreq(x)[:,None]*logfreq(y)[None,:]

    data = cov(f,f) + noise**2*np.eye(len(f))
    weights = np.linalg.solve(data,cov(f,k)).T
    anchor = np.linalg.solve(data,np.ones(len(f)))
    weights += (1-weights.sum(axis=1,keepdims=True))*(anchor/anchor.sum())
    bias = (-6*np.log(10)/20)*(logfreq(k)-weights@logfreq(f))
    return weights,bias


def local(hz, obs, linear, noise):
    out = np.zeros_like(linear)
    h = hz.astype(int)
    for f in np.unique(h):
        ids = (h==f)
        for i in (0,1):
            wg,b = local_weights(int(f)+i,noise)
            out[ids] += (obs[ids,:wg.shape[1]]@wg.T+b)*(1-abs(hz[ids,None]-(f+i)))
    fade = np.clip((4500-np.asarray(ac.KNOTS))/700,0.,1.)
    return linear+fade*(out-linear)


def variants(x, p, *, reduced=False):
    hz, obs = levels(x,p)
    t = np.array(ac.KNOTS)[None,:]/hz[:,None]-1
    a = ac.at(obs,t)
    yield "linear", p
    weight = p[:,ac.STRENGTH:ac.STRENGTH+1]

    def options():
        inverse = smoother = None
        for name, b in (("linear",a),("cubic",hermite(obs,t,1.))):
            if reduced and name == "linear":
                continue
            for ridge in ((.1,) if reduced else (None,.1,.5)):
                if ridge is None and name == "linear":
                    continue
                c = b if ridge is None else invert(hz,obs,b,ridge)
                if name=="cubic" and ridge==.1:
                    inverse = c
                yield name if ridge is None else f"{name}_{ridge}", c
        for sigma in (250.,):
            for noise in ((.03,.12) if reduced else (.03,.12,.25,.5)):
                estimate = krige(hz,obs,sigma,noise)
                if noise==.12:
                    smoother = estimate
                yield f"smooth_{sigma:g}_{noise}", estimate
        yield "blend", (inverse+smoother)*.5
        for noise in (.075,.15):
            yield f"local_{noise}", local(hz,obs,a,noise)

    for name, c in options():
        v = p.copy()
        corrected = v[:,ac.ENV]*5 + (c-a)*weight
        v[:,ac.ENV] = np.clip(corrected-corrected.max(1,keepdims=True),-ac.LOG_SPAN,0)/5
        yield name, v


def exact(f0, peaks, tilts, seeds):
    """Measure the actual analysis grid, with no influence from phase or a residual."""
    curves = {target:defaultdict(list) for target in f0}
    for shape in peaks:
        for tilt in tilts:
            for seed in seeds:
                for f in f0:
                    x = fixture(f,shape,tilt,seed)
                    p = ac.analyze(x)
                    for name, values in variants(x,p):
                        profile = np.mean(values[10:-10,ac.ENV],axis=0)*100/np.log(10)
                        for target in f0:
                            hz = np.arange(target,4001,target)
                            curves[target][name].append(centered(np.interp(hz,ac.KNOTS,profile)))
                            if name == "linear":
                                curves[target]["truth"].append(centered(response(hz,shape,tilt)))
    groups = {}
    for target, rows in curves.items():
        cubes = {k:np.reshape(v,(len(peaks),len(tilts),len(seeds),len(f0),-1)) for k,v in rows.items()}
        groups[target] = {}
        for k, arr in cubes.items():
            hz = np.arange(target,4001,target)
            results = analyze_group(arr, cubes["truth"], hz)
            results["tilt_gain"] *= (TILTS[1]-TILTS[0])/(tilts[1]-tilts[0])
            errors = abs(arr-cubes["truth"])
            results["matched_mae"] = float(errors[:,:,:,f0.index(target)].mean())
            results["cross_mae"] = float(np.delete(errors,f0.index(target),axis=3).mean())
            groups[target][k] = results
    mean = {k:{stat:float(np.mean([r[k][stat] for r in groups.values()])) for stat in results}
            for k, results in groups[f0[0]].items()}
    return dict(scores=mean, targets=groups)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a fresh path")
    dev = exact(F0, PEAKS, TILTS, SEEDS)
    stress = exact((110,150,240,390,460,550), ((320,1310,3090),(480,2220,3260),(850,1390,2910)),
                   (-9,-5), (217,313))
    for dataset in (dev,stress):
        for k,r in dataset["scores"].items():
            print(k, *(round(r[s],4) for s in ("source_sd_db","matched_mae","cross_mae",
                                                "shape_contrast_error_db","tilt_gain_abs_error")))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as stream:
        json.dump(dict(original=dev,stress=stress),stream,indent=2,allow_nan=False)
