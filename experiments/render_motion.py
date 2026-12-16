"""Differentiable 48 kHz calibration path, used only by the response study.

A single vowel envelope, mean level, band profile and periodicity are used
over a whole crop. The input pitch is a known analysis condition only. Frame
motion is supplied by a frozen generative flow and the trainable response.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch
from torch import nn
from torch.nn import functional as F

from utvocal import analysis_v2 as ac
from utvocal.dsp import SR,HOP,FFT
from utvocal.svs import balance,nuance as nu


MARGIN = 6
LAGS = (1,2,4,8,16,28)
FAMILIES = ("level","env","brightness")


def at(x,position):
    x0 = position.clamp(0,x.shape[-1]-1)
    left = x0.long()
    right = (left+1).clamp_max(x.shape[-1]-1)
    return torch.lerp(x.gather(-1,left),x.gather(-1,right),x0-left)


def zero_gain(x):
    return x-x.mean(-1,keepdim=True)


def kernels(n,small,large,mode):
    def smooth(scale):
        return gaussian_filter1d(np.eye(n),scale,axis=0,mode=mode)
    return torch.tensor(smooth(small)-smooth(large),dtype=torch.float32)


def align(bands,envelope,weight,basis,groups):
    """Differentiable low-band power conservation used in the partial balance mode."""
    old = bands[...,:6]*10.
    power = (10.*(envelope@basis)).exp()@groups
    logtotal = old.logsumexp(-1,keepdim=True)
    proposal = power.clamp_min(1.e-20).log()
    mix = old+weight*(proposal-proposal.logsumexp(-1,keepdim=True)+logtotal-old)
    low = (mix-mix.logsumexp(-1,keepdim=True)+logtotal)/10.
    return torch.cat((low,bands[...,6:]),dim=-1)


class Acoustic(nn.Module):
    def __init__(self):
        super().__init__()
        def add(name,tensor):
            self.register_buffer(name,tensor,persistent=False)
        add("contour",kernels(nu.HOLD,.75,18.,"nearest"))
        add("scale",torch.as_tensor(nu.SIGMA/nu.tr.DB))
        add("basis",torch.as_tensor(balance.BASIS))
        add("groups",F.one_hot(torch.as_tensor(np.searchsorted(ac.EDGES[1:6],balance.GRID)),6).float())
        d = torch.arange(nu.HOLD,dtype=torch.float32)+.5
        add("ramp",torch.minimum(d,nu.HOLD-d)[None,:,None]/7.)

    def controls(self,original,raw):
        if original.shape[1:]!=(nu.HOLD,ac.CHANNELS) or raw.shape!=original.shape[:2]+(nu.C,):
            raise ValueError("Unexpected voiced crop dimensions")
        avg = original.mean(1,keepdim=True)
        reliability = avg[...,ac.STRENGTH:ac.STRENGTH+1]
        u = torch.minimum(self.ramp,(reliability-.65)/.28).clamp(0.,1.)
        taper = u*u*(3.-2.*u)
        z = (self.contour@raw).clamp(-3.,3.)
        z = torch.cat((z[...,:1],zero_gain(z[...,nu.SHAPE]),z[...,nu.BAND]),-1)
        z = z-(z*taper).sum(1,keepdim=True)/taper.sum(1,keepdim=True).clamp_min(.01)
        def close(x):
            return x/(x.abs().amax((1,2),keepdim=True)/3.).clamp_min(1.)
        delta = torch.cat([close(z[...,j]) for j in (slice(0,1),nu.SHAPE,nu.BAND)],-1)*taper*self.scale
        level = torch.minimum(avg[...,:1]+delta[...,:1],avg[...,:1].clamp_min(-.12))
        env = avg[...,ac.ENV]+delta[...,nu.SHAPE]
        env = (env-env.amax(-1,keepdim=True)).clamp(-ac.LOG_SPAN/5.,0.)
        rel = avg[...,ac.BANDS]-avg[...,:1]+F.pad(delta[...,nu.BAND],(0,6))
        bands = rel-(rel*10.).logsumexp(-1,keepdim=True)/10.+level
        bands = align(bands,env,.5*((reliability-.65)/.30).clamp(0.,1.),self.basis,self.groups)
        onset = F.pad(bands.diff(dim=1).relu().mean(-1,keepdim=True),(0,0,1,0))
        def expand(t):
            return t.expand(-1,nu.HOLD,-1)
        # The waveform model receives pitch separately. Never feed a reference
        # trajectory into its feature channels.
        return torch.cat((level,expand(reliability),onset,env,bands,expand(avg[...,ac.FLAT]),
                          torch.zeros_like(level),torch.ones_like(level)),dim=-1)


class Meter(nn.Module):
    """Use supplied harmonics for analysis only. Re-track F0 in the autonomous benchmark."""
    def __init__(self):
        super().__init__()
        def add(name,tensor):
            self.register_buffer(name,tensor,persistent=False)
        add("small",torch.hann_window(FFT))
        add("large",torch.hann_window(ac.WINDOW))
        add("knots",torch.tensor(ac.KNOTS,dtype=torch.float32))
        add("partial",torch.arange(1,97,dtype=torch.float32))
        add("modulation",kernels(nu.HOLD,3.,10.,"nearest"))
        add("floor",torch.tensor([.06,.22,.2],dtype=torch.float32)[:,None])

    def actual(self,p):
        e = p[...,ac.BANDS]*10.
        tilt = e[...,3:6].logsumexp(-1)-e[...,:2].logsumexp(-1)
        return (p[...,ac.LEVEL:ac.LEVEL+1]*nu.tr.DB,
                zero_gain(p[...,ac.ENV])*nu.tr.DB,tilt[...,None]*nu.tr.DB/10.)

    def generated(self,audio,f0):
        if audio.ndim!=2 or audio.shape[1]!=nu.HOLD*HOP or f0.shape!=(*audio.shape[:1],nu.HOLD,1):
            raise ValueError("Require generated waveforms and their excitation condition")
        pad = (ac.WINDOW-HOP)//2
        w = F.pad(audio,(pad,pad)).unfold(1,ac.WINDOW,HOP)
        shift = (ac.WINDOW-FFT)//2
        spec = torch.fft.rfft(w[...,shift:shift+FFT]*self.small)
        power = spec.abs().square()*(2./(FFT*self.small.square().sum()))
        total = power.sum(-1)-.5*(power[...,0]+power[...,-1])
        level = (total+1.e-12).log()*(nu.tr.DB/10.)
        high = power[...,ac.LIMITS[3]:ac.LIMITS[6]].sum(-1)
        low = power[...,:ac.LIMITS[2]].sum(-1)-.5*power[...,0]
        # A small, level-relative floor avoids exploding gradients in a trough.
        tilt = ((high+total*1.e-6+1.e-12).log()-(low+total*1.e-6+1.e-12).log())*nu.tr.DB/10.
        large = torch.fft.rfft(w*self.large,n=ac.NFFT).abs()
        hz = 440.*torch.exp2(f0/1200.)
        harmonics = at(large,hz*self.partial*ac.NFFT/SR)
        env = at((harmonics+1.e-5).log(),self.knots/hz-1.)
        env = (env-env.amax(-1,keepdim=True)).clamp(-ac.LOG_SPAN,0.)
        return level[...,None],zero_gain(env)*(nu.tr.DB/5.),tilt[...,None]

    def measures(self,values,guide):
        def change(x):
            y = x[:,MARGIN:-MARGIN]
            return torch.stack([(y[:,j:]-y[:,:-j]).abs().mean((1,2)) for j in LAGS],1)
        lags = torch.stack([change(v) for v in values],1)
        amp = (self.modulation@values[0])[:,MARGIN:-MARGIN,0]
        cue = (self.modulation@guide[...,None])[:,MARGIN:-MARGIN,0]
        corr = (amp*cue).sum(1)/(amp.norm(dim=1)*cue.norm(dim=1)).clamp_min(.01)
        return lags,corr,amp.square().mean(1).clamp_min(1.e-6).sqrt()

    def error(self,true,fake):
        a,b = ((v[0]+self.floor).log() for v in (true,fake))
        # Match both conditional averages and spread. No target waveform phase.
        direct = (a-b).abs().mean()
        center = (a.mean(0)-b.mean(0)).square().mean()
        distance = (a.sort(0).values-b.sort(0).values).square().mean()
        power = ((true[2]+.1).log().mean()-(fake[2]+.1).log().mean()).square()
        coupling = (true[1].mean()-fake[1].mean()).square()
        return .16*direct+.46*center+.38*distance+.16*power+.13*coupling
