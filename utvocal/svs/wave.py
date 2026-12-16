"""48 kHz neural source-filter vocoder with explicit oscillator phase.

All periodic and diffuse filters are predicted. Only the final target F0
drives excitation. There is no recorded spectrum or phase input at runtime.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F

from .. import analysis_v2 as ac
from ..dsp import BINS,FFT,HOP,SR,SpectralTransform,expand
from ..expression import TENSION,PRESSURE,GENDER,BREATH
from ..v2 import interpolate


@dataclass(frozen=True)
class FilterConfig:
    width: int = 384
    depth: int = 10
    expansion: int = 3

    def __post_init__(self):
        if (type(self.width)!=int or self.width not in (32,64,96,128,192,256,320,384,448,512)
                or type(self.depth)!=int or not 1<=self.depth<=18
                or type(self.expansion)!=int or not 1<=self.expansion<=6):
            raise ValueError("Invalid filter architecture")


class Temporal(nn.Module):
    """Frame-rate residual convolution with a gated channel mixer."""
    def __init__(self,width,hidden,dilation,scale):
        super().__init__()
        self.norm = nn.LayerNorm(width,eps=1.e-5)
        self.time = nn.Conv1d(width,width,7,padding=3*dilation,dilation=dilation,groups=width)
        self.gate = nn.Linear(width,hidden*2)
        self.end = nn.Linear(hidden,width)
        self.scale = nn.Parameter(torch.full((width,),scale))

    def forward(self,x):
        z = self.time(self.norm(x).transpose(1,2)).transpose(1,2)
        v,g = self.gate(z).chunk(2,dim=-1)
        return x+self.scale*self.end(v*F.silu(g))


def pulse(hz,phase):
    """Band-limited pulse train, exactly one period per cycle of integrated F0.

    Sum harmonic cosines in closed form. The last harmonic is faded in at
    the cutoff. Work scales with audio duration, independent of pitch.
    """
    if hz.ndim!=3 or hz.shape[-1]!=1 or phase.shape!=(len(hz),1):
        raise ValueError("Expected a single pitch trajectory per voice")
    instantaneous = expand(hz.float(),hz.shape[1]*HOP)[...,0].clamp(20.,.45*SR)
    cycles = (instantaneous.double().cumsum(1)/SR+phase.double()).remainder(1.)
    position = (cycles-cycles.round()).float()
    limit = (.46*SR/instantaneous).clamp_min(1.)
    count = (limit.floor()-1).clamp_min(1.)
    size = 2*count+1
    kernel = .5*(size*torch.sinc(size*position)/torch.sinc(position)-1)
    extra = (limit-count-1).clamp(0,1)
    kernel = kernel+extra*torch.cos(2*math.pi*(count+1)*position)
    return kernel*torch.rsqrt(.5*(count+extra.square()))


def minimum_phase(log_amplitude):
    """Causal real cepstral factor, including the DC and Nyquist terms once."""
    c = torch.fft.irfft(log_amplitude.float(),n=FFT)
    causal = F.pad(torch.cat((c[...,:1],2*c[...,1:FFT//2],c[...,FFT//2:FFT//2+1]),-1),
                   (0,FFT//2-1))
    return torch.fft.rfft(causal,n=FFT).imag


def warp(mag,position):
    position = position.clamp(0,BINS-1)
    i = position.long()
    return torch.lerp(mag.gather(-1,i),mag.gather(-1,(i+1).clamp_max(BINS-1)),position-i)


def random_sources(p,generator,*,training):
    device = p.device
    white = torch.randn((len(p),p.shape[1]*HOP),device=device,generator=generator)
    phase = (torch.rand((len(p),1),device=device,generator=generator) if training
             else torch.zeros((len(p),1),device=device))
    return white,phase


class Generator(SpectralTransform):
    def __init__(self,config=FilterConfig()):
        super().__init__()
        self.config = config
        w = config.width
        self.stem = nn.Linear(ac.PITCH+2,w)
        self.blocks = nn.Sequential(*(Temporal(w,config.expansion*w,(1,2,4,8)[i%4],1./math.sqrt(config.depth))
                                      for i in range(config.depth)))
        self.end = nn.Sequential(nn.LayerNorm(w),nn.Linear(w,4*BINS))
        nn.init.normal_(self.end[-1].weight,std=.035/math.sqrt(w))
        nn.init.zeros_(self.end[-1].bias)
        self.register_buffer("hz",torch.arange(BINS,dtype=torch.float32)*(SR/FFT))
        self.register_buffer("knots",torch.tensor(ac.KNOTS,dtype=torch.float32))
        widths = torch.diff(torch.tensor(ac.LIMITS))
        self.register_buffer("index",torch.arange(len(widths)).repeat_interleave(widths))
        self.register_buffer("band_scale",torch.sqrt((FFT/2.)/widths.float()))
        self.register_buffer("shelf",((self.hz-5200)/1400).clamp(0,1))
        self.register_buffer("rolloff",((23600-self.hz)/1800).clamp(.001,1.))

    def predict(self,p,cents,*,bf16=False):
        # Neither measured pitch nor absolute singer labels enter these features.
        v = p[...,ac.STRENGTH:ac.STRENGTH+1]*p[...,ac.ACTIVE:ac.ACTIVE+1]
        level = p[...,:1]
        x = torch.cat(((level+.55).clamp(-2.,1.),v*2-1,p[...,2:3]*3,
                       (p[...,ac.ENV]+.55)*2.,(p[...,ac.BANDS]-level+.55)*2.,
                       p[...,ac.FLAT]*2.-1.,(cents/1800.).clamp(-2,2)*v,v.square()),-1)
        with torch.autocast(device_type=p.device.type,enabled=bf16,dtype=torch.bfloat16):
            y = self.end(self.blocks(self.stem(x)))
        return y.float().chunk(4,-1)

    def priors(self,p):
        # Expected gain of a white spectrum with the requested per-band energy.
        bands = torch.softmax(10.*(p[...,ac.BANDS]-p[...,:1]),-1)
        colored = (bands.clamp_min(1.e-12).sqrt()*self.band_scale).index_select(-1,self.index)
        # The harmonic prior is sampled on a continuous frequency axis, before
        # multiplication by an excitation with the requested harmonic spacing.
        grid = self.hz[:144].expand(*p.shape[:2],-1)
        response = interpolate(p[...,ac.ENV]*5.,self.knots,grid).exp()
        response = F.normalize(response,dim=-1)*math.sqrt(FFT/2)
        harmonic = torch.cat((response,colored[...,144:]),-1)
        return torch.lerp(harmonic,colored,self.shelf),colored

    def gesture(self,h,n,f0,v,fx):
        if fx.enabled[GENDER]:
            pos = self.hz/(SR/FFT)/torch.exp2(.13*fx.col(GENDER))
            h,n = warp(h,pos),warp(n,pos)
        if fx.enabled[PRESSURE]:
            order = self.hz/f0
            pair = ((1.-abs(order-2.)*2.).clamp_min(0.)-(1.-abs(order-1.)*2.).clamp_min(0.))
            h = h*torch.exp((2.5*math.log(10.)/20.)*fx.col(PRESSURE)*pair)
        if fx.enabled[TENSION]:
            lift = ((self.hz-1300.)/2300.).clamp(0,1)*(self.hz>2.25*f0)
            tilt = torch.exp(math.log(10.)/20.*fx.col(TENSION)*lift*(3.5+2.*fx.attack))
            h,n = h*tilt,n*tilt
        if fx.enabled[BREATH]:
            air = fx.col(BREATH)*v.square()
            band = ((self.hz-250.)/800.).clamp(0,1)*((6800.-self.hz)/1200.).clamp(0,1)
            n = n*torch.exp(air*1.1)+.12*air.clamp_min(0)*h*band
        return h,n

    def forward(self,p,cents,white,phase,*,gesture=None,bf16=False):
        if (p.ndim!=3 or p.shape[-1]!=ac.CHANNELS or not p.shape[1]
                or cents.shape!=p.shape[:2]+(1,) or white.shape!=(len(p),p.shape[1]*HOP)):
            raise ValueError("Expected 200 Hz aligned controls, pitch and 48 kHz noise")
        p,cents = p.float(),cents.float()
        f0 = (440.*torch.exp2(cents/1200.)).clamp(20.,.45*SR)
        voice = p[...,ac.STRENGTH:ac.STRENGTH+1]*p[...,ac.ACTIVE:ac.ACTIVE+1]
        source = self.spectrum(pulse(f0,phase))
        noise = self.spectrum(white.float())
        h,n = self.priors(p)
        high,air,ratio,angle = self.predict(p,cents,bf16=bf16)
        # A bounded log-gain correction and frequency-dependent periodic share.
        # The carrier goes exactly to zero in unvoiced frames.
        periodic = torch.sigmoid(4.8-4.5*self.shelf+ratio)
        mix = voice.square()*periodic
        h = h*voice*periodic.clamp_min(1.e-7).sqrt()*torch.exp(3.*torch.tanh(high/3.))
        n = n*(1.-mix).clamp_min(1.e-5).sqrt()*torch.exp(3.*torch.tanh(air/3.))
        if gesture is not None:
            h,n = self.gesture(h,n,f0,voice,gesture)
        # A source-filter phase prior avoids forcing all partials to zero phase.
        # Learn a bounded phase residual without ever supervising absolute phase.
        rotation = minimum_phase(h.clamp_min(1.e-4).log())+math.pi*torch.tanh(angle)
        shaped = source*torch.polar(h,rotation)+noise*n
        gain = torch.exp(5.*p[...,:1].clamp(-3.,0.))
        y = self.synthesize(shaped*(self.rolloff*gain))
        y = y*expand(((gain-1.e-5)/9.e-5).clamp(0,1),y.shape[1]).squeeze(-1)
        return y if gesture is None else gesture.finish(y)

    @torch.inference_mode()
    def synthesize_controls(self,p,cents,*,seed=421,gesture=None):
        if type(seed)!=int or not 0<=seed<2**63:
            raise ValueError("Expected a reproducible synthesis seed")
        rng = torch.Generator(device=p.device).manual_seed(seed)
        y = self(p,cents,*random_sources(p,rng,training=False),gesture=gesture)
        if not torch.isfinite(y).all():
            raise ValueError("Nonfinite neural synthesis")
        return y
