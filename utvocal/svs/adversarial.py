"""Full waveform losses. No sample-aligned phase target or teacher oscillator."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

from . import precision


@dataclass(frozen=True)
class CriticConfig:
    width: int = 24
    periods: tuple = (2,3,5,7,11)
    transforms: tuple = (512,1024,2048)

    def __post_init__(self):
        for k,options in (("periods",(2,3,5,7,11,13,17)),("transforms",(256,512,1024,2048,4096))):
            v = getattr(self,k)
            if (not isinstance(v,(tuple,list)) or not v or len(v)!=len(set(v))
                    or any(type(n)!=int or n not in options for n in v)):
                raise ValueError("Invalid wave discriminator scales")
            object.__setattr__(self,k,tuple(v))
        if type(self.width)!=int or self.width not in (4,8,12,16,24,32,48):
            raise ValueError("Invalid critic width")


class Spectral(nn.Module):
    """Matched windows, logarithmic magnitude and loudness-normalized distance."""
    def __init__(self,sizes=(256,1024,4096)):
        super().__init__()
        self.sizes = sizes
        for n in sizes:
            self.register_buffer(f"window{n}",torch.hann_window(n))

    def forward(self,predicted,target):
        if (predicted.shape!=target.shape or predicted.ndim!=2
                or predicted.shape[1]<max(self.sizes)):
            raise ValueError("Need matched waveforms spanning at least one long window")
        audio = torch.cat((predicted,target)).float()
        terms = []
        for n in self.sizes:
            window = getattr(self,f"window{n}")
            z = torch.stft(audio,n,n//4,window=window,return_complex=True,normalized=True,
                           pad_mode="constant").abs()
            a,b = z.chunk(2)
            err = (a-b).square().mean((1,2)).clamp_min(1.e-12).sqrt()
            amp = b.square().mean((1,2)).clamp_min(1.e-7).sqrt()
            # Independent per-frame energy in short time windows protects stops and rests.
            envelope = (a.square().sum(1)+1.e-6).log()-(b.square().sum(1)+1.e-6).log()
            log = ((a*1000.).log1p()-(b*1000.).log1p()).abs().mean()
            terms.append(torch.stack(((err/amp).mean(),log,.5*envelope.abs().mean())))
        sc,log,rms = torch.stack(terms).mean(0).unbind()
        return dict(spectral=sc+log+.35*rms,convergence=sc,log=log,envelope=rms)


class Discriminator(nn.Module):
    def __init__(self,width,*,period=0,size=0):
        super().__init__()
        self.period = period
        self.size = size
        if bool(period)==bool(size):
            raise ValueError("Use exactly one discriminator clock")
        def layer(c,d,k,stride=(1,1)):
            pad = tuple(n//2 for n in k)
            return weight_norm(nn.Conv2d(c,d,k,stride=stride,padding=pad))
        if period:
            channels = (1,width,4*width,8*width,12*width,12*width)
            blocks = [layer(c,d,(5,1),(3,1) if i<4 else (1,1))
                      for i,(c,d) in enumerate(zip(channels,channels[1:]))]
            final = layer(channels[-1],1,(3,1))
        else:
            self.register_buffer("window",torch.hann_window(size))
            channels = (1,width,2*width,3*width,4*width,4*width)
            blocks = [layer(c,d,(5,3),(2,2) if i<4 else (1,1))
                      for i,(c,d) in enumerate(zip(channels,channels[1:]))]
            final = layer(channels[-1],1,(3,3))
        self.blocks = nn.ModuleList(blocks)
        self.head = final

    def forward(self,audio,kind):
        if self.period:
            x = F.pad(audio,(0,-audio.shape[-1]%self.period)).reshape(len(audio),1,-1,self.period)
        else:
            z = torch.stft(audio.float(),self.size,self.size//4,window=self.window,
                           normalized=True,pad_mode="constant",return_complex=True)
            x = (1000.*z.abs()).log1p()[:,None]
        outputs = []
        with precision.context(audio.device,kind):
            for block in self.blocks:
                x = F.leaky_relu(block(x),.1)
                outputs.append(x)
            logits = self.head(x)
        return logits.float(),outputs


class Critics(nn.Module):
    def __init__(self,config):
        super().__init__()
        layers = [Discriminator(config.width,period=k) for k in config.periods]
        layers += [Discriminator(config.width,size=k) for k in config.transforms]
        self.layers = nn.ModuleList(layers)

    def objective(self,real,fake,*,kind="fp32",save_reference=False):
        x = torch.cat((real.detach(),fake.detach()))
        losses,reference = [],[]
        for disc in self.layers:
            logits,features = disc(x,kind)
            pos,neg = logits.chunk(2)
            losses.append((1.-pos).relu().mean()+(1.+neg).relu().mean())
            if save_reference:
                # No batch normalization, dropout or update between the two passes.
                reference.append([v[:len(real)].detach() for v in features])
        value = torch.stack(losses).mean()
        return (value,reference) if save_reference else value

    def match(self,real,fake,*,kind="fp32",reference=None):
        if any(p.requires_grad for p in self.parameters()):
            raise ValueError("Freeze discriminator parameters before generator matching")
        similarity,judgement = [],[]
        for i,disc in enumerate(self.layers):
            if reference is None:
                with torch.no_grad():
                    _,ref = disc(real,kind)
            else:
                ref = reference[i]
            score,gen = disc(fake,kind)
            judgement.append(-score.mean())
            diffs = []
            for a,b in zip(ref,gen,strict=True):
                # Normalize per hidden layer so neither audio nor STFT units dominate.
                scale = a.float().abs().mean().clamp_min(.02)
                diffs.append((a.float()-b.float()).abs().mean()/scale)
            similarity.append(torch.stack(diffs).mean())
        return dict(adversarial=torch.stack(judgement).mean(),features=torch.stack(similarity).mean())
