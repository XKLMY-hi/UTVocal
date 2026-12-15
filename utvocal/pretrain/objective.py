"""Residual supervision, measured separately from the complete rendered waveform."""
import torch
from torch import nn
import torch.nn.functional as F

from .. import bandwidth
from ..analysis_v2 import LIMITS, PITCH
from ..dsp import BINS
from ..v2 import silence_gate


class Objective(nn.Module):
    def __init__(self):
        super().__init__()
        self.sizes = (256, 1024, 4096)
        for size in self.sizes:
            self.register_buffer(f"win{size}", torch.hann_window(size))
        mask = torch.zeros(BINS, len(LIMITS)-1)
        for i, (lo, hi) in enumerate(zip(LIMITS[:-1], LIMITS[1:])):
            mask[lo:hi, i] = 1.
        self.register_buffer("bands", mask)

    def spectral(self, y, truth):
        """Every crop counts equally. A floor limits the influence of near-silence."""
        convergence = logarithmic = 0.
        for n in self.sizes:
            mag = torch.stft(torch.cat((y, truth)), n, n//4, window=getattr(self, f"win{n}"),
                             normalized=True, return_complex=True, pad_mode="constant").abs()
            a, b = mag.chunk(2)
            num = (a-b).square().mean((1, 2)).clamp_min(1e-12).sqrt()
            den = b.square().mean((1, 2)).clamp_min(1e-8).sqrt()
            convergence = convergence + (num/den).mean()
            logarithmic = logarithmic + (torch.log1p(1000*a)-torch.log1p(1000*b)).abs().mean()
        return convergence/len(self.sizes), logarithmic/len(self.sizes)

    def energy(self, model, y, truth):
        mag = model.spectrum(torch.cat((y, truth))).abs()
        a, b = (mag.square()@self.bands).chunk(2)
        floor = 1e-9 + .001*b.mean(1, keepdim=True)
        return F.smooth_l1_loss((a+floor).log()*.5, (b+floor).log()*.5, beta=.25)

    @staticmethod
    def corrupt(z, rng, clip_dropout):
        error = torch.randn(z.shape, generator=rng, device=z.device)
        keep = torch.rand((*z.shape[:2], 1), generator=rng, device=z.device) > .035
        if clip_dropout:
            # Independent of error, isolated holes and decoder noise, so all
            # three stay identical across matched training runs.
            other = torch.Generator(device=z.device).manual_seed(rng.initial_seed() ^ 0x569E3DAD)
            keep = keep & (torch.rand((len(z),1,1),generator=other,device=z.device) >= clip_dropout)
        return (z+.015*error)*keep

    def forward(self, model, wave, p, rng, *, regularize, bf16=False, clip_dropout=0.):
        # The carrier has no trainable parameters. Its unaligned phase does not
        # belong in the residual's waveform target. Validate the full sum separately.
        source = model.spectrum(wave)
        target = model.synthesize(source*model.support(p))
        with torch.autocast(wave.device.type, enabled=bf16, dtype=torch.bfloat16):
            z = model.encode_spectrum(source, p)
            latent = self.corrupt(z,rng,clip_dropout) if regularize else z
            free, stochastic = model.predict(latent, p)
        noise = torch.randn(wave.shape, generator=rng, device=wave.device)
        pred = model.synthesize(free+stochastic*model.spectrum(noise))
        sc, log = self.spectral(pred, target)
        band = self.energy(model, pred, target)
        # Regress aligned coherent detail, without forcing random noise to match phase.
        aligned = model.synthesize(free)
        denom = target.abs().mean(1).clamp_min(1e-4)
        time = ((aligned-target).abs().mean(1)/denom).mean()
        z2 = z.square().mean()
        loss = sc+log+.5*band+.65*time+.0005*z2
        return dict(loss=loss, convergence=sc, log=log, bands=band, waveform=time, z2=z2)

    @torch.no_grad()
    def validation(self, model, wave, p, seed, *, split_high=False):
        rng = torch.Generator(device=wave.device).manual_seed(seed)
        source = model.spectrum(wave)
        z = model.encode_spectrum(source, p)
        reference = model.synthesize(source*model.support(p))
        noise = torch.randn(wave.shape, generator=rng, device=wave.device)
        q = model.carrier.quadrature(model.carrier.analyze_phase(wave, p))
        tone = model.carrier(p, p[..., PITCH:PITCH+1], q)
        gate = F.interpolate(silence_gate(p).transpose(1, 2), size=wave.shape[1],
                             mode="linear", align_corners=False).squeeze(1)
        results = {}
        share = bandwidth.analyze(source) if split_high else None
        for name, latent in (("full", z), ("muted", torch.zeros_like(z))):
            spec = model.residual(latent, p, noise)
            if share is not None:
                spec = bandwidth.restore(model, spec, p, share)
            residual = model.synthesize(spec)
            y = (residual+tone)*gate
            sc, log = self.spectral(y, wave)
            energy = self.energy(model, y, wave)
            results[name] = sc+log+.5*energy
            rsc, rlog = self.spectral(residual, reference)
            results["residual_"+name] = rsc+rlog+.5*self.energy(model, residual, reference)
            if name == "full":
                results.update(convergence=sc, log=log, bands=energy, peak=y.abs().max())
        return results
