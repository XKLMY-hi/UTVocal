"""Versioned, standalone 48 kHz V2 packets and local inference."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import analysis_v2 as ac
from . import bandwidth, mixed, resampling, upper_pitch
from .dsp import HOP, expand
from .inference import STRIDE, control_curve
from .provenance import sha256
from .v2 import EditableCodec, FORMAT, ModelConfig, PHASE_ORDERS


PACKET = "utvocal.packet.v2"


@dataclass(frozen=True)
class V2Packet:
    frames: np.ndarray
    z: np.ndarray
    samples: int
    checkpoint: str
    mode: str
    angles: np.ndarray | None = None
    floor: np.ndarray | None = None
    upper_share: np.ndarray | None = None
    upper_periodic: np.ndarray | None = None

    def validate(self):
        blocks = (self.samples+STRIDE-1)//STRIDE
        if self.samples <= 0 or self.frames.shape != (blocks*4, ac.CHANNELS):
            raise ValueError("Corrupt V2 frame count")
        if self.z.ndim != 2 or self.z.shape[0] != blocks or not 1 <= self.z.shape[1] <= 1024:
            raise ValueError("Corrupt V2 latent shape")
        for x in (self.frames, self.z):
            if x.dtype != np.float32 or not np.isfinite(x).all():
                raise ValueError("Expected finite float32 features")
        p = self.frames
        if (not np.isin(p[:, ac.ACTIVE], [0, 1]).all() or np.any(np.abs(p[:, ac.PITCH]) > 6900)
                or (p[:, ac.STRENGTH] < 0).any() or (p[:, ac.STRENGTH] > p[:, ac.ACTIVE]).any()
                or np.max(p[:, ac.BANDS]) > 2 or np.max(p[:, ac.LEVEL]) > 2):
            raise ValueError("Invalid acoustic controls")
        if self.mode not in ("auto", "mixed", "material") or (self.mode == "material" and p[:, ac.ACTIVE].any()):
            raise ValueError("Invalid V2 material mode")
        if (self.mode == "mixed") != (self.floor is not None):
            raise ValueError("Mixed packets must include diffuse power")
        if self.floor is not None:
            f = self.floor
            if (f.shape != (blocks*4, mixed.DIM) or f.dtype != np.float32 or not np.isfinite(f).all()
                    or (f < 0).any() or (f > np.exp(10*p[:,mixed.BANDS])*.981).any()
                    or f[p[:,ac.ACTIVE] == 0].any()):
                raise ValueError("Invalid V2 diffuse power")
        if self.angles is not None:
            a = self.angles
            if (self.mode == "material" or a.shape != (blocks, PHASE_ORDERS)
                    or a.dtype != np.float32 or not np.isfinite(a).all() or abs(a).max() > np.pi+1e-5):
                raise ValueError("Corrupt V2 phase references")
        if self.upper_share is not None:
            share = self.upper_share
            if (share.shape != (blocks,) or share.dtype != np.float32 or not np.isfinite(share).all()
                    or (share < 0).any() or (share > 1).any()):
                raise ValueError("Invalid upper-band power ratio")
        if self.upper_periodic is not None:
            amount = self.upper_periodic
            if (self.mode=="material" or amount.shape not in
                    ((blocks*4,upper_pitch.DIM),(blocks*4,upper_pitch.LEGACY_DIM))
                    or amount.dtype!=np.float32 or not np.isfinite(amount).all()
                    or (amount < 0).any() or (amount > p[:,ac.STRENGTH,None]).any()):
                raise ValueError("Invalid high-band periodicity")

    def save(self, path):
        self.validate()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as file:
            extra = {} if self.angles is None else {"angles":self.angles}
            if self.floor is not None:
                extra.update(floor=self.floor, mixed_version=mixed.VERSION)
            if self.upper_share is not None:
                extra.update(upper_share=self.upper_share, upper_version=bandwidth.VERSION)
            if self.upper_periodic is not None:
                version = (upper_pitch.VERSION if self.upper_periodic.shape[-1]==upper_pitch.DIM
                           else upper_pitch.LEGACY_VERSION)
                extra.update(upper_periodic=self.upper_periodic,pitch_version=version)
            np.savez(file, format=PACKET, frames=self.frames, z=self.z, samples=self.samples,
                     checkpoint=self.checkpoint, mode=self.mode, **extra)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as state:
            if state["format"].item() != PACKET:
                raise ValueError("Unsupported packet for V2")
            if "floor" in state and ("mixed_version" not in state or state["mixed_version"].item() != mixed.VERSION):
                raise ValueError("Unsupported mixed-voice analysis version")
            if (("upper_share" in state) != ("upper_version" in state)
                    or ("upper_share" in state and state["upper_version"].item() != bandwidth.VERSION)):
                raise ValueError("Unsupported upper-band analysis version")
            high = state.get("upper_periodic")
            versions = {upper_pitch.DIM:upper_pitch.VERSION,upper_pitch.LEGACY_DIM:upper_pitch.LEGACY_VERSION}
            if ((high is not None)!=("pitch_version" in state) or
                    (high is not None and (high.ndim!=2 or versions.get(high.shape[1])!=state["pitch_version"].item()))):
                raise ValueError("Unsupported high-band pitch version")
            packet = cls(state["frames"], state["z"], int(state["samples"].item()),
                         state["checkpoint"].item(), state["mode"].item(), state.get("angles"),
                         state.get("floor"),state.get("upper_share"),high)
        packet.validate()
        return packet


class V2Codec:
    packet_type = V2Packet

    def __init__(self, checkpoint: Path, device="cpu", *, mode="auto", state=None, split_high=None,
                 retune_upper=False):
        if mode not in ("auto", "mixed", "material"):
            raise ValueError("Use auto, mixed or material analysis")
        self.checkpoint = sha256(checkpoint)
        if state is None:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state.get("format") != FORMAT:
            raise ValueError("Expected V2 best.pt or last.pt inference weights")
        self.provenance = state["provenance"]
        self.resampler = self.provenance.get("resampler")
        if self.resampler not in (None, resampling.VERSION):
            raise ValueError("Unsupported training resampler")
        self.step = state["step"]
        self.device = torch.device(device)
        self.mode = mode
        self.analysis = self.provenance["recipe"].get("analysis", ac.VERSION)
        if self.analysis not in ac.VERSIONS:
            raise ValueError("Unsupported checkpoint analysis version")
        self.cache_tag = f"{self.analysis}:{mode}"
        if self.resampler:
            self.cache_tag += ":"+self.resampler
        if self.mode == "mixed":
            self.cache_tag += ":"+mixed.VERSION
        self.split_high = self.provenance["recipe"].get("split_high", False) if split_high is None else split_high
        if type(self.split_high) is not bool:
            raise ValueError("Expected a boolean upper-band option")
        if self.split_high:
            self.cache_tag += ":"+bandwidth.VERSION
        if type(retune_upper) is not bool or (retune_upper and mode=="material"):
            raise ValueError("High-band retuning requires pitched sources")
        self.retune_upper = retune_upper
        if retune_upper:
            self.cache_tag += ":"+upper_pitch.VERSION
        with torch.random.fork_rng(devices=[]):
            self.model = EditableCodec(ModelConfig(**self.provenance["recipe"]["model"]))
        self.model.load_state_dict(state["model"])
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def encode(self, samples):
        x = np.asarray(samples, np.float32)
        if x.ndim != 1 or not len(x):
            raise ValueError("Expected nonempty mono audio")
        padded = np.pad(x, (0, -len(x)%STRIDE))
        p = ac.analyze(padded, "auto" if self.mode == "mixed" else self.mode, version=self.analysis)
        floor = None
        if self.mode == "mixed":
            p, floor = mixed.analyze(padded, p, version=self.analysis)
        wave = torch.from_numpy(padded).to(self.device)[None]
        params = torch.from_numpy(p).to(self.device)[None]
        spectrum = self.model.spectrum(wave)
        z = self.model.encode_spectrum(spectrum, params)
        share = bandwidth.analyze(spectrum)[0].cpu().numpy() if self.split_high else None
        angles = None
        if self.mode != "material" and self.model.carrier.anchored:
            angles = self.model.carrier.analyze_phase(wave, params)[0].cpu().numpy()
        high = upper_pitch.analyze(padded,p) if self.retune_upper else None
        packet = V2Packet(p,z[0].cpu().numpy(),len(x),self.checkpoint,self.mode,angles,floor,share,high)
        packet.validate()
        return packet

    def tensors(self, packet):
        if not isinstance(packet, V2Packet):
            raise ValueError("V2 requires a V2 packet")
        packet.validate()
        if packet.checkpoint != self.checkpoint or packet.z.shape[1] != self.model.config.latent:
            raise ValueError("V2 checkpoint mismatch")
        if (packet.angles is not None) != (self.model.carrier.anchored and packet.mode != "material"):
            raise ValueError("Incorrect phase reference for this model")
        return (torch.tensor(packet.frames, device=self.device)[None],
                torch.tensor(packet.z, device=self.device)[None])

    def quadrature(self, packet):
        if packet.angles is None:
            return None
        return self.model.carrier.quadrature(torch.tensor(packet.angles, device=self.device)[None])

    def upper(self, packet):
        if packet.upper_periodic is None:
            return None
        return torch.tensor(packet.upper_periodic,device=self.device)[None]

    def render(self,residual,p,target,q,upper,seed=421,*,gesture=None):
        spec = upper_pitch.retune(self.model,p,residual,target,upper,seed)
        if gesture is not None:
            spec = gesture.breath(self.model,spec,p,upper,seed)
        audio = self.model.render(spec,p,target,q,gesture=gesture)
        audio = upper_pitch.crossover(self.model,audio,p,target,upper,seed)
        return audio if gesture is None else gesture.finish(audio)

    def residual(self, p, z, seed=421):
        rng = torch.Generator(device=self.device).manual_seed(seed)
        noise = torch.randn((len(p), p.shape[1]*HOP), device=self.device, generator=rng)
        return self.model.residual(z, p, noise)

    @torch.inference_mode()
    def prepare(self, packet, seed=421):
        """Precompute source data shared by direct edits and cached UTAU unit rendering."""
        p, z = self.tensors(packet)
        residual = self.residual(p, z, seed)
        if packet.floor is not None:
            floor = torch.tensor(packet.floor, device=self.device)[None]
            p, residual = mixed.separate(self.model, p, residual, floor, (seed+9520) % 2**64)
        if packet.upper_share is not None:
            share = torch.tensor(packet.upper_share, device=self.device)[None]
            residual = bandwidth.restore(self.model, residual, p, share)
        return p, residual, self.quadrature(packet)

    @torch.inference_mode()
    def decode(self, packet, seed=421, *, shift_cents=0., gain_db=0.):
        p, residual, q = self.prepare(packet, seed)
        pitch = control_curve(shift_cents, packet, self.device, "Pitch (cents)", -1200, 1200)
        gain = control_curve(gain_db, packet, self.device, "Gain (dB)", -120, 24)
        if packet.mode == "material" and np.any(shift_cents):
            raise ValueError("Material mode preserves native resonances and has no pitch carrier")
        target = p[..., ac.PITCH:ac.PITCH+1]+pitch
        audio = self.render(residual,p,target,q,self.upper(packet),seed)
        if np.any(gain_db):
            audio *= torch.pow(10., expand(gain, audio.shape[1]).squeeze(-1)/20)
        signal = audio[0, :packet.samples].cpu().numpy()
        if not np.isfinite(signal).all():
            raise ValueError("Nonfinite V2 output")
        return signal
