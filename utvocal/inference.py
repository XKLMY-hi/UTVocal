"""Reconstruct short clips without access to the original WAV at decode time."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch

from . import resampling
from .codec import Pilot, analyze
from .dsp import HOP, SR, expand
from .harmonics import FORMAT as HEAD_FORMAT, HarmonicHead
from .provenance import sha256


FORMAT = "utvocal.pilot.v1"
STRIDE = 4 * HOP


@dataclass(frozen=True)
class Packet:
    """Local, model-specific research artifact. Contains no waveform or phase track."""
    frames: np.ndarray  # [T, 25] A, pitch in cents, voicing
    z: np.ndarray       # [T/4, 32]
    samples: int
    checkpoint: str

    def validate(self):
        blocks = (self.samples + STRIDE - 1) // STRIDE
        if self.samples <= 0 or self.frames.shape != (4*blocks, 25) or self.z.shape != (blocks, 32):
            raise ValueError("Inconsistent packet length or feature shape")
        for array in (self.frames, self.z):
            if array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError("Expected finite float32 features")
        if not np.isin(self.frames[:, 24], [0, 1]).all():
            raise ValueError("Invalid voicing mask")

    def save(self, path: Path):
        self.validate()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            np.savez(stream, format=FORMAT, frames=self.frames, z=self.z,
                     samples=self.samples, checkpoint=self.checkpoint)

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as blob:
            if blob["format"].item() != FORMAT:
                raise ValueError("Unsupported codec version")
            packet = cls(blob["frames"], blob["z"], int(blob["samples"].item()),
                         blob["checkpoint"].item())
        packet.validate()
        return packet


def load_audio(path: Path, *, start=0, stop=None, resampler=None):
    """Crop at the recording's native sample rate before downmixing and resampling."""
    x, sr = sf.read(path, start=start, stop=stop, dtype="float32", always_2d=True)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Input is empty or contains invalid samples")
    x = x.mean(axis=1)
    if resampler == resampling.VERSION:
        return resampling.to_48k(x, sr)
    if resampler is not None:
        raise ValueError("Unknown audio import filter")
    if sr != SR:
        x = resample_poly(x, SR, sr)
    return x


def control_curve(value, packet, device, name, low, high):
    """Accept actual (unpadded) frame counts. Replicate the final value through padding."""
    values = np.asarray(value, dtype=np.float32)
    count = (packet.samples + HOP-1)//HOP
    if (values.shape not in ((), (count,)) or not np.isfinite(values).all()
            or np.any((values < low) | (values > high))):
        raise ValueError(f"{name}: expected a scalar or {count} values in [{low}, {high}]")
    if values.ndim:
        values = np.pad(values, (0, len(packet.frames)-count), mode="edge")
    return torch.tensor(values, device=device).view(1, -1, 1)


class LocalCodec:
    packet_type = Packet
    cache_tag = "v1"
    resampler = None

    def __init__(self, checkpoint: Path, device="cpu", *, pitch_head: Path | None = None,
                 lock_phase=True, _state=None):
        self.lock_phase = lock_phase
        self.device = torch.device(device)
        self.checkpoint = sha256(checkpoint)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True) if _state is None else _state
        self.training_info = {k: state[k] for k in (
            "step", "parent", "manifest", "wave_weight", "lr", "band_weight", "resonance"
        ) if k in state}
        with torch.random.fork_rng(devices=[]):
            self.model = Pilot()
        self.model.load_state_dict(state["model"])
        self.model.to(self.device).eval()
        self.head = None
        if pitch_head is not None:
            head = torch.load(pitch_head, map_location="cpu", weights_only=True)
            if head.get("format") != HEAD_FORMAT or head.get("parent") != self.checkpoint:
                raise ValueError("Incompatible pitch head or parent checkpoint")
            with torch.random.fork_rng(devices=[]):
                self.head = HarmonicHead()
            self.head.load_state_dict(head["model"])
            self.head.to(self.device).eval()

    @torch.inference_mode()
    def encode(self, samples: np.ndarray):
        x = np.asarray(samples, dtype=np.float32)
        if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
            raise ValueError("Expected nonempty finite mono audio")
        padded = np.pad(x, (0, -len(x) % STRIDE))
        frames = analyze(padded)
        cond = self.model.controls(torch.tensor(frames, device=self.device)[None])
        z = self.model.encode(torch.from_numpy(padded).to(self.device)[None], cond)
        packet = Packet(frames, z[0].cpu().numpy(), len(x), self.checkpoint)
        packet.validate()
        return packet

    @torch.inference_mode()
    def decode(self, packet: Packet, seed=421, *, silence_guard=True, shift_cents=0., gain_db=0.):
        """Offsets in cents and output gain in dB, scalar or sampled every 5 ms."""
        packet.validate()
        if packet.checkpoint != self.checkpoint:
            raise ValueError("Packet and checkpoint do not match")
        params = torch.tensor(packet.frames, device=self.device)[None]
        z = torch.tensor(packet.z, device=self.device)[None]
        rng = torch.Generator(device=self.device).manual_seed(seed)
        delta = control_curve(shift_cents, packet, self.device, "Pitch (cents)", -1200, 1200)
        gain = control_curve(gain_db, packet, self.device, "Gain (dB)", -120, 24)
        if self.head is None and np.any(shift_cents):
            raise ValueError("Pitch edits require a pitch head")
        inputs = z, self.model.controls(params), *self.model.sources(params, rng)
        if self.head is None:
            audio = self.model.decode(*inputs)
        else:
            spec = sum(self.model.components(*inputs)) * self.model.scale
            audio = self.head.render(self.model, spec, params, delta, lock_phase=self.lock_phase)
        if silence_guard:
            # Suppress noise in digital rests, not in unpitched consonants.
            rms = torch.exp(5 * params[..., :1])
            gate = ((rms - 1e-5) / 9e-5).clamp(0, 1)
            audio *= expand(gate, audio.size(-1)).squeeze(-1)
        if np.any(gain_db):
            if gain.size(1) > 1:
                gain = expand(gain, audio.size(-1))
            audio *= torch.pow(10., gain.squeeze(-1) / 20)
        out = audio[0, :packet.samples].cpu().numpy()
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite output")
        return out


def open_codec(checkpoint, device="cpu", *, pitch_head=None, mode="auto", retune_upper=False):
    """Dispatch by the trusted weight format. Never silently mix V1 and V2."""
    from .runtime_v2 import V2Codec
    from .v2 import FORMAT as V2

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("format") == V2:
        if pitch_head is not None:
            raise ValueError("V2 contains its own carrier. Omit --pitch-head.")
        return V2Codec(checkpoint,device,mode=mode,state=state,retune_upper=retune_upper)
    if state.get("format") or mode != "auto" or retune_upper:
        raise ValueError("Expected V1 base weights or V2 inference weights")
    return LocalCodec(checkpoint, device, pitch_head=pitch_head, _state=state)
