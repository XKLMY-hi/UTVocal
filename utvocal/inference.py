"""Reconstruct short clips without access to the original WAV at decode time."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch

from .codec import Pilot, analyze
from .dsp import HOP, SR, expand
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


def load_audio(path: Path, *, start=0, stop=None):
    """Crop at the recording's native sample rate before downmixing and resampling."""
    x, sr = sf.read(path, start=start, stop=stop, dtype="float32", always_2d=True)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError("Input is empty or contains invalid samples")
    x = x.mean(axis=1)
    if sr != SR:
        x = resample_poly(x, SR, sr)
    return x


class LocalCodec:
    def __init__(self, checkpoint: Path, device="cpu"):
        self.device = torch.device(device)
        self.checkpoint = sha256(checkpoint)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.training_info = {k: state[k] for k in (
            "step", "parent", "manifest", "wave_weight", "lr", "band_weight", "resonance"
        ) if k in state}
        with torch.random.fork_rng(devices=[]):
            self.model = Pilot()
        self.model.load_state_dict(state["model"])
        self.model.to(self.device).eval()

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
    def decode(self, packet: Packet, seed=421, *, silence_guard=True):
        packet.validate()
        if packet.checkpoint != self.checkpoint:
            raise ValueError("Packet and checkpoint do not match")
        params = torch.tensor(packet.frames, device=self.device)[None]
        z = torch.tensor(packet.z, device=self.device)[None]
        rng = torch.Generator(device=self.device).manual_seed(seed)
        audio = self.model.decode(z, self.model.controls(params), *self.model.sources(params, rng))
        if silence_guard:
            # Suppress noise in digital rests, not in unpitched consonants.
            rms = torch.exp(5 * params[..., :1])
            gate = ((rms - 1e-5) / 9e-5).clamp(0, 1)
            audio *= expand(gate, audio.size(-1)).squeeze(-1)
        out = audio[0, :packet.samples].cpu().numpy()
        if not np.isfinite(out).all():
            raise ValueError("Nonfinite output")
        return out
