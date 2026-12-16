"""Prepare UTAU units once, then synthesize scored phrases without reading audio."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import torch

from . import completion, upper_pitch
from .dsp import HOP, SR, expand
from .expression import Expression
from .harmonics import confidence, features, phase_offsets
from .inference import LocalCodec, load_audio
from .runtime_v2 import V2Codec
from .provenance import sha256
from .score import Score, Unit, layout, pitch_plan
from .voicebank import scan


@dataclass(frozen=True)
class Source:
    samples: int
    detail: torch.Tensor
    residual: torch.Tensor
    strength: torch.Tensor
    level: torch.Tensor
    cos: torch.Tensor
    sin: torch.Tensor


@dataclass(frozen=True)
class V2Source:
    samples: int
    controls: torch.Tensor
    residual: torch.Tensor
    quadrature: torch.Tensor | None
    upper: torch.Tensor | None = None


@dataclass(frozen=True)
class Phrase:
    units: tuple[Unit, ...]
    sources: tuple[Source | V2Source, ...]
    lead: int
    samples: int
    pitch: np.ndarray


def time_map(unit, source_samples):
    """Map output frame centers into the source. Stretch the post-consonant vowel."""
    pre = max(0., unit.entry["preutterance_ms"]*SR/1000)
    if pre >= source_samples:
        raise ValueError(f"Preutterance outside {unit.entry['alias']}")
    anchor = unit.note.start - unit.start
    duration = unit.end-unit.start
    fixed = max(0., unit.entry["consonant_ms"]*SR/1000 - pre)
    fixed = min(fixed, .85*(source_samples-pre))
    # Protect consonants at normal speed except where the note is too short.
    protected = min(fixed, .75*(duration-anchor))
    grid = (np.arange((duration+HOP-1)//HOP)+.5)*HOP
    x, y = [anchor], [pre]
    if anchor:
        x.insert(0, 0)
        y.insert(0, 0)
    if protected:
        x.append(anchor+protected)
        y.append(pre+fixed)
    x.append(duration)
    y.append(source_samples)
    return np.interp(grid, x, y)/HOP - .5


class PhraseRenderer:
    """In-memory snapshot of one bank. Re-open after changes to oto or WAV data."""
    def __init__(self,bank:Path,codec:LocalCodec | V2Codec,cache=None,*,encoding=None,sample_index=None):
        if isinstance(codec, LocalCodec) and codec.head is None:
            raise ValueError("Score rendering requires a trained pitch head")
        self.bank = bank.resolve()
        self.codec = codec
        self.cache = cache.resolve() if cache is not None else None
        if self.cache and self.cache.is_relative_to(self.bank):
            raise ValueError("Keep feature cache outside the voicebank")
        if sample_index is None:
            self.report = scan(self.bank,encoding)
        else:
            from .loose import read
            self.report = read(self.bank,sample_index)
            if self.report["material"]!=(getattr(codec,"mode",None)=="material"):
                raise ValueError("Sample index and renderer have different material modes")
        self.sources = {}
        self.files = {}
        self.cache_hits = 0

    def _fingerprint(self, entry):
        path = self.bank/entry["wav"]
        if path not in self.files:
            if not path.resolve().is_relative_to(self.bank):
                raise ValueError("Source outside the bank")
            self.files[path] = sha256(path)
            if "sample_hashes" in self.report:
                name = path.relative_to(self.bank).as_posix()
                if self.files[path]!=self.report["sample_hashes"][name]:
                    del self.files[path]
                    raise ValueError("Sample changed after indexing: "+name)
        return self.files[path]

    def _packet(self, item):
        clips = item.get("completion", (item,))
        signatures = [(self._fingerprint(r), r["start_sample"], r["end_sample"]) for r in clips]
        if len(signatures) == 2 and signatures[0][0] == signatures[1][0]:
            raise ValueError("Identical recordings cannot supply independent attack and vowel")
        if self.cache:
            digest, start, end = signatures[0]
            key = f"{self.codec.cache_tag}:{self.codec.checkpoint}:{digest}:{start}:{end}"
            if "completion" in item:
                key += f":{signatures[1]}:{item['splice']}"
            dest = self.cache / (hashlib.sha256(key.encode()).hexdigest()+".npz")
            if dest.exists():
                packet = self.codec.packet_type.load(dest)
                if packet.checkpoint != self.codec.checkpoint:
                    raise ValueError("Cached packet incompatible with codec")
                if isinstance(self.codec, V2Codec) and packet.mode != self.codec.mode:
                    raise ValueError("Wrong analysis mode in cached packet")
                if isinstance(self.codec,V2Codec) and (
                        (packet.upper_periodic is not None)!=self.codec.retune_upper
                        or (packet.upper_periodic is not None and packet.upper_periodic.shape[1]!=upper_pitch.DIM)
                        or (packet.upper_share is not None)!=self.codec.split_high):
                    raise ValueError("Mismatched upper-band controls in cached packet")
                self.cache_hits += 1
                return packet
        samples = [load_audio(self.bank/r["wav"], start=r["start_sample"], stop=r["end_sample"],
                              resampler=self.codec.resampler) for r in clips]
        signal = samples[0] if len(samples) == 1 else completion.splice(item, *samples)
        packet = self.codec.encode(signal)
        if self.cache:
            packet.save(dest)
        return packet

    @torch.inference_mode()
    def _prepare_source(self, item):
        if "completion" in item:
            key = item["splice"], tuple(completion.interval(r) for r in item["completion"])
        else:
            key = completion.interval(item)
        if key in self.sources:
            return self.sources[key]
        packet = self._packet(item)
        if isinstance(self.codec, V2Codec):
            source = V2Source(packet.samples,*self.codec.prepare(packet),self.codec.upper(packet))
            self.sources[key] = source
            return source
        model, head, device = self.codec.model, self.codec.head, self.codec.device
        params = torch.tensor(packet.frames, device=device)[None]
        z = torch.tensor(packet.z, device=device)[None]
        rng = torch.Generator(device=device).manual_seed(421)
        spec = sum(model.components(z, model.controls(params), *model.sources(params, rng))) * model.scale
        strength = confidence(params)
        hz = 440 * torch.exp2(params[..., 23:24]/1200)
        offsets = phase_offsets(model, spec, hz, strength, head.orders)
        level = torch.exp(5*params[..., :1])
        source = Source(packet.samples, features(spec, params), head.residual(spec, strength),
                        strength, level, offsets.cos(), offsets.sin())
        self.sources[key] = source
        return source

    def prepare(self, score: Score, *, flat=False, tuner=None, complete_cv=False):
        if tuner is not None and (flat or getattr(self.codec, "mode", None)=="material"):
            raise ValueError("The pitch predictor requires pitched notes and a non-flat plan")
        units = layout(score, self.report, complete_cv=complete_cv)
        lead = max(0, -units[0].start)
        sources = tuple(self._prepare_source(unit.entry) for unit in units)
        pitch = (pitch_plan(units, score.samples, lead, flat=flat) if tuner is None
                 else tuner.predict(units, score.samples, lead))
        return Phrase(units, sources, lead, score.samples+lead, pitch)

    def _render_unit(self,unit,source,pitch,start,expression=None,techniques=None,index=0,material_effects=False):
        device = self.codec.device
        duration = unit.end-unit.start
        mapping = time_map(unit, source.samples)
        max_frame = (source.samples-1)//HOP
        pos = torch.tensor(mapping, device=device, dtype=torch.float32).clamp(0, max_frame)
        left = pos.long()
        right = (left+1).clamp_max(max_frame)
        fraction = (pos-left).view(1, -1, 1)

        def warp(data):
            return torch.lerp(data.index_select(1, left), data.index_select(1, right), fraction)

        # Absolute target cents are independent of the bank's original melody.
        frames = np.arange(len(mapping)) + start/HOP
        target = np.interp(frames, np.arange(len(pitch)), pitch)
        cents = torch.tensor(target, dtype=torch.float32, device=device).view(1, -1, 1)
        # Keep the residual complex bins intact to avoid phase cancellation on consonants.
        residual = source.residual.index_select(1, pos.round().long())
        if isinstance(source, V2Source):
            q = None if source.quadrature is None else warp(source.quadrature)
            upper = None if source.upper is None else warp(source.upper)
            gesture = None if expression is None else expression.for_unit(unit,frames,device)
            controls = warp(source.controls)
            cue = None if techniques is None else techniques.for_unit(index,unit,frames,controls)
            if cue is not None:
                controls = cue.condition(controls)
            audio = self.codec.render(residual,controls,cents,q,upper,
                                      gesture=None if material_effects else gesture)
            if material_effects and gesture is not None:
                from .material_effects import apply
                audio = apply(self.codec.model, audio, gesture)
            if cue is not None:
                audio = cue.apply(audio)
        else:
            level = warp(source.level)
            voice = self.codec.head.oscillator(warp(source.detail), cents, warp(source.strength),
                                                level, (warp(source.cos), warp(source.sin)))
            audio = self.codec.model.synthesize(residual) + voice
            audio *= expand(((level-1e-5)/9e-5).clamp(0, 1), audio.size(-1)).squeeze(-1)
        signal = audio[0, :duration]
        if unit.fade_in:
            signal[:unit.fade_in] *= torch.linspace(0., torch.pi/2, unit.fade_in, device=device).sin()
        if unit.fade_out:
            signal[-unit.fade_out:] *= torch.linspace(0., torch.pi/2, unit.fade_out, device=device).cos()
        return signal

    @torch.inference_mode()
    def render(self, phrase, pitch=None, *, expression=None, techniques=None, material_effects=False):
        """Render with the preview or an absolute replacement curve. Never add it twice."""
        pitch = np.asarray(phrase.pitch if pitch is None else pitch, dtype=np.float32)
        if pitch.shape != phrase.pitch.shape or not np.isfinite(pitch).all():
            raise ValueError(f"Expected {len(phrase.pitch)} finite pitch values")
        if pitch.min() < -6900 or pitch.max() > 5800:
            raise ValueError("Target pitch outside MIDI range")
        if material_effects and (getattr(self.codec, "mode", None) != "material" or expression is None):
            raise ValueError("Material effects require --mode material and an expression curve")
        if expression is not None:
            if not isinstance(expression,Expression) or not isinstance(self.codec,V2Codec):
                raise ValueError("Expression curves require V2 and an aligned Expression")
            expression.validate(phrase,self.codec.mode,material_effects=material_effects)
            if not expression.values.any():
                expression = None
        if techniques is not None:
            from .score import score_key
            from .techniques import Techniques
            if not isinstance(techniques, Techniques) or not isinstance(self.codec, V2Codec):
                raise ValueError("Technique curves require a V2 decoder")
            score = Score(tuple(u.note for u in phrase.units), phrase.samples-phrase.lead)
            techniques.validate(score_key(score), phrase.lead, phrase.samples, self.codec.mode)
        out = torch.zeros(phrase.samples, device=self.codec.device)
        for index, (unit, source) in enumerate(zip(phrase.units, phrase.sources, strict=True)):
            start = unit.start+phrase.lead
            out[start:unit.end+phrase.lead] += self._render_unit(
                unit,source,pitch,start,expression,techniques,index,material_effects)
        signal = out.cpu().numpy()
        if not np.isfinite(signal).all():
            raise ValueError("Nonfinite phrase output")
        return signal
