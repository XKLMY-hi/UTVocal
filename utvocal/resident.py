"""Resident local score renderer. Weights and private profiles are read once at startup."""
from copy import copy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from . import bridge, code_texture, high_grid, performance, techniques
from .dsp import SR
from .expression import Expression
from .joint import onset_import
from .joint.options import Transitions
from .joint.profile import Profile
from .joint.render import Engine
from .provenance import sha256
from .runtime_v2 import V2Codec
from .score import Score, Note
from .singer_prior import SingerPrior
from .texture import Texture


def arguments(parser):
    from . import score_commands
    from .joint.options import propose
    from .joint.render import MODES
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--joint-model",type=Path,help="V2 score model with separate codec and clock files")
    mode.add_argument("--svs-model",type=Path,help="Standalone paired SVS export folder")
    for k in ("field", "timing", "tuner", "checkpoint"):
        parser.add_argument("--"+k, type=Path)
    parser.add_argument("--profile", action="append", type=Path,
                        help="Repeat to preload multiple private voice codes, indexed from zero")
    parser.add_argument("--intonation", type=Path)
    parser.add_argument("--connection-style", type=float)
    propose(parser, multiple=True)
    onset_import.add_arguments(parser, multiple=True)
    parser.add_argument("--bound-energy", action="store_true", help="Limit upper oscillator power correction")
    parser.add_argument("--anchor", choices=MODES, help="Defaults to none on V2 and mean100 on SVS")
    parser.add_argument("--singer-prior", type=Path)
    parser.add_argument("--rough-model", type=Path)
    parser.add_argument("--effort-model", type=Path, help="Optional learned spectrum response to effort")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, choices=range(1, 33), default=4)
    score_commands.add_texture(parser)
    score_commands.add_grid(parser)


def allowed(doc, required, optional=()):
    if not isinstance(doc, dict) or not set(required) <= doc.keys() or doc.keys()-set(required)-set(optional):
        raise ValueError("Missing or unexpected request fields")


class Cancelled(Exception):
    pass


def checkpoint(cancel):
    if cancel and cancel.is_set():
        raise Cancelled()


class Session:
    """Synchronous engine for one worker thread. Keeps no previous plan or waveform."""

    def __init__(self, a):
        tic = perf_counter()
        self.device = a.device
        self.voices = []
        if a.profile and len(a.profile) > 64:
            raise ValueError("Preload at most 64 private profiles")
        self.svs = a.svs_model is not None
        if self.svs:
            from .svs.runtime import Engine as Singing
            if (any((a.field,a.timing,a.tuner,a.checkpoint,a.code_model,a.upper_model,a.intonation,
                     a.bound_energy)) or a.high_grid!="point" or a.texture!="noise"):
                raise ValueError("The SVS pair supplies its own weights, clock, F0 prior and excitation")
            base = Singing(a.svs_model,device=a.device,anchor=a.anchor or "mean100")
        else:
            if not all((a.field,a.timing,a.tuner,a.checkpoint)):
                raise ValueError("A V2 joint model requires --field --timing --tuner --checkpoint")
            base = Engine(a.joint_model, a.field, a.timing, a.tuner, correction=a.anchor, device=a.device)
        for path in a.profile or [None]:
            voice = copy(base)
            if self.svs:
                voice.set_profile(path)
            elif path:
                voice.profile = Profile.load(path)
                voice.bank = voice.profile.bank(voice)
            self.voices.append(voice)
        if a.connection_style is not None and not a.intonation:
            raise ValueError("Choose a transition model with --connection-style")
        self.transitions = (Transitions.load(a.intonation, base.proof["tuner"], a.connection_style)
                            if a.intonation else None)
        self.proposals = []
        if a.pitch_profile:
            from .joint.voice_pitch import Proposal
            if len(a.pitch_profile) != len(self.voices):
                raise ValueError("Provide a pitch profile for each loaded voice, in the same order")
            self.proposals = [Proposal.load(path, a.pitch_detail) for path in a.pitch_profile]
        elif a.pitch_detail:
            raise ValueError("--pitch-detail requires --pitch-profile")
        self.onsets = onset_import.load(a.onset_profile, a.onset_strength, count=len(self.voices))
        self.effort = None
        if a.effort_model:
            from .joint.effort_curve import Response
            self.effort = Response.load(a.effort_model)
        if a.bound_energy and a.high_grid != "point":
            raise ValueError("Use --bound-energy with the standard oscillator grid")
        if self.svs:
            grid,texture = "continuous","svs"
            self.kind = self.upper = self.codec = None
            checkpoint_hash = model_hash = base.proof["tuner"]
            field_hash = base.proof["field"]
        else:
            self.codec = V2Codec(a.checkpoint, a.device)
            grid = "limit" if a.bound_energy else a.high_grid
            texture = a.texture
            high_grid.configure(self.codec, grid)
            self.kind = code_texture.load(self.codec, a.texture, a.code_model)
            self.upper = code_texture.Upper.load(self.codec, a.upper_model) if a.upper_model else None
            checkpoint_hash = self.codec.checkpoint
            model_hash,field_hash = base.models
        self.singer = SingerPrior.load(a.singer_prior)[0] if a.singer_prior else None
        self.rough = Texture.load(a.rough_model)[0].to(a.device).eval() if a.rough_model else None
        self.info = dict(device=a.device, threads=torch.get_num_threads(), anchor=base.anchor,
                         texture=texture, grid=grid, codec=checkpoint_hash,
                         voice=model_hash, field=field_hash, timing=base.proof["timing"],
                         tuner=base.proof["tuner"], profiles=[sha256(p) for p in a.profile or []],
                         intonation=self.transitions.fingerprint if self.transitions else None,
                         connection_style=self.transitions.amount if self.transitions else None,
                         pitch_profiles=[dict(profile=p.fingerprint, detail=p.detail) for p in self.proposals],
                         onset_profiles=[o.info for o in self.onsets],
                         upper=self.upper.fingerprint if self.upper else None,
                         code=getattr(self.kind, "fingerprint", None),
                         singer=sha256(a.singer_prior) if self.singer else None,
                         rough=sha256(a.rough_model) if self.rough else None)
        if self.effort:
            self.info["effort"] = self.effort.fingerprint
        self.info["load_ms"] = 1000.*(perf_counter()-tic)

    def plan(self, score, index=0, *, vibrato_scale=1.):
        engine = self.voices[index]
        if self.svs:
            from .svs.preview import propose
            return propose(engine,score,vibrato_scale=vibrato_scale,
                           pitch_style=self.proposals[index] if self.proposals else None)
        if self.transitions:
            state = self.transitions.preview(score, engine.timing, engine.proof["timing"], engine.proof["tuner"])
        else:
            state = engine.preview(score)
        return self.proposals[index].preview(state, score) if self.proposals else state

    @torch.inference_mode()
    def dispatch(self, op, data, cancel=None):
        checkpoint(cancel)
        if op == "preview":
            allowed(data, ["score"], ("voice", "vibrato_scale") if self.svs else ("voice",))
            score = bridge.parse(data["score"])
            index = bridge.integer(data.get("voice", 0), 0, len(self.voices)-1)
            state = self.plan(score, index, vibrato_scale=data.get("vibrato_scale", 1.))
            editable = bridge.editable(score, self.voices[0].timing, state["lead"])
            return dict(plan=state, editable=editable, voice=index), None
        if op != "render":
            raise ValueError("Unknown operation")
        allowed(data, ("score", "plan"), ("origin", "rate", "voice", "expressions", "techniques", "seed"))
        score = bridge.parse(data["score"])
        index = bridge.integer(data.get("voice", 0), 0, len(self.voices)-1)
        voice = self.voices[index]
        seed = bridge.integer(data.get("seed", 421), 0, 2**32-1)
        rate = data.get("rate", SR)
        origin = bridge.integer(data.get("origin", 0), -bridge.MAX_ORIGIN, bridge.MAX_ORIGIN)
        bridge.host_point(origin, rate)
        if not isinstance(data["plan"], dict):
            raise ValueError("An explicit preview or edited pitch plan is required")
        result = voice.prepare(score, data["plan"])
        if self.onsets:
            result = self.onsets[index].apply(result)
        lead = result.plan.lead
        expr, fx = None, None
        if "expressions" in data:
            expr = Expression.compile(score, lead, data["expressions"])
            if self.effort:
                result = self.effort.apply(result, score, data["plan"], voice.timing, expr)
        if "techniques" in data:
            fx = techniques.Techniques(score, lead, data["techniques"], prior=self.singer, texture=self.rough)
        checkpoint(cancel)
        if self.svs:
            y = voice.synthesize(result,expression=expr,techniques=fx,seed=seed)
        else:
            y = performance.synthesize(self.codec, result, kind=self.kind, expression=expr, techniques=fx,
                                       upper=self.upper, seed=seed)
        checkpoint(cancel)
        header, pcm = bridge.place(y, origin, lead, rate)
        header.update(score_sha256=result.score_sha256, native_lead=lead, native_samples=len(y),
                      peak=float(abs(pcm).max()), voice=data.get("voice", 0), seed=seed)
        return header, pcm

    def warm(self):
        """Exercise the actual five-second signal path before announcing readiness."""
        tic = perf_counter()
        notes = tuple(Note(label, 60+i%5, 6000+i*28800, 34800+i*28800)
                      for i, label in enumerate("かみそらのうたえ"))
        phrase = bridge.serialize(Score(notes, 5*SR))
        preview, _ = self.dispatch("preview", dict(score=phrase))
        curves = dict(belt=.1, breathy=.1) if self.singer else {}
        if self.rough:
            curves["rough"] = .1
        data = dict(score=phrase, plan=preview["plan"], expressions=dict(
            tension=.1, effort=.1, pressure=.1, breath=.1, gender=.1), techniques=curves, rate=44100)
        placement, signal = self.dispatch("render", data)
        if len(signal) != 5*44100 or not np.isfinite(signal).all() or not np.any(signal):
            raise ValueError("Invalid preheated render")
        return dict(self.info, warm_ms=(perf_counter()-tic)*1000., warm_samples=placement["samples"])
