"""Resident inference with UST pre-planning, manual pitch edits and a fixed voice code.

Only the profile importer needs access to the voicebank. This engine has no
corpus, target phrase, waveform encoder, resampler or retrieval interface.
"""
from pathlib import Path

import numpy as np
import torch

from .. import acoustic as am, analysis_v2 as ac, performance as perf, score_commands, tuning
from ..articulation import from_score
from ..dsp import HOP,SR
from ..joint import acoustics as ja, phrasing, render, sequence, tract as tr
from ..joint.profile import Profile
from ..score import pitch_plan,score_key
from . import accent, artifact, balance, cadence, diction, interpretation as ip, musicianship as mu
from . import ending, nuance, storage, syllables


class RelativePitch:
    def __init__(self,model,device):
        self.model,self.device = model,device

    @torch.inference_mode()
    def correction(self,features):
        x = torch.as_tensor(features,device=self.device)[None]
        return self.model(x)[0].cpu().numpy()*100.

    def predict(self,units,samples,lead):
        features,active = tuning.design(units,samples,lead)
        base = pitch_plan(units,samples,lead,vibrato=False)
        return tuning.apply_correction(base,self.correction(features),active)


class Engine:
    def __init__(self,folder,profile=None,*,device="cpu",anchor="mean100"):
        if device not in ("cpu","cuda") or anchor not in render.MODES:
            raise ValueError("Invalid runtime device or anchor")
        pair = artifact.read(folder)
        self.device = torch.device(device)
        self.net = pair.frontend.to(self.device)
        self.wave = pair.generator.to(self.device)
        self.timing = pair.clock
        self.tuner = RelativePitch(self.net.pitch,self.device)
        self.performance = self.breath = None
        self.accent = pair.accent
        self.attacks = pair.attacks.to(self.device) if pair.attacks is not None else None
        self.motion = pair.motion.to(self.device) if pair.motion is not None else None
        self.release = pair.ending.to(self.device) if pair.ending is not None else None
        if pair.performance is not None:
            performer = mu.Performer(pair.performance,self.device)
            self.performance = ip.Interpretation(performer,self.tuner,pair.amounts,
                                                 phrasing=pair.metadata.get("cadence","original"))
            self.breath = pair.breath
        self.table = pair.table
        self.anchor = anchor
        self.metadata = pair.metadata
        self.balance = self.metadata.get("band_balance","none")
        self.syllables = self.metadata.get("syllables","standard")
        self.proof = dict(field=self.metadata["sha256"][artifact.FIELD],
                          timing=storage.digest([self.timing.weights.tolist(),self.timing.medians.tolist()]),
                          tuner=self.metadata["sha256"][artifact.WEIGHTS])
        self.projection = ja.Projection(pair.field)
        if isinstance(self.timing,syllables.Clock):
            self.proof["timing"] = storage.digest(["compact-v1",self.proof["timing"]])
        self.set_profile(profile)

    def set_profile(self,profile=None):
        if isinstance(profile,(Path,str)):
            profile = Profile.load(Path(profile))
        if profile is not None and (not isinstance(profile,Profile) or profile.field!=self.proof["field"]):
            raise ValueError("Re-import the voice with the field in this export")
        code = profile.code.copy() if profile else np.zeros((tr.K,tr.N),np.float32)
        bank = self.projection.bank(code)
        self.code,self.bank = torch.as_tensor(code,device=self.device)[None],bank

    def preview(self,score,*,pitch_style=None,breath_path=None):
        if self.performance is None:
            state = score_commands.settings(score,self.timing,self.tuner,self.proof["timing"],self.proof["tuner"])
        else:
            items = from_score(score)
            marks = self.timing.predict(items)
            lead = max(0,-int(marks[0,0]))
            bank_sustain = (pitch_style is not None and pitch_style.detail!="attack"
                            and pitch_style.profile.depth>0.)
            curve,center,db = self.performance.curves(am.units(items),score.samples,lead,bank_sustain=bank_sustain)
            state = dict(format=score_commands.FORMAT,score_sha256=score_key(score),
                         timing=self.proof["timing"],tuner=self.proof["tuner"],
                         lead=lead,samples=score.samples,rate=SR,hop=HOP,cents_from_A4=curve.tolist())
            if self.performance.amounts.dynamics:
                state["relative_db"] = db.tolist()
            if self.motion is not None:
                state[nuance.CONTROL] = nuance.driver(curve,center).tolist()
            if self.accent is not None:
                state["syllable_db"] = self.accent.predict(items,marks).tolist()
            if self.release is not None:
                state[ending.CONTROL] = ending.proposal(self.release,self.metadata["ending"],items,marks)
            if self.breath is not None and breath_path is None:
                identifier = self.metadata["performance"]["breathing"]["sha256"]
                state["breaths"] = ip.suggestions(self.breath,items,marks,identifier)
        if breath_path is not None:
            state["breaths"] = render.suggestions(score,self.timing,breath_path)
        if pitch_style is not None:
            state = pitch_style.preview(state,score)
        if self.performance is not None and self.performance.phrasing!="original":
            state["cents_from_A4"] = cadence.pickups(state["cents_from_A4"],items,marks,lead).tolist()
        return state

    @torch.inference_mode()
    def prepare(self,score,state=None,*,variation=0.,seed=421,steps=4):
        if state is None:
            state = self.preview(score)
        items,marks,lead,key,curve = score_commands.landmarks(self,score,state)
        plan = am.design(items,marks,score.samples,lead=lead,pitch=curve)
        seq = phrasing.timeline(items,marks,score.samples,render.lengths(items,state),lead=lead)
        if not np.array_equal(plan.on,seq.on):
            raise ValueError("Inconsistent score and phone clocks")
        y,color = ja.base(self.table,"guided",self.bank,seq.state,seq.midi)
        tokens,features,midi,color = (torch.as_tensor(x,device=self.device)[None]
                                      for x in (seq.tokens,seq.features,seq.midi,color))
        delta = self.net.predict(tokens,features,midi,self.code,color,variation=variation,
                                 seed=seed,steps=steps)
        y += delta[0].cpu().numpy()*ja.SCALE
        if self.performance is not None and self.performance.amounts.dynamics:
            level = state.get("relative_db")
            if not isinstance(level,list) or not all(type(v) in (float,int) for v in level):
                raise ValueError("Keep the complete intensity track supplied by the performance preview")
            y = ip.dynamics(y,plan.on,level,self.performance.amounts.dynamics)
        elif "relative_db" in state:
            raise ValueError("The selected model has no editable phrase intensity track")
        p = render.apply(am.controls(y,plan),seq,self.bank,self.anchor)
        if self.accent is not None:
            goal = accent.edits(state,len(items))
            p = accent.apply(p,items,marks,lead,goal,self.metadata["accent"]["amount"])
        elif "syllable_db" in state:
            raise ValueError("The selected model has no syllable intensity controls")
        if self.attacks is not None:
            level = self.metadata["diction"]["amount"]
            changed = diction.apply(self.attacks,p,items,marks,plan,level)
            if self.syllables in ("color","compact"):
                changed = syllables.color(p,changed,seq)
            if np.any(seq.state==sequence.BREATH):
                mask = seq.state==sequence.BREATH
                changed[mask] = p[mask]
                changed[1:,ac.ONSET] = np.maximum(np.diff(changed[:,ac.BANDS],axis=0),0.).mean(-1)
            p = changed
        if self.motion is not None:
            driver = nuance.read(state,len(p))
            p = nuance.apply(self.motion,self.metadata["nuance"],p,items,marks,lead,driver,seed)
        elif nuance.CONTROL in state:
            raise ValueError("No sub-note modulation model in this export")
        if self.release is not None:
            p = ending.apply(state,p,items,marks,lead)
        elif ending.CONTROL in state:
            raise ValueError("No phrase release prediction in this export")
        spans,nuclei = perf.segments(items,marks)
        return perf.Prediction(key,plan,p,spans,nuclei)

    @torch.inference_mode()
    def synthesize(self,prediction,*,expression=None,techniques=None,seed=421):
        plan = prediction.plan
        samples = plan.lead+plan.samples
        n = (samples+HOP-1)//HOP
        if (prediction.controls.shape!=(n,ac.CHANNELS) or plan.pitch.shape!=(n,)
                or not np.isfinite(prediction.controls).all() or not np.isfinite(plan.pitch).all()
                or not -6900.<=plan.pitch.min()<=plan.pitch.max()<=5800.):
            raise ValueError("Invalid predicted acoustic controls or edited pitch")
        controls = balance.match(prediction.controls,self.balance)
        p = torch.as_tensor(controls,device=self.device,dtype=torch.float32)[None]
        f0 = torch.as_tensor(plan.pitch,device=self.device,dtype=torch.float32)[None,:,None]
        gesture = prediction.gesture(expression,self.device)
        cue = None
        if techniques is not None:
            from ..techniques import Techniques
            if not isinstance(techniques,Techniques):
                raise ValueError("Expected score-aligned technique curves")
            techniques.validate(prediction.score_sha256,plan.lead,samples,"auto")
            cue = techniques.for_plan(prediction,p)
            p = cue.condition(p)
        y = self.wave.synthesize_controls(p,f0,seed=seed,gesture=gesture)
        if cue is not None:
            y = cue.apply(y)
        audio = prediction.gate(y[0].cpu().numpy())
        if len(audio)!=samples or not np.isfinite(audio).all():
            raise ValueError("Inconsistent generated waveform")
        return audio
