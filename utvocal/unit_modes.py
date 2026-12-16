"""Optional per-interval pitch policy for banks containing pitched and unpitched units.

A selection is shared by all aliases of a physical recording interval. Detection
suggests a route, never invents a phone, and can be overridden in the saved JSON.
"""
from collections import defaultdict
from copy import copy
from dataclasses import dataclass
import json

import numpy as np

from . import periodicity as pm, resampling
from .completion import interval
from .dsp import HOP, SR
from .expression import EFFORT, unique_keys
from .inference import load_audio
from .phrase import Phrase, PhraseRenderer
from .provenance import sha256
from .runtime_v2 import V2Codec
from .score import layout, pitch_plan
from .voicebank import scan


FORMAT = "utvocal.unit_modes.v1"
PITCHED, MATERIAL = "pitched", "material"


def estimate(wave):
    """Require sustained pitch support above the V2 carrier's activation floor."""
    x = np.asarray(wave, np.float32)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite mono audio")
    if len(x) < pm.WINDOW:
        return dict(mode=MATERIAL, active=0, stable=0, run_ms=0, review=True)
    frames = np.lib.stride_tricks.sliding_window_view(x,pm.WINDOW)[::SR//100]
    rms = np.sqrt(np.einsum("ij,ij->i",frames,frames)/pm.WINDOW)
    active = rms > max(.001,.08*rms.max())
    selected = np.flatnonzero(active)
    hz = np.zeros(len(frames))
    strong = np.zeros(len(frames),bool)
    if len(selected):
        values = [pm.periodic(frames[selected[i:i+512]]) for i in range(0,len(selected),512)]
        hz[active] = np.concatenate([pair[0] for pair in values])
        strong[active] = np.concatenate([pair[1] for pair in values]) >= .5
    # Ignore isolated ringing and rapidly jumping estimates. Break runs on any
    # missing frame or jumps greater than a semitone in a 10 ms hop.
    ratio = np.maximum(hz,1.)
    stable = strong[1:] & strong[:-1] & (abs(np.diff(np.log2(ratio))) <= 1./12)
    gaps = np.flatnonzero(np.r_[True,~stable,True])
    longest = int(np.max(np.diff(gaps))-1)
    supported = int(stable.sum())
    fraction = supported/max(1,int(active.sum())-1)
    # Short rattles can contain ringing but only for part of the event.
    # A long, noisy sustained tone can support many brief stable runs.
    use = ((longest >= 5 and fraction >= .7) or
           (longest >= 3 and supported >= 40 and fraction >= .18))
    uncertain = (fraction < .7 if use else fraction > .1 or longest >= 3)
    return dict(mode=PITCHED if use else MATERIAL, active=int(active.sum()),
                stable=supported, run_ms=longest*10, review=bool(uncertain or active.sum() < 8))


def inventory(report):
    groups = defaultdict(set)
    for entry in report["entries"]:
        groups[interval(entry)].add(entry["alias"])
    if not groups:
        raise ValueError("No usable intervals in this voicebank")
    return {k:sorted(v) for k,v in sorted(groups.items())}


def fingerprint(root,name):
    path = (root/name).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError("Unit outside this bank")
    return sha256(path)


def save(bank,destination,*,encoding=None):
    root = bank.resolve(strict=True)
    if destination.suffix.lower() != ".json" or destination.resolve().is_relative_to(root):
        raise ValueError("Write unit modes as JSON outside the voicebank")
    groups = inventory(scan(root,encoding))
    files = {name:fingerprint(root,name) for name in sorted({k[0] for k in groups})}
    rows = []
    for (name,first,last),aliases in groups.items():
        audio = load_audio(root/name,start=first,stop=last,resampler=resampling.VERSION)
        rows.append(dict(wav=name,start_sample=first,end_sample=last,aliases=aliases,**estimate(audio)))
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open("x",encoding="utf8") as f:
        json.dump(dict(format=FORMAT,files=files,units=rows),f,indent=2,ensure_ascii=False,allow_nan=False)
    return rows


@dataclass(frozen=True)
class Modes:
    decisions: dict
    hashes: dict

    def route(self,entry):
        values = {self.decisions[interval(r)] for r in entry.get("completion",(entry,))}
        if len(values) != 1:
            raise ValueError("Cannot splice pitched and material donors for one CV")
        return values.pop()

    def pitch(self,units,samples,lead,*,flat=False,tuner=None):
        if tuner is not None and flat:
            raise ValueError("Choose one source of pitch")
        voiced = tuple(u for u in units if self.route(u.entry)==PITCHED)
        if tuner is not None:
            if not voiced:
                raise ValueError("No pitched units for automatic tuning")
            return tuner.predict(voiced,samples,lead)
        # Keep the common time grid even in a percussion-only phrase.
        return pitch_plan(voiced or units,samples,lead,flat=flat or not voiced)

    @classmethod
    def read(cls,bank,report,path):
        root = bank.resolve(strict=True)
        if path.stat().st_size > 64<<20:
            raise ValueError("Oversize unit mode table")
        obj = json.loads(path.read_text("utf-8-sig"),object_pairs_hook=unique_keys)
        if (not isinstance(obj,dict) or obj.get("format")!=FORMAT
                or not isinstance(obj.get("files"),dict) or not isinstance(obj.get("units"),list)):
            raise ValueError("Invalid unit mode table")
        groups = inventory(report)
        files,decisions = obj["files"],{}
        if set(files)!={k[0] for k in groups}:
            raise ValueError("Voicebank files changed since import")
        for row in obj["units"]:
            if (not isinstance(row,dict) or not isinstance(row.get("wav"),str)
                    or any(type(row.get(key))!=int for key in ("start_sample","end_sample"))
                    or row.get("mode") not in (PITCHED,MATERIAL)):
                raise ValueError("Expected one pitched or material choice per interval")
            k = interval(row)
            if k not in groups or k in decisions or row.get("aliases")!=groups[k]:
                raise ValueError("Changed interval, alias or duplicate unit")
            decisions[k] = row["mode"]
        if set(decisions)!=set(groups):
            raise ValueError("Incomplete mode assignment")
        return cls(decisions,files)


class _Output(PhraseRenderer):
    """Reuse phrase validation and mixing. Only the physical unit decoder changes."""

    def __init__(self,owner,enabled):
        self.owner = owner
        self.codec = owner.pitched.codec
        self.enabled = enabled

    def _render_unit(self,unit,source,pitch,start,expression,techniques,index,material_effects):
        route = self.owner.modes.route(unit.entry)
        if route == PITCHED:
            return self.owner.pitched._render_unit(unit,source,pitch,start,expression,techniques,index)
        # No pitched cues or oscillator on nonperiodic intervals. Validate the
        # expression locally to allow tension on adjacent pitched notes.
        if expression is not None and not self.enabled:
            frames = (unit.end-unit.start+HOP-1)//HOP
            position = start/HOP+np.arange(frames)
            lo,hi = int(position[0]),int(np.ceil(position[-1]))+1
            if np.delete(expression.values[lo:hi],EFFORT,axis=1).any():
                raise ValueError("Enable material effects for non-effort edits on material intervals")
        return self.owner.material._render_unit(unit,source,np.zeros_like(pitch),start,
                                                expression,None,index,self.enabled)


class Renderer:
    def __init__(self,bank,codec,material,table,cache=None,*,encoding=None):
        if (not isinstance(codec,V2Codec) or codec.mode not in ("auto","mixed")
                or not isinstance(material,V2Codec) or material.mode!=MATERIAL
                or material.device!=codec.device or material.checkpoint!=codec.checkpoint):
            raise ValueError("Use the same V2 weights and device for both pitch routes")
        self.pitched = PhraseRenderer(bank,codec,cache,encoding=encoding)
        self.report = self.pitched.report
        self.modes = Modes.read(bank,self.report,table)
        # _fingerprint checks the audio digest lazily when fetching a unit,
        # including when its feature packet is cached. Never read paths from JSON.
        self.report["sample_hashes"] = self.modes.hashes
        self.material = copy(self.pitched)
        self.material.codec = material
        self.material.sources = {}

    @property
    def cache_hits(self):
        return self.pitched.cache_hits+self.material.cache_hits

    def prepare(self,score,*,flat=False,tuner=None,complete_cv=False):
        units = layout(score,self.report,complete_cv=complete_cv)
        lead = max(0,-units[0].start)
        pitch = self.modes.pitch(units,score.samples,lead,flat=flat,tuner=tuner)
        def prepare(unit):
            route = self.modes.route(unit.entry)
            renderer = self.pitched if route==PITCHED else self.material
            return renderer._prepare_source(unit.entry)
        return Phrase(units,tuple(map(prepare,units)),lead,score.samples+lead,pitch)

    def render(self,phrase,pitch=None,*,expression=None,techniques=None,material_effects=False):
        routes = {self.modes.route(u.entry) for u in phrase.units}
        if material_effects and (MATERIAL not in routes or expression is None):
            raise ValueError("Material effects require material units and an expression")
        if PITCHED not in routes and (pitch is not None or techniques is not None):
            raise ValueError("No pitched units for a pitch edit or pitched technique")
        return _Output(self,material_effects).render(phrase,pitch,expression=expression,techniques=techniques)
