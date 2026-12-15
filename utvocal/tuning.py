"""A compact score-only pitch prior. Relative intervals make the controls transposition-invariant."""
from dataclasses import dataclass
import json

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .dsp import HOP, SR
from .score import hiragana, pitch_plan


FORMAT = "utvocal.tuning.v2"
TAU = (.022,.06,.15,.36)
CONTEXT = 4+2*(1+5*len(TAU))
CHANNELS = CONTEXT+2*4*5
LIMIT = 240.


def onset_class(lyric):
    """Four broad written onset classes. Unknown aliases use the shared prior."""
    cells = ("あいうえおぁぃぅぇぉ", "なにぬねのまみむめもやゆよゃゅょらりるれろわをゐゑん",
             "がぎぐげござじずぜぞだぢづでどばびぶべぼゔ", "かきくけこさしすせそたちつてとはひふへほぱぴぷぺぽっ")
    text = hiragana(lyric.lstrip("?")).split()
    if not text:
        return 4
    syllable = text[1] if len(text)>1 and text[0] in ("a","i","u","e","o","n","N","-") else text[0]
    return next((i for i,s in enumerate(cells) if syllable[0] in s),4)


def design(units, samples, lead):
    """Features from written notes only. No analysis frames, speaker IDs or measured phone times."""
    if not units or samples <= 0 or lead < 0:
        raise ValueError("Invalid pitch timeline")
    t = (np.arange((samples+lead+HOP-1)//HOP)+.5)*HOP-lead
    onset = np.array([u.note.start for u in units])
    stop = np.array([u.note.end for u in units])
    pitches = np.array([u.note.midi for u in units], dtype=float)
    if (onset[0]<0 or (stop<=onset).any() or (stop[:-1]>onset[1:]).any()
            or not np.isfinite(pitches).all() or (pitches<0).any() or (pitches>127).any()):
        raise ValueError("Expected ordered, non-overlapping MIDI notes")
    k = np.maximum(0,np.searchsorted(onset,t,side="right")-1)
    voiced = (t>=onset[k]) & (t<stop[k])
    length = (stop-onset)/SR
    age = ((t-onset[k])/SR).clip(min=0)
    left = (length[k]-age).clip(min=0)
    portion = (age/length[k]).clip(0,1)
    columns = [np.ones_like(t), np.log(length[k].clip(.06,2.)), portion, portion*(1-portion)]
    phonetic = []
    labels = np.asarray([onset_class(u.note.lyric) for u in units])
    for step, distance in ((-1,age),(1,left)):
        neighbor = (k+step).clip(0,len(onset)-1)
        adjacent = (stop[neighbor]==onset[k]) if step<0 else (stop[k]==onset[neighbor])
        interval = ((pitches[neighbor]-pitches[k])/6).clip(-2.,2.)*adjacent
        columns.append(adjacent)
        for tau in TAU:
            e = np.exp(-distance/tau)
            columns.extend((e, e*adjacent, e*interval, e*abs(interval), e*np.tanh(3*interval)))
        tag = labels[k if step<0 else neighbor]
        early, late = np.exp(-distance/.035), np.exp(-distance/.13)
        for cls in range(4):
            match = (tag==cls) & (adjacent if step>0 else True)
            phonetic.extend(match*col for col in (early,late,early*interval,late*interval,late*abs(interval)))
    raw = np.stack(columns+phonetic,1)*voiced[:,None]
    # Limit discontinuities without spreading a correction through a rest.
    connected = np.r_[False,stop[:-1]==onset[1:]]
    group = np.where(voiced,(~connected).cumsum()[k],0)
    pad = np.pad(raw,((2,2),(0,0)),mode="edge")
    g = np.pad(group,2,mode="edge")
    kernel = (1,2,3,2,1)
    x = np.zeros_like(raw)
    weights = np.zeros_like(t)
    for i,w in enumerate(kernel):
        mask = w*(g[i:i+len(t)]==group)
        x += pad[i:i+len(t)]*mask[:,None]
        weights += mask
    return (x/weights[:,None]).astype("float32"), voiced


def apply_correction(base, delta, on):
    if delta.shape!=base.shape or on.shape!=base.shape or not np.isfinite(delta).all():
        raise ValueError("Expected one finite score prediction per frame")
    result = np.where(on,base+delta.clip(-LIMIT,LIMIT),base)
    # Smooth within each voiced run only. No information crosses a rest.
    edges = np.flatnonzero(np.diff(np.r_[False,on,False]))
    for a,b in edges.reshape(-1,2):
        result[a:b] = gaussian_filter1d(result[a:b],2.,mode="nearest")
    return np.clip(result,base-LIMIT,base+LIMIT).clip(-6900.,5800.).astype("float32")


@dataclass(frozen=True)
class Tuner:
    layers: tuple
    provenance: dict

    def correction(self, features):
        x = features
        for i,(weight,bias) in enumerate(self.layers):
            x = x@weight+bias
            if i < len(self.layers)-1:
                x = np.tanh(x)
        return x[:,0]*100.

    def predict(self, units, samples, lead):
        features, on = design(units,samples,lead)
        base = pitch_plan(units,samples,lead,vibrato=False)
        return apply_correction(base,self.correction(features),on)

    def validate(self):
        if not 1<=len(self.layers)<=4 or not isinstance(self.provenance,dict):
            raise ValueError("Unsupported tuning model")
        n = CHANNELS
        for weight,bias in self.layers:
            if (weight.ndim!=2 or weight.shape[0]!=n or not 1<=weight.shape[1]<=256
                    or bias.shape!=(weight.shape[1],) or not np.isfinite(weight).all()
                    or not np.isfinite(bias).all()):
                raise ValueError("Invalid tuning weights")
            n = weight.shape[1]
        if n!=1:
            raise ValueError("Expected a single pitch offset")

    def save(self,path):
        self.validate()
        payload = dict(format=FORMAT, hop=HOP, sample_rate=SR, provenance=self.provenance,
                       layers=[dict(weight=w.tolist(),bias=b.tolist()) for w,b in self.layers])
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x",encoding="utf8") as f:
            json.dump(payload,f,allow_nan=False)

    @classmethod
    def load(cls,path):
        if path.stat().st_size>8<<20:
            raise ValueError("Oversize tuning file")
        state = json.loads(path.read_text(encoding="utf8"))
        if (not isinstance(state,dict) or state.get("format")!=FORMAT
                or state.get("hop")!=HOP or state.get("sample_rate")!=SR):
            raise ValueError("Unsupported tuning file")
        try:
            out = cls(tuple((np.asarray(r["weight"],np.float32),np.asarray(r["bias"],np.float32))
                            for r in state["layers"]),state["provenance"])
            out.validate()
        except (KeyError,TypeError,OverflowError) as e:
            raise ValueError("Invalid tuning file") from e
        return out
