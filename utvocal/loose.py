"""Offline, read-only indexing of one pronunciation or material per WAV."""
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.fft import rfft

from . import periodicity, resampling
from .dsp import HOP, SR
from .inference import load_audio
from .provenance import sha256
from .score import hiragana
from .voicebank import scan


FORMAT = "utvocal.loose.v1"
# One conservative CV spelling per Japanese mora. Ambiguous or unsupported
# names remain available as literal filenames until edited in the local index.
KANA = {}
for spellings,characters in (
    ("a i u e o","あいうえお"),("ka ki ku ke ko","かきくけこ"),("ga gi gu ge go","がぎぐげご"),
    ("sa shi su se so","さしすせそ"),("za ji zu ze zo","ざじずぜぞ"),("ta chi tsu te to","たちつてと"),
    ("da de do","だでど"),("na ni nu ne no","なにぬねの"),("ha hi fu he ho","はひふへほ"),
    ("ba bi bu be bo","ばびぶべぼ"),("pa pi pu pe po","ぱぴぷぺぽ"),("ma mi mu me mo","まみむめも"),
    ("ya yu yo","やゆよ"),("ra ri ru re ro","らりるれろ"),("wa wo n","わをん")):
    KANA.update(zip(spellings.split(),characters,strict=True))
for stem,kana in zip("ky gy sh j ch ny hy by py my ry".split(),"きぎしじちにひびぴみり",strict=True):
    for v,suffix in zip("auo","ゃゅょ",strict=True):
        KANA[stem+v] = kana+suffix
KANA.update(fa="ふぁ",fi="ふぃ",fe="ふぇ",fo="ふぉ",ti="てぃ",di="でぃ",tu="とぅ",du="どぅ",
            wi="うぃ",we="うぇ",ye="いぇ",tsa="つぁ",tsi="つぃ",tse="つぇ",tso="つぉ")


def name_of(file,japanese):
    stem = Path(file).stem.strip()
    if not stem or any(ord(c)<32 for c in stem):
        raise ValueError("Choose a printable sample filename")
    if japanese:
        if stem.lower() in KANA:
            return KANA[stem.lower()],"romaji"
        if re.fullmatch("[ぁ-ゖァ-ヶー]+",stem):
            return hiragana(stem),"kana"
    return stem,"literal"


def _frame_windows(x,width):
    n = (len(x)+HOP-1)//HOP
    margin = (width-HOP)//2
    padded = np.pad(x,(margin,margin+n*HOP-len(x)))
    return np.lib.stride_tricks.sliding_window_view(padded,width)[::HOP]


def _segments(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)


def sonorant_ms(alias):
    """Weak duration anchors from NIT SONG070 F001. See docs/loose.md for the split."""
    if alias in ("うぃ","うぇ"):
        return 70
    if alias=="いぇ":
        return 90
    if alias:
        for initial,ms in (("まみむめもなにぬねのわ",70),("やゆよ",90),("らりるれろ",50)):
            if alias[0] in initial:
                return ms
    return None


def _vowel(x,db,lo,hi,alias,issues):
    # A steady pitched nucleus should start after frication or a stop. Match
    # its relative band pattern to stable frames later in this same clip.
    windows = _frame_windows(x,periodicity.WINDOW)
    freq = np.fft.rfftfreq(periodicity.WINDOW,1/SR)
    edges = np.searchsorted(freq,(0,450,950,1750,2700,4200,6600))
    scores,hz,patterns = [],[],[]
    window = np.hanning(periodicity.WINDOW)
    for i in range(0,len(windows),256):
        part = windows[i:i+256]
        pitch,score = periodicity.periodic(part)
        power = abs(rfft(window*part))**2
        bands = np.add.reduceat(power,edges,axis=1)
        relative = bands/np.maximum(bands.sum(1,keepdims=True),1e-12)
        patterns.append(10*np.log10(relative+1e-5))
        hz.append(pitch)
        scores.append(score)
    strength = np.concatenate(scores)
    pitch = np.concatenate(hz)
    shape = np.concatenate(patterns)
    t = np.arange(len(db))
    voiced = (strength>.65)&(db>-18)&(t>=lo)&(t<hi)
    support = voiced&(t>=lo+.3*(hi-lo))&(t<=lo+.85*(hi-lo))
    if support.sum()<5:
        support = voiced
    if support.sum()<5:
        return lo,None
    ref = np.median(shape[support],axis=0)
    deviation = np.mean(abs(shape-ref),axis=1)
    def first(mask,count=5):
        return next((int(a) for a,b in _segments(mask) if b-a>=count),None)
    a = first(voiced&(deviation<9.))
    if a is None:
        return lo,None
    prior = sonorant_ms(alias)
    if prior is not None:
        # Nasals and glides can be periodic long before the vowel. The
        # duration prior only chooses among acoustically plausible times.
        b = first(voiced&(deviation<5.))
        delay = min(round(prior*SR/(1000*HOP)),(hi-lo)//2)
        expected = lo+delay
        if b is None or b-a>=12 or abs(a-expected)>=10:
            issues.append("ambiguous_anchor")
        limit = a if b is None else b
        candidate = min(max(expected,a),limit)
        if candidate-lo<delay//2:
            issues.append("early_voicing")
            candidate = lo+delay//2
        a = candidate
    elif alias:
        # An unvoiced onset can end before the spectrum fully settles.
        # Use the first sustained voiced rise relative to this take's core.
        onset = first(voiced&(db>np.median(db[support])-8.),4)
        if onset is not None:
            if abs(onset-a)>=12:
                issues.append("ambiguous_anchor")
            a = onset
    return a,float(np.median(pitch[support]))


def timing(x,native_rate,native_samples,*,material=False,alias=None):
    """Return points in the original WAV clock. The stop index is exclusive."""
    if (x.ndim!=1 or not len(x) or not np.isfinite(x).all()
            or min(native_samples,native_rate)<1):
        raise ValueError("Invalid WAV or sample clock")
    windows = _frame_windows(x,2*HOP)
    levels = np.sqrt(np.mean(windows.astype(float)**2,axis=1))
    peak = levels.max()
    if peak<1e-6:
        raise ValueError("Silent clip")
    db = 20*np.log10(np.maximum(levels/peak,1e-8))
    floor = float(np.percentile(db,10))
    threshold = max(-42.,floor+8.) if floor < -23 else -42.
    active = (uniform_filter1d((db>threshold).astype(float),3,mode="nearest")>.5)|(db>-12)
    idx = np.flatnonzero(active)
    lo,hi = int(idx[0]),int(idx[-1]+1)
    issues = []
    if any(b-a>=24 for a,b in _segments(~active[lo:hi])):
        issues.append("multiple_regions")
    if hi-lo < 12:
        issues.append("short")
    if peak<.001:
        issues.append("quiet")
    anchor,pitch = (lo,None) if material else _vowel(x,db,lo,hi,alias,issues)
    if not material and pitch is None:
        issues.append("uncertain_vowel")
    if anchor-lo>90:
        issues.append("long_lead")
    def point(frame):
        return round(frame*HOP*native_rate/SR)
    start = max(0,point(lo-3))
    end = min(native_samples,point(hi+5))
    start = min(start,end-1)
    at = max(start,min(point(anchor),end-1))
    fixed = min(end,at+round(.06*native_rate),at+(end-at)//3)
    return dict(start_sample=start,anchor_sample=at,fixed_end_sample=fixed,end_sample=end,
                overlap_samples=min(round(.005*native_rate),at-start),
                voiced_hz=pitch,flags=issues)


def build(root,*,japanese=False,material=False):
    """Never open oto.ini or prefix.map, even if the user stores them nearby."""
    inventory = scan(root,audio_only=True)
    rows,diagnostics = [],list(inventory["diagnostics"])
    for wav,info in inventory["audio"].items():
        path = root/wav
        try:
            alias,kind = name_of(wav,japanese)
            x = load_audio(path,resampler=resampling.VERSION)
            estimate = timing(x,info["sample_rate"],info["samples"],material=material,
                              alias=alias if kind!="literal" else None)
            rows.append(dict(wav=wav,sha256=sha256(path),sample_rate=info["sample_rate"],
                             samples=info["samples"],alias=alias,label_source=kind,**estimate))
        except (OSError,ValueError) as error:
            diagnostics.append(dict(file=wav,line=0,message=str(error)))
    by_alias = defaultdict(list)
    for r in rows:
        by_alias[r["alias"]].append(r["wav"])
    for name,paths in by_alias.items():
        if len(paths)>1:
            diagnostics.append(dict(file=paths[0],line=0,message="Ambiguous alias "+name))
    return dict(format=FORMAT,material=material,japanese=japanese,clips=rows,diagnostics=diagnostics)


def save(root,destination,**options):
    if destination.suffix.lower()!=".json" or destination.resolve().is_relative_to(root.resolve()):
        raise ValueError("Write a new sample index outside the source directory")
    if destination.exists():
        raise FileExistsError(destination)
    info = build(root,**options)
    destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open("x",encoding="utf8") as stream:
        json.dump(info,stream,ensure_ascii=False,indent=2,allow_nan=False)
    return info


def _unique(items):
    obj = {}
    for key,value in items:
        if key in obj:
            raise ValueError("Duplicate key in sample index")
        obj[key] = value
    return obj


def read(root,path):
    """Accept user edits to aliases and landmarks. Resolve only inventoried names."""
    data = json.loads(path.read_text(encoding="utf-8-sig"),object_pairs_hook=_unique)
    if (not isinstance(data,dict) or data.get("format")!=FORMAT or not isinstance(data.get("clips"),list)
            or type(data.get("material")) is not bool):
        raise ValueError("Invalid loose sample index")
    index = scan(root,audio_only=True)
    rows,aliases,files = [],defaultdict(list),{}
    for i,item in enumerate(data["clips"],1):
        if not isinstance(item,dict) or not isinstance(item.get("wav"),str):
            raise ValueError("Invalid sample record")
        wav = item["wav"]
        if wav not in index["audio"]:
            raise ValueError("Missing or unrecognized sample "+wav)
        info = index["audio"][wav]
        if wav not in files:
            files[wav] = sha256(root/wav)
        if (files[wav]!=item.get("sha256") or info["sample_rate"]!=item.get("sample_rate")
                or info["samples"]!=item.get("samples")):
            raise ValueError("Sample changed since indexing: "+wav)
        alias = item.get("alias")
        if (not isinstance(alias,str) or not alias or alias!=alias.strip()
                or any(ord(c)<32 for c in alias)):
            raise ValueError("Invalid sample alias")
        points = [item.get(key) for key in ("start_sample","anchor_sample","fixed_end_sample",
                                            "end_sample","overlap_samples")]
        start,anchor,fixed,end,overlap = points
        if (any(type(x) is not int for x in points) or not 0<=start<=anchor<=fixed<=end<=info["samples"]
                or anchor>=end or not 0<=overlap<=anchor-start):
            raise ValueError("Invalid landmarks for "+alias)
        ms = 1000./info["sample_rate"]
        aliases[alias].append(len(rows))
        rows.append(dict(wav=wav,alias=alias,source="loose",line=i,start_sample=start,end_sample=end,
                         offset_ms=start*ms,cutoff_ms=(start-end)*ms,preutterance_ms=(anchor-start)*ms,
                         consonant_ms=(fixed-start)*ms,overlap_ms=overlap*ms))
    index.update(entries=rows,duplicate_aliases={k:v for k,v in aliases.items() if len(v)>1},
                 sample_hashes=files,material=data["material"])
    return index
