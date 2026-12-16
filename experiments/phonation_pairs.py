"""One singer, same written vowel and pitch, different prompted voice qualities.

Local non-commercial evaluation only. Read the original WAVs directly from
the archive. Only aggregates leave memory. No fitting or voice profile.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf

from experiments import voice_qualities as vq
from utvocal.provenance import sha256


CREDIT = dict(author="Polina Proutskova (2012)",title="Phonation modes dataset",
              url="https://osf.io/pa3ha/",license="CC BY-NC-SA",terms="https://osf.io/download/3whbj/",
              changes="Non-commercial local analysis of resampled energy-centered paired vowel excerpts")
HASH = "08f82c7241bd45970e15a64af2e913a3207f2005bada931db6435c8291d79a1f"
VOWELS = ("A","I","U","E","O","AE","OE","UE","Y")
MODES = ("neutral","breathy","flow","pressed","pressedta")
# The supplied note list uses B for B-flat, H for B natural.
NOTES = {"C":0,"D":2,"E":4,"F":5,"G":7,"A":9,"B":10,"H":11}


def parse(name):
    if not (name.startswith("cut/") and name.endswith(".wav")):
        return None
    m = re.fullmatch(r"cut/([a-hA-H])([345])(#?)_([A-Z]+)_([a-z]+)(?:_([23]))?\.wav",name)
    if not m:
        raise ValueError("Unexpected source file name")
    note,octave,sharp,vowel,mode,take = m.groups()
    midi = 12*(int(octave)+1)+NOTES[note.upper()]+int(bool(sharp))
    if vowel not in VOWELS or mode not in MODES or not 57<=midi<=79:
        raise ValueError("Unknown vowel, note or mode")
    return (midi,vowel,mode),int(take or 1)


def excerpts(path):
    if sha256(path)!=HASH:
        raise ValueError("Use ND357A_24bit_cut_ALL.zip from the original release")
    seen,setups = set(),Counter()
    with ZipFile(path) as source:
        for item in source.infolist():
            info = parse(item.filename)
            if info is None:
                continue
            key,take = info
            if not 0<item.file_size<2**20:
                raise ValueError("Unexpected recording size")
            with sf.SoundFile(io.BytesIO(source.read(item))) as f:
                if (f.samplerate,f.channels,f.subtype)!=(96000,1,"PCM_24"):
                    raise ValueError("Expected original mono PCM24 at 96 kHz")
                x = f.read(dtype="float32")
            checksum = hashlib.sha256(x).digest()
            if checksum in seen or setups[key,take]:
                raise ValueError("Repeated PCM or note / vowel / mode / take")
            seen.add(checksum)
            setups[key,take]+=1
            yield key,take,vq.excerpt(x,96000)
    if len(seen)!=909 or sum(t==1 for k,t in setups)!=825:
        raise ValueError("Incomplete archive")


def stable(a,b,note,*,tolerance=50.,anchor=100.):
    origin = (note-69)*100.
    return (a.pitch is not None and b.pitch is not None
            and abs(a.pitch-b.pitch)<=tolerance
            and max(abs(a.pitch-origin),abs(b.pitch-origin))<=anchor)


def proxy(pairs,db=-5.):
    if not pairs:
        return dict(n=0)
    gap = np.array([b.values["h1h2_db"]-a.values["h1h2_db"] for a,b in pairs])
    return dict(n=len(gap),lower=int((gap<0).sum()),median=float(np.median(gap)),fixed_db=db,
                zero_mae=float(abs(gap).mean()),fixed_mae=float(abs(gap-db).mean()),
                better=int((abs(gap-db)<abs(gap)).sum()))


def subset(data,mode,*,ref="neutral",limit=50.):
    pairs = []
    for (midi,vowel,name),recording in sorted(data.items()):
        source = data.get((midi,vowel,ref))
        if name==mode and source is not None:
            pairs.append((midi,vowel,source,recording))
    group = [(m,v,a,b) for m,v,a,b in pairs if stable(a,b,m,tolerance=limit)]
    def contrast(rows):
        return vq.contrast([(0,a,b) for m,v,a,b in rows],max_cents=limit)
    def pressure(rows):
        return proxy([(a,b) for _,_,a,b in rows])
    answer = contrast(pairs)
    selected = contrast(group)["matched"]
    return dict(paired=answer["all"],stable=answer["stable"],near=answer["matched"],selected=selected,
                pressure=pressure(group),
                by_vowel={v:pressure([r for r in group if r[1]==v]) for v in VOWELS},
                by_note={f"{lo}-{hi}":pressure([r for r in group if lo<=r[0]<=hi])
                         for lo,hi in ((57,62),(63,68),(69,74),(75,79))})


def audit(path):
    data,other = {},[]
    for key,take,x in excerpts(path):
        m = vq.analyze(x)
        if take==1:
            data[key] = m
        else:
            other.append((key,m))
    repeats = defaultdict(list)
    for key,entry in other:
        if stable(data[key],entry,key[0]):
            repeats[key[2]].append((data[key],entry))
    all_rows = {k:vq.summary(m for (_,_,s),m in data.items() if k==s) for k in MODES}
    if [all_rows[k]["n"] for k in MODES]!=[207,207,128,139,144]:
        raise ValueError("Incomplete first-take data")
    return dict(credit=CREDIT,proof=dict(source=HASH,script=sha256(Path(__file__)),meter=sha256(Path(vq.__file__))),
                rows=all_rows,repeat_count=len(other),repeat_proxy={k:proxy(v) for k,v in repeats.items()},
                comparisons={k:subset(data,k) for k in MODES[1:]},
                closer_pitch={k:subset(data,k,limit=25.) for k in MODES[1:]},
                flow_to_pressed=subset(data,"pressed",ref="flow"))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix!=".json" or a.out.resolve().is_relative_to(a.archive.resolve().parent)):
        p.error("Use a new JSON report outside the source directory")
    report = audit(a.archive)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(report,f,ensure_ascii=False,allow_nan=False,indent=2)
    print({k:v["pressure"] for k,v in report["comparisons"].items()})
