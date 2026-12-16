"""Check onset evidence against real same-vowel CVs, without fitting a classifier.

No learned metric. Compare relative band powers in a short region ending at
the nucleus. Allow a small *relative* clock error without choosing a different
shift for every band. Report the two retrieval directions and level alone.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import initial_context as ic, initial_probe as ip, initial_reference as ir
from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP
from utvocal.provenance import sha256
from utvocal.voicebank import scan


COUNT = len(ip.ROWS)
N = np.flatnonzero(ip.OFFSETS==0).item()
STEPS = np.arange(-24,0)
DB = 100./np.log(10.)


def descriptors(clips):
    """Reference gain uses the local vowel. Only the onset region is compared."""
    clips = np.asarray(clips)
    if clips.ndim!=3 or clips.shape[1:]!=(len(ip.OFFSETS),ac.CHANNELS) or not np.isfinite(clips).all():
        raise ValueError("Expected 52 frames per item")
    p = np.median(clips[:,N+4:N+16,ac.LEVEL],axis=1)
    level = clips[:,:,:1]
    bands = clips[:,:,ac.BANDS][:,:,:9]
    return {k:((v-p[:,None,None])*DB).clip(-60,12) for k,v in (("level",level),("bands",bands))}


def distance(x,y):
    """Symmetric L1 in dB, with a single global lag in {−20,−10,0,10,20} ms."""
    if x.ndim!=3 or y.shape!=x.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Incompatible galleries")
    losses = []
    for j in range(-2,3):
        left = x[:,None,N+STEPS+j]
        right = y[None,:,N+STEPS-j]
        losses.append(abs(left-right).mean(axis=(-1,-2)))
    return np.min(losses,0)


def lookup(d):
    if d.shape!=(COUNT,COUNT) or not np.isfinite(d).all() or d.min()<0:
        raise ValueError("Use one ordered gallery of 11 distinct CVs per vowel")
    def indices(a):
        # Missing signal or a tie must never benefit the first or true class.
        return np.where((a==a.min(1,keepdims=True)).sum(1)==1,a.argmin(1),-1)
    def margin(a):
        other = a.copy()
        np.fill_diagonal(other,np.inf)
        return other.min(1)-a.diagonal()
    return dict(db=d.diagonal(),forward=indices(d),inverse=indices(d.T),
                margin=margin(d),reverse_margin=margin(d.T))


def compare(synthetic,recorded):
    x,y = descriptors(synthetic),descriptors(recorded)
    return {k:lookup(distance(x[k],y[k])) for k in x}


def encode(results):
    return {k:{name:value.tolist() for name,value in row.items()} for k,row in results.items()}


def summary(rows):
    if not rows:
        raise ValueError("No CV rows")
    out = {}
    for mode in rows[0]:
        blocks = [r[mode] for r in rows]
        data = {k:np.array([q[k] for q in blocks]) for k in blocks[0]}
        stats = {}
        for k,x in data.items():
            if x.shape!=(len(rows),COUNT):
                raise ValueError("Unpaired comparisons")
            if k in ("forward","inverse"):
                hit = x==np.arange(COUNT)
                stats[k] = dict(correct=int(hit.sum()),by_class=hit.sum(0).tolist())
            else:
                stats[k] = float(x.mean())
        out[mode] = dict(total=len(rows)*COUNT,**stats)
    return out


def gallery(bank,engine,key,midi,proof):
    """The common gallery consists solely of disjoint original utterances."""
    items = {}
    for row,e,path,pre in ir.query(bank,engine,key,midi):
        digest = row["source"]
        if digest not in proof or any(proof[digest][k]!=row[k] for k in row):
            raise ValueError("Unexpected OTO, pitch or waveform")
        x,anchor = ic.entry(path,e)
        if anchor!=pre:
            raise ValueError("Inconsistent landmark")
        items[row["role"],row["vowel"]] = row,ir.waveform(x,anchor)
    if len(items)!=COUNT*5:
        raise ValueError("Missing CVs")
    return items


def matrix(panel,vowel):
    return np.stack([panel[k,vowel][1] for k in ip.ROWS])


def exclude(panel,vowel):
    return {k:z for k,z in panel.items() if k[1]!=vowel}


def held_vowel(panel,vowel):
    """Same-bank, completely different vowel recordings supply the rows."""
    src = exclude(panel,vowel)
    if len(src)!=4*COUNT:
        raise ValueError("Expected 4 other vowels per row")
    ref = matrix(panel,vowel)
    values = [matrix(src,k) for k in ip.VOWELS if k!=vowel]
    a = descriptors(ref)
    b = [descriptors(v) for v in values]
    # Take the median of the FOUR distances, not a smoothed waveform.
    return {key:lookup(np.median([distance(a[key],q[key]) for q in b],0)) for key in a}


def read_sources(a):
    frozen = json.loads(a.reference.read_text(encoding="utf8"))
    by_source = {r["source"]:r for r in frozen["cases"]}
    if len(by_source)!=495 or frozen["script"]!=sha256(Path(ir.__file__)):
        raise ValueError("Use the fixed 495-recording study")
    return by_source


def run(a):
    started = time.perf_counter()
    proof = read_sources(a)
    mapping = json.loads(ir.PROFILE.read_text(encoding="utf8"))["layers_midi"]
    all_rows = {}
    for root,keys in ((a.cv,{"CV":65}),(a.tyc,mapping)):
        engine = SimpleNamespace(report=scan(root))
        for layer,note in keys.items():
            all_rows[layer] = g = gallery(root,engine,layer,note,proof)
            print(layer,len(g),round(time.perf_counter()-started,2),flush=True)
    conditions = defaultdict(list)
    for layer,panel in all_rows.items():
        for v in ip.VOWELS:
            def record(key,results):
                conditions[key].append(dict(layer=layer,vowel=v,values=encode(results)))
            record("other_vowels",held_vowel(panel,v))
            if layer=="CV":
                continue
            inp = matrix(panel,v)
            record("other_speaker",compare(inp,matrix(all_rows["CV"],v)))
            alternate = [descriptors(matrix(g,v)) for k,g in all_rows.items() if k not in ("CV",layer)]
            x = descriptors(inp)
            result = {k:lookup(np.median([distance(q,g[k]) for g in alternate],0)) for k,q in x.items()}
            record("other_layers",result)
    summaries = {k:summary([r["values"] for r in cases]) for k,cases in conditions.items()}
    return dict(script=sha256(Path(__file__)),reference=sha256(a.reference),helper=sha256(Path(ic.__file__)),
                summary=summaries,cases=conditions,seconds=time.perf_counter()-started)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("tyc","cv","reference","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a = p.parse_args()
    if (a.out.exists() or a.out.suffix.lower()!=".json"
            or any(a.out.resolve().is_relative_to(b.resolve()) for b in (a.tyc,a.cv))):
        p.error("Use a fresh report outside the sources")
    torch.set_num_threads(1)
    doc = run(a)
    a.out.parent.mkdir(exist_ok=True,parents=True)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(doc,f,allow_nan=False,ensure_ascii=False)
