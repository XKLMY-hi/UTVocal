"""Pair Japanese written moras and recorded phones without comparing their times.

Use authoritative NIT event labels where available. For PJS, pair only CVs
that every longest ordered match of the two symbolic lists agrees on. A
written note may be left without a label and still provide score context.
"""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from experiments import aligned_cache as cache, fit_attacks as single, joint_scores as source
from utvocal import articulation as art


def prefix(x,y):
    a = np.zeros((len(x)+1,len(y)+1),dtype=np.int32)
    for i,left in enumerate(x):
        for j,right in enumerate(y):
            if left == right:
                a[i+1,j+1] = a[i,j]+1
            else:
                a[i+1,j+1] = max(a[i,j+1],a[i+1,j])
    return a


def forced(x,y):
    """A feasible matched pair has a uniquely determined position in an LCS."""
    a = prefix(x,y)
    b = prefix(x[::-1],y[::-1])[::-1,::-1]
    maximum = int(a[-1,-1])
    slots = [[] for _ in range(maximum)]
    for i,left in enumerate(x):
        for j,right in enumerate(y):
            if left == right and a[i,j]+1+b[i+1,j+1] == maximum:
                slots[a[i,j]].append((i,j))
    if not all(slots):
        raise ValueError("Incomplete alignment")
    return tuple(keys[0] for keys in slots if len(keys)==1),maximum


@dataclass(frozen=True)
class Matched:
    singer: str
    song: str
    split: str
    items: tuple
    select: np.ndarray
    observed: np.ndarray
    closure: np.ndarray
    source: str

    def __post_init__(self):
        k = len(self.select)
        if (not len(self.items) or k < 1 or self.select.shape != (k,)
                or self.select.dtype.kind not in "iu" or self.observed.dtype.kind not in "iu"
                or self.select.min()<0 or self.select.max()>=len(self.items)
                or (np.diff(self.select)<=0).any() or self.observed.shape != (k,2)
                or (self.observed[:,1]<self.observed[:,0]).any()
                or (np.diff(self.observed[:,0])<0).any() or self.closure.shape != (k,)
                or self.closure.dtype != np.bool_):
            raise ValueError("Expected strictly ordered note indices and linked attack landmarks")

    @property
    def labels(self):
        return np.array([self.items[i].initial for i in self.select])

    @property
    def milliseconds(self):
        start = np.asarray([self.items[i].start for i in self.select])
        return (self.observed-start[:,None])/art.SAMPLES_PER_MS


def recorded(phones):
    for j,p in enumerate(phones):
        if p.symbol not in art.NUCLEI:
            continue
        prior = phones[j-1].symbol if j else None
        i = j-1 if prior in art.INITIALS and prior else j
        key = (prior if i<j else "",p.symbol)
        yield key,(phones[i].start,p.start),bool(i>0 and phones[i-1].symbol=="cl")


def link(target,items):
    if [(x.start,x.end,x.midi) for x in items] != [(n.start,n.stop,n.midi) for n in target.notes if n.midi is not None]:
        raise ValueError("Notes are not on the independent written timeline")
    x = [(m.initial,m.nucleus) for m in items]
    labels = tuple(recorded(target.phones))
    pairs,n = forced(x,[row[0] for row in labels])
    ii = np.array([i for i,j in pairs],int)
    actual = np.array([labels[j][1] for i,j in pairs],int)
    preceded = np.array([labels[j][2] for i,j in pairs],bool)
    doc = dict(written=len(items),observed=len(labels),maximum=n,forced=len(pairs))
    return Matched(target.singer,target.key,target.split,items,ii,actual,preceded,target.source),doc


def read(args,split):
    if split not in ("train","valid","test"):
        raise ValueError("Unknown split")
    known = {s.key:single.attacks(s) for s in single.corpus.read(args.nit,split)}
    full,pjs_diagnostics = source.pjs_inputs(args.pjs,split)
    records,stats = [],{}
    for singer,lookup in (("nit",known),("pjs",full)):
        counts = defaultdict(int)
        for r in cache.read(args.data/singer,singer,split):
            if r.clock!="written":
                raise ValueError("Expected independent sheet music")
            if r.key not in lookup:
                if singer!="pjs" or pjs_diagnostics[r.key].get("excluded")!="pitch_mismatch":
                    raise ValueError("Missing written score")
                counts["excluded"]+=1
                continue
            raw = lookup[r.key]
            items = raw.items if singer=="nit" else raw
            sample,stat = link(r,items)
            for k,v in stat.items():
                counts[k]+=v
            counts["songs"]+=1
            if singer=="nit":
                diff = np.abs(sample.observed-raw.truth[sample.select])
                counts["full_context_matches"]+=int((diff.max(-1)==0).sum())
                closure = {time for _,(time,_),prior in recorded(r.phones) if prior}
                marks = np.array([t in closure for t in raw.truth[:,0]],bool)
                sample = Matched(singer,r.key,split,items,np.arange(len(items)),raw.truth,marks,r.source)
            counts["used"]+=len(sample.select)
            records.append(sample)
        stats[singer] = dict(counts)
    if len(set(r.source for r in records)) != len(records):
        raise ValueError("Overlapping source recordings")
    return records,stats


def held(path):
    from experiments import kodoku_generalization as kb
    from experiments import kodoku_data as kd
    data = []
    for row in kd.read(path):
        pairs = [(m,e) for e in row.events if (m:=kb.item(e)) is not None]
        items = tuple(m for m,e in pairs)
        observation = np.array([(e.onset,e.nucleus[1]) for m,e in pairs])
        data.append(Matched(row.singer,row.key,"external",items,np.arange(len(items)),
                            observation,np.zeros(len(items),bool),row.source))
    return data
