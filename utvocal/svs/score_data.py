"""Build independent score clocks and support sets without conditioning on query audio.

There are only two scored Japanese performers. A reclist supplies aligned phones,
and selected VocalSet exercises supply vowel-shape tasks. Neither supplies labels
for performed transitions between score notes.
"""
from collections import defaultdict
from dataclasses import dataclass
import hashlib

import numpy as np

from .. import acoustic as am, analysis_v2 as ac, articulation as art, tuning
from ..dsp import HOP,SR
from ..joint import acoustics as ja, sequence as seq, tract as tr
from ..joint.recordings import Phone
from ..score import pitch_plan


SCORED = ("nit","pjs","fixture")
NORMAL = ("slow_piano","fast_piano","slow_forte","fast_forte","straight","forte","pp")
FOLDS = 4


def notes(row):
    return tuple(art.Mora(*r) for r in row["notes"])


def labeled(row):
    phones = []
    start = 0
    for name,stop,midi in row["phones"]:
        phones.append(Phone(name,start,stop))
        start = stop
    return seq.encode(phones,np.array([p[2] for p in row["phones"]],int),row["frames"])


def align(row):
    """Match measured nuclei to one occurrence of the same written CV near a beat."""
    items = notes(row)
    x = art.design(items)
    x -= x.mean(0)
    labels = row["phones"]
    candidates = defaultdict(list)
    for j,(label,stop,_) in enumerate(labels):
        if label in art.NUCLEI:
            start = labels[j-1][1] if j else 0
            candidates[label].append((start,j))
    offers = []
    for i,m in enumerate(items):
        for start,j in candidates[m.nucleus]:
            if abs(start-m.start)>.22*SR:
                continue
            if m.initial and (not j or labels[j-1][0]!=m.initial):
                continue
            begin = (labels[j-2][1] if j>1 else 0) if m.initial else start
            if start-begin<=.24*SR:
                offers.append((abs(start-m.start),i,j,begin,start))
    taken,used = set(),set()
    for _,i,j,a,b in sorted(offers):
        if i in taken or j in used:
            continue
        taken.add(i)
        used.add(j)
        m = items[i]
        yield x[i],art.INITIALS.index(m.initial),(np.array([a,b])-m.start)/(SR/1000.)


def timing(rows):
    if not rows or any(r["split"]!="train" or r["domain"] not in SCORED or not r["notes"] for r in rows):
        raise ValueError("Use training performances with independent score information")
    records = [r for row in rows for r in align(row)]
    if not records:
        raise ValueError("No aligned score onsets")
    x,onset,y = map(np.asarray,zip(*records))
    defaults = []
    for i in range(len(art.INITIALS)):
        mask = onset==i
        fallback = onset>0 if i else onset==0
        fallback = np.median(y[fallback],0) if fallback.any() else np.array([-60. if i else 0.,0.])
        if mask.any():
            n = mask.sum()
            fallback = (n*np.median(y[mask],0)+4*fallback)/(n+4)
        defaults.append(fallback)
    table = np.stack(defaults)
    # Learn nucleus position and consonant width, then convert to the public clock.
    target = y-table[onset]
    weights = []
    for b in (target[:,1],target[:,1]-target[:,0]):
        beta = np.zeros(x.shape[1])
        for _ in range(6):
            w = np.minimum(1.,24./np.maximum(1.e-6,abs(b-x@beta)))
            beta = np.linalg.solve((x.T*w)@x+18.*np.eye(len(beta)),(x.T*w)@b)
        weights.append(beta)
    center,width = weights
    return art.Timing(np.column_stack((center-width,center)),table),len(records)


@dataclass(frozen=True)
class Pitch:
    features: np.ndarray
    base: np.ndarray
    active: np.ndarray


def pitch_features(items,samples,lead):
    units = am.units(items)
    features,on = tuning.design(units,samples,lead)
    base = pitch_plan(units,samples,lead,vibrato=False)
    return Pitch(features,base,on)


def from_score(row,clock):
    """Only align a query's end after constructing the complete written trajectory."""
    items = notes(row)
    marks = clock.predict(items)
    n = row["frames"]
    lead = ((max(0,-int(marks[0,0]))+HOP-1)//HOP)*HOP
    length = max(n*HOP,items[-1].end+SR//5)
    proposed = seq.proposed(items,marks,length,lead=lead)
    plan = pitch_features(items,length,lead)
    sl = slice(lead//HOP,lead//HOP+n)
    return (seq.Sequence(proposed.tokens[sl],proposed.features[sl],proposed.midi[sl]),
            Pitch(plan.features[sl],plan.base[sl],plan.active[sl]))


def group_of(row):
    # A and B performance exercises for each validation singer are disjoint.
    if row["domain"]=="vocalset":
        return row["style"].split("/")[0]
    return row["group"]


def identity(row):
    # Treat the three labelled voice colors as variants of one source, not as
    # three independent singers in the corpus counts or split.
    return row["voice"]+("/"+row["style"] if row["domain"]=="reclist" else "")


@dataclass(frozen=True)
class Sample:
    i: int
    start: int
    vowel: int
    note: float
    envelope: np.ndarray


def stable(i,p,a,b,v):
    if not 0<=a<b<=len(p) or b-a<8:
        return None
    w = p[a:b]
    voiced = (w[:,ac.STRENGTH]>=.8)&(w[:,ac.LEVEL]>-1.)&(w[:,ac.ACTIVE]>.5)
    if voiced.mean()<.75:
        return None
    q = w[voiced]
    note = 69.+q[:,ac.PITCH]/100.
    if np.ptp(note)>1.5 or not 36.<=note.mean()<=85.:
        return None
    return Sample(i,a,v,float(np.mean(note)),tr.zero_gain(q[:,ac.ENV].mean(0)))


def vowels(i,row,p):
    if row["phones"]:
        first = 0
        for name,stop,_ in row["phones"]:
            last = min(len(p),round(stop/HOP))
            if name in tuple(tr.VOWELS):
                middle = (first+last)//2
                half = min(8,(last-first)//3)
                sample = stable(i,p,middle-half,middle+half,tr.VOWELS.index(name))
                if sample:
                    yield sample
            first = last
    elif (row["domain"]=="vocalset" and row["vowel"] is not None
          and row["style"].split("/")[-1] in NORMAL):
        # One window per nominal register and recording. Do not assign a
        # speech phone clock to a scale or use a measured melody as a score.
        seen = set()
        for a in range(8,len(p)-24,16):
            sample = stable(i,p,a,a+16,tr.VOWELS.index(row["vowel"]))
            if sample and round(sample.note) not in seen:
                seen.add(round(sample.note))
                yield sample


def gather(store):
    groups = defaultdict(list)
    for i,row in enumerate(store.rows):
        if not row["phones"] and row["domain"]!="vocalset":
            continue
        p = store.recording(i)[1]
        groups[row["split"],identity(row)].extend(vowels(i,row,p))
    return {k:v for k,v in groups.items() if v}


def pooled(observations):
    bins = defaultdict(list)
    for o in observations:
        bins[o.vowel,int(np.floor(o.note/3.+.5))].append(o)
    result = []
    for (v,_),samples in sorted(bins.items()):
        result.append((v,float(np.mean([s.note for s in samples])),np.mean([s.envelope for s in samples],0)))
    return result


def fit_field(store,groups):
    """Fit one smooth harmonic observation field, voted by training voice and register."""
    rows = []
    for (role,voice),support in groups.items():
        if role!="train":
            continue
        if any(store.rows[s.i]["split"]!="train" or identity(store.rows[s.i])!=voice for s in support):
            raise ValueError("Held-out singer entered the population field")
        rows.extend(pooled(support))
    coefficients = []
    for query in range(tr.K):
        points = [(n,x) for v,n,x in rows if v==query]
        if not points:
            raise ValueError("Empty vowel in training vocabulary")
        note,y = map(np.stack,zip(*points))
        op = tr.operator(note)
        design = tr.design(note)
        matrix = np.einsum("rij,rb->ribj",op,design).reshape(-1,tr.B*tr.N)
        prior = tr.zero_gain(y.mean(0))
        # Smooth across registers and lightly penalize noisy narrow resonances.
        reg = np.kron(np.diff(np.eye(tr.B),axis=0),np.eye(tr.N))
        freq = np.kron(np.eye(tr.B),np.diff(np.eye(tr.N),n=2,axis=0))
        gram = matrix.T@matrix+2.*reg.T@reg+.08*freq.T@freq+.25*np.eye(matrix.shape[1])
        rhs = matrix.T@y.ravel()+.25*np.tile(prior,tr.B)
        coefficients.append(tr.zero_gain(np.linalg.solve(gram,rhs).reshape(tr.B,tr.N)))
    return tr.Field(np.stack(coefficients))


def codebook(field,observations):
    arr = pooled(observations)
    if not arr:
        raise ValueError("No independent source recording")
    def encode(items):
        v,n,y = map(np.stack,zip(*items))
        return field.collect(n,v,y)
    evidence = encode(arr)
    result = [field.solve(evidence)]
    for note in (51.,60.,69.):
        bank = []
        for v in range(tr.K):
            allowed = [s for s in observations if s.vowel==v]
            if allowed:
                best = min(allowed,key=lambda s:abs(s.note-note))
                bank.append((v,best.note,best.envelope))
        result.append(field.solve(encode(bank)))
    for vowel in tr.VOWELS:
        result.append(field.solve(evidence.hide(vowel)))
    result.append(np.zeros((tr.K,tr.N)))
    return np.asarray(result,np.float32)


def partitions(store,field,groups):
    """Each query sees other training groups only, including all variants of a reclist key."""
    assignments = {}
    speakers = {}
    eligible = [i for i,r in enumerate(store.rows) if r["phones"]]
    for voice in sorted({identity(store.rows[i]) for i in eligible}):
        choices = [i for i in eligible if identity(store.rows[i])==voice]
        train = [i for i in choices if store.rows[i]["split"]=="train"]
        keys = sorted({group_of(store.rows[i]) for i in train},
                      key=lambda k:hashlib.sha256(k.encode()).digest())
        if len(keys)<FOLDS:
            raise ValueError("Insufficient independent reference songs")
        folds = {key:j%FOLDS for j,key in enumerate(keys)}
        for i in choices:
            row = store.rows[i]
            fold = folds[group_of(row)] if row["split"]=="train" else FOLDS
            k = voice,fold
            if k not in speakers:
                obs = [o for o in groups["train",voice] if folds[group_of(store.rows[o.i])]!=fold]
                evidence = {group_of(store.rows[o.i]) for o in obs}
                speakers[k] = codebook(field,obs),evidence
            book,evidence = speakers[k]
            if group_of(row) in evidence:
                raise ValueError("The same recording group supplied reference and training target")
            assignments[i] = book
    return assignments

@dataclass(frozen=True)
class Example:
    index: int
    timeline: seq.Sequence
    pitch: Pitch | None


def templates(store,examples):
    # Use only the two actual song domains for generic consonant statistics.
    groups = sorted({store.rows[i]["voice"] for i in examples if store.rows[i]["domain"] in SCORED})
    counts = np.zeros((len(groups),seq.COUNT))
    sums = np.zeros((len(groups),seq.COUNT,am.OUT))
    for i,example in examples.items():
        r = store.rows[i]
        if r["split"]!="train" or r["domain"] not in SCORED:
            continue
        k = groups.index(r["voice"])
        state = example.timeline.state
        y = ja.target(store.recording(i)[1])
        for token in np.unique(state):
            matched = state==token
            counts[k,token] += matched.sum()
            sums[k,token] += y[matched].sum(0,dtype=np.float64)
    votes = (counts>0).sum(0)
    if not (votes[seq.FIRST:seq.STOP]>0).all():
        raise ValueError("Missing training vowels")
    means = sums/np.maximum(counts[...,None],1.)
    table = means.sum(0)/np.maximum(votes[:,None],1.)
    consonants = (np.arange(seq.COUNT)>=seq.STOP)&(votes>0)
    table[votes==0] = table[consonants].mean(0)
    return ja.table_check(table)


@dataclass(frozen=True)
class Choice:
    kind: str
    index: int
    start: int
    book: int
    sample: Sample | None = None


@dataclass(frozen=True)
class Window:
    tokens: np.ndarray
    features: np.ndarray
    midi: np.ndarray
    code: np.ndarray
    color: np.ndarray
    base: np.ndarray
    pitch_features: np.ndarray
    target: np.ndarray
    weights: np.ndarray
    pitch_target: np.ndarray
    pitch_valid: np.ndarray


def supervision(p):
    """Loss weights only. Never feed voicing observations to the predictor."""
    loud = p[:,ac.LEVEL]
    voiced = (loud>-1.) & (p[:,ac.STRENGTH]>.72)
    y = ja.target(p)
    weights = np.ones_like(y)
    weights[:,ja.SHAPE] = voiced[:,None]
    weights[:,ja.SHAPE.stop:] = (loud> -1.15)[:,None]
    return y,weights


def auxiliary(groups,store,field):
    # Within validation, only isolated arpeggios can form a profile for
    # scales by that singer. These profiles never affect fitting.
    books,query = {},{}
    for (role,voice),observations in groups.items():
        if not voice.startswith("vocalset/"):
            continue
        sources = [o for o in observations if group_of(store.rows[o.i])=="arpeggios"]
        target = [o for o in observations if group_of(store.rows[o.i])=="scales"]
        if (not sources or not target or {o.i for o in sources}&{o.i for o in target}
                or any(store.rows[o.i]["split"]!=role for o in sources+target)):
            raise ValueError("Need disjoint vowel exercises for every auxiliary singer")
        books[voice] = codebook(field,sources)
        query[role,voice] = target
    return books,query


class Study:
    def __init__(self,store):
        self.store = store
        self.clock,self.matched = timing([r for r in store.rows if r["split"]=="train" and r["notes"]])
        self.aligned,self.scored = {},{}
        for i,row in enumerate(store.rows):
            if row["phones"]:
                self.aligned[i] = Example(i,labeled(row),None)
            if row["notes"]:
                self.scored[i] = Example(i,*from_score(row,self.clock))
        groups = gather(store)
        self.field = fit_field(store,groups)
        self.table = templates(store,self.aligned)
        self.projection = ja.Projection(self.field)
        self.books = partitions(store,self.field,groups)
        self.aux,self.query = auxiliary(groups,store,self.field)
        self.banks = {}

    def prior(self,book,which,timeline):
        code = book[which]
        k = id(book),which
        if k not in self.banks:
            self.banks[k] = self.projection.bank(code)
        y,color = ja.base(self.table,"guided",self.banks[k],timeline.state,timeline.midi)
        return code,color,y

    def window(self,choice,length,role):
        i,start = choice.index,choice.start
        row = self.store.rows[i]
        if row["split"]!=role:
            raise ValueError("Cross-split acoustic target")
        zero = np.zeros(length,np.float32)
        pitch_x = np.zeros((length,tuning.CHANNELS),np.float32)
        if choice.kind=="aux":
            s = choice.sample
            if (s is None or s.i!=i or group_of(row)!="scales" or s.start+16>row["frames"]):
                raise ValueError("Invalid stationary vowel target")
            # Isolated vowel label and a single quantized register. No target
            # trajectory, level or performance timing is used as supervision.
            label = tr.VOWELS[s.vowel]
            seqs = seq.encode([Phone(label,0,length*HOP)],np.array([round(s.note)]),length)
            code,color,base = self.prior(self.aux[row["voice"]],choice.book,seqs)
            y,weights = np.zeros_like(base),np.zeros_like(base)
            middle = slice(length//2-8,length//2+8)
            y[middle,ja.SHAPE] = s.envelope
            weights[middle,ja.SHAPE] = 1.
            target,mask = zero,zero
        else:
            if (start<0 or start+length>row["frames"] or choice.kind not in ("score","aligned")):
                raise ValueError("Crop outside recording")
            data = (self.scored if choice.kind=="score" else self.aligned)[i]
            sl = slice(start,start+length)
            raw = data.timeline
            seqs = seq.Sequence(raw.tokens[sl],raw.features[sl],raw.midi[sl])
            code,color,base = self.prior(self.books[i],choice.book,seqs)
            p = self.store.recording(i)[1][sl]
            y,weights = supervision(p)
            if data.pitch is None:
                target,mask = zero,zero
            else:
                pitch_x = data.pitch.features[sl]
                difference = p[:,ac.PITCH]-data.pitch.base[sl]
                mask = (data.pitch.active[sl] & (p[:,ac.STRENGTH]>.8) & (p[:,ac.LEVEL]>-1.)
                        & (abs(difference)<350.)).astype(np.float32)
                target = difference*mask/100.
        return Window(seqs.tokens,seqs.features,seqs.midi,code,color,base,pitch_x,y,weights,target,mask)


class Windows:
    def __init__(self,study,length,seed,role):
        self.study,self.length,self.seed,self.role = study,length,seed,role
        self.cases = defaultdict(list)
        for i,ex in study.aligned.items():
            r = study.store.rows[i]
            if r["split"]!=role or r["frames"]<length:
                continue
            if i in study.scored:
                self.cases["score",r["voice"]].append(i)
            if role=="train" or r["domain"]=="reclist":
                self.cases["aligned",identity(r)].append(i)
        for (split,voice),samples in study.query.items():
            if split==role:
                self.cases["aux",voice] = samples
        if not any(k=="score" for k,v in self.cases):
            raise ValueError("No eligible independent score")
        self.keys = sorted(self.cases)
        def group(k,v):
            if k=="aligned" and "/" in v:
                return "reclist"
            return k
        weights = {"score":.58,"aligned":.16,"aux":.12,"reclist":.14}
        domains = [group(k,v) for k,v in self.keys]
        mass = np.array([weights[k]/domains.count(k) for k in domains])
        self.prob = mass/mass.sum()

    def choose(self,step,n):
        train = self.role=="train"
        if train!=(step>0) or n<1:
            raise ValueError("Independent training and validation windows required")
        rng = np.random.default_rng([self.seed,step,9301])
        if train:
            picks = rng.choice(len(self.keys),size=n,p=self.prob)
        else:
            picks = np.repeat(np.arange(len(self.keys)),n)
        for j,idx in enumerate(picks):
            kind,voice = self.keys[idx]
            cases = self.cases[kind,voice]
            selected = cases[int(rng.integers(len(cases)))]
            if train:
                book = int(rng.choice(10,p=[.34,.12,.13,.12,.05,.05,.05,.05,.05,.04]))
            else:
                book = (0,2)[j%2]
            if kind=="aux":
                yield Choice(kind,selected.i,selected.start,book,selected)
                continue
            ex = (self.study.scored if kind=="score" else self.study.aligned)[selected]
            for _ in range(8):
                t = int(rng.integers(len(ex.timeline.state)-self.length+1))
                if ex.timeline.on[t:t+self.length].mean()>.45:
                    break
            yield Choice(kind,selected,t,book)

    def batch(self,items,device):
        import torch
        windows = [self.study.window(c,self.length,self.role) for c in items]
        def stack(attr):
            return torch.as_tensor(np.stack([getattr(s,attr) for s in windows]),device=device)
        return Window(*(stack(k) for k in Window.__dataclass_fields__))
