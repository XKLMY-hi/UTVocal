"""Prepare a single named Japanese CV layer, never loading source audio at render time."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ..provenance import sha256


def collect(bank,report,*,note=None,suffix="",vowels="aiueo"):
    from .. import japanese, resampling, voicebank
    from ..dsp import SR
    from ..inference import load_audio
    from . import cv_source, onsets
    if (report.get("material") or (note and suffix) or not vowels or not set(vowels)<=set("aiueo")
            or len(set(vowels))!=len(vowels)):
        raise ValueError("Use one pitched CV layer with unique supported vowels")
    skipped = Counter()
    planned = []
    for kana in japanese.KANA.values():
        initial,v = japanese.phones(kana)
        if not initial or v not in vowels:
            continue
        for head in ("- ",""):
            try:
                entry = voicebank.resolve_entry(report,head+kana+suffix,note)
            except voicebank.MissingAlias:
                continue
            path = (bank/entry["wav"]).resolve()
            if not path.is_relative_to(bank.resolve()):
                raise ValueError("Reference must be inside the voicebank")
            planned.append((initial,v,sha256(path),path,entry))
            break
        else:
            skipped["absent"]+=1
    sources = Counter(r[2] for r in planned)
    sources.update(cv_source.isolated_sources(bank,report,[suffix],vowels=vowels,note=note))
    result = []
    for initial,v,digest,path,e in planned:
        if sources[digest]>1:
            skipped["shared_source"]+=1
            continue
        samples = load_audio(path,start=e["start_sample"],stop=e["end_sample"],resampler=resampling.VERSION)
        code = onsets.measure(samples,round(e["preutterance_ms"]*SR/1000))
        if code is None:
            skipped["insufficient"]+=1
            continue
        result.append((initial,v,digest,code))
    if not result:
        raise ValueError(f"No usable independent voiced CVs in this layer {dict(skipped)}")
    return onsets.Memory.build(result),dict(skipped)


def run(a):
    from .. import loose, voicebank
    dst = a.destination
    if dst.suffix.lower()!=".json" or dst.resolve().is_relative_to(a.bank.resolve()):
        raise ValueError("Write a private JSON file outside the voicebank")
    if dst.exists():
        raise FileExistsError(dst)
    info = loose.read(a.bank,a.sample_index) if a.sample_index else voicebank.scan(a.bank,a.encoding)
    memory,skipped = collect(a.bank,info,note=a.note,suffix=a.suffix,vowels=a.vowels)
    memory.save(dst)
    print("Consonants",len(memory.rows),"coverage",{r.initial:r.evidence for r in memory.rows},"skipped",skipped)


def register(sub):
    p = sub.add_parser("onset-profile",help="Precompute isolated Japanese consonants from a pitched layer")
    p.add_argument("bank",type=Path)
    p.add_argument("destination",type=Path)
    p.add_argument("--encoding")
    p.add_argument("--sample-index",type=Path,help="Use a labeled loose WAV index")
    p.add_argument("--vowels",default="aiueo",help="Use only CVs ending in one of these vowels")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--note",help="Use prefix.map at the requested note")
    g.add_argument("--suffix",default="",help="Exact layer suffix")


def add_arguments(p,*,multiple=False):
    p.add_argument("--onset-profile",type=Path,action="append" if multiple else "store",
                   help="Private phrase-initial consonant memory, one per voice")
    p.add_argument("--onset-strength",type=float,help="Amount of local consonant evidence from 0 to 1")


@dataclass(frozen=True)
class Local:
    memory: object
    fingerprint: str
    strength: float

    def apply(self,prediction):
        return self.memory.apply(prediction,self.strength)

    @property
    def info(self):
        return dict(profile=self.fingerprint,strength=self.strength)


def load(paths,strength,*,count=1):
    if not paths:
        if strength is not None:
            raise ValueError("Use --onset-strength only with --onset-profile")
        return ()
    if len(paths)!=count:
        raise ValueError("Provide an onset profile per loaded voice, in the same order")
    amount = .8 if strength is None else strength
    if type(amount) not in (float,int) or not 0<=amount<=1:
        raise ValueError("Expected --onset-strength between 0 and 1")
    from . import onsets
    return tuple(Local(onsets.Memory.load(path),sha256(path),amount) for path in paths)
