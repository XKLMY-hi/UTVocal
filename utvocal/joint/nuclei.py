"""Optional stable vowel evidence from isolated Japanese CV units.

Keep only the usual 5 x 32 private profile. During import each independent
recording contributes at most one stable vowel, never an onset or a pitch curve.
"""
from collections import Counter

import numpy as np

from .. import bank_timbre as bt, japanese, voicebank
from ..provenance import sha256
from . import cv_source, profile, scaling, tract as tr


MODES = ("syllables","both","balanced")


def candidates(bank,report,layers,*,vowels="aiueo",note=None):
    """Only use standalone CV aliases, never the middle of connected VCVs."""
    if (report.get("material") or not layers or len(set(layers))!=len(layers)
            or any(not isinstance(k,str) for k in layers)
            or (note and tuple(layers)!=("",)) or not vowels
            or len(set(vowels))!=len(vowels) or not set(vowels)<=set(tr.VOWELS)):
        raise ValueError("Choose distinct pitched layers and a nonempty subset of aiueo")
    root = bank.resolve()
    for suffix in layers:
        for kana in japanese.KANA.values():
            initial,v = japanese.phones(kana)
            if not initial or v not in vowels:
                continue
            for head in ("- ",""):
                try:
                    unit = voicebank.resolve_entry(report,head+kana+suffix,note)
                except voicebank.MissingAlias:
                    continue
                path = (bank/unit["wav"]).resolve()
                if not path.is_relative_to(root):
                    raise ValueError("Vowel source must be inside the voicebank")
                yield suffix,v,sha256(path),unit
                break


def collect(bank,report,layers,*,vowels="aiueo",note=None,isolated=True):
    planned = list(candidates(bank,report,layers,vowels=vowels,note=note))
    singles = []
    skipped = {layer:Counter() for layer in layers}
    if isolated:
        for layer in layers:
            refs,missing = bt.collect(bank,report,note=note,suffix=layer,vowels=vowels)
            singles.extend(refs)
            for reason in missing.values():
                skipped[layer]["isolated_"+reason]+=1
    seen = {r.source for r in singles}
    if len(seen)!=len(singles):
        raise ValueError("Shared standalone recording across layers")
    seen.update(cv_source.isolated_sources(bank,report,layers,vowels=vowels,note=note))
    reuse = Counter(k for _,_,k,_ in planned)
    cv = []
    count = {layer:Counter() for layer in layers}
    for layer,v,digest,unit in planned:
        if digest in seen or reuse[digest]>1:
            skipped[layer]["shared_source"]+=1
            continue
        ref = bt.read_entry(bank,unit,v)
        if ref is None:
            skipped[layer]["unstable"]+=1
            continue
        if ref.source!=digest or ref.vowel!=v:
            raise ValueError("Unexpected change to a vowel source")
        seen.add(digest)
        cv.append(ref)
        count[layer][v]+=1
    info = [dict(layer=note or k,used=dict(count[k]),skipped=dict(skipped[k])) for k in layers]
    if not cv:
        raise ValueError(f"No stable independent pitched CV nuclei: {info}")
    return tuple(singles),tuple(cv),info


def calibrate(estimator,fingerprint,singles,cv,mode):
    """Use equal cell weights for the pooled fit, or equal branch weights for the blend."""
    if mode not in MODES or not cv:
        raise ValueError("Choose a CV calibration with at least one stable CV")
    if mode=="syllables":
        return estimator.choose(cv,fingerprint)[0]
    combined = tuple(singles)+tuple(cv)
    if mode=="both":
        return estimator.choose(combined,fingerprint)[0]
    if {r.vowel for r in singles}!={r.vowel for r in cv}:
        raise ValueError("Balanced mode requires the same vowel inventory in both groups. Try --cv-pool both")
    _,index,_ = scaling.observations(combined)
    coverage = tuple(map(int,np.bincount(index,minlength=tr.K)))
    a,_ = estimator.choose(singles,fingerprint)
    b,_ = estimator.choose(cv,fingerprint)
    return profile.Profile(fingerprint,coverage,(a.code+b.code)*.5)


def run(a):
    from .. import loose
    if not a.atlas:
        raise ValueError("Use --cv-pool with the calibration --atlas")
    if a.destination.suffix.lower()!=".json" or a.destination.resolve().is_relative_to(a.bank.resolve()):
        raise ValueError("Save a private JSON profile outside the voicebank")
    if a.destination.exists():
        raise FileExistsError(a.destination)
    layers = a.register_suffix if a.register_suffix is not None else [a.suffix]
    report = loose.read(a.bank,a.sample_index) if a.sample_index else voicebank.scan(a.bank,a.encoding)
    estimator = scaling.Estimator(tr.Field.load(a.field)[0],scaling.Atlas.load(a.atlas))
    a0,b,details = collect(a.bank,report,layers,vowels=a.vowels,note=a.note,isolated=a.cv_pool!="syllables")
    result = calibrate(estimator,sha256(a.field),a0,b,a.cv_pool)
    result.save(a.destination)
    print("Private vowel profile",a.cv_pool,result.coverage,"isolated",len(a0),"CV",len(b),details)
