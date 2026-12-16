"""Portable frame store for the first integrated singing experiment.

One row is one complete recording. Audio and labels have different storage
so score batches never have to map PCM. Raw path strings never reach a loader.
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from .. import analysis_v2 as ac
from ..dsp import SR,HOP
from ..provenance import sha256


FORMAT = "utvocal.svs.corpus.v1"
AUDIO = "audio.f32"
CONTROLS = "controls.f32"
INDEX = "manifest.json"
FILES = (AUDIO, CONTROLS, INDEX)
DOMAINS = ("nit", "pjs", "vocalset", "lux", "reclist", "texture")
ATTRS = ("domain","voice","group","key","split","source","style","vowel","phones","notes")
ROLES = ("train","valid")
MAX_FRAMES = 300*SR//HOP
SHA = re.compile("[a-f0-9]{64}")


def canonical(obj):
    return json.dumps(obj,allow_nan=False,sort_keys=True,ensure_ascii=True,separators=(",",":")).encode("ascii")


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def describe(rows):
    counts = defaultdict(Counter)
    for r in rows:
        k = r["split"]+"/"+r["domain"]
        counts[k].update(clips=1,frames=r["frames"],phones=len(r["phones"]),notes=len(r["notes"]),
                         scored=int(bool(r["notes"])))
    return {k:dict(c) for k,c in sorted(counts.items())}


def identities(rows):
    return digest([[row[k] for k in ATTRS+("frames",)] for row in rows])


def check_row(r, offset, fixture):
    if set(r)!=set(ATTRS+("start","frames","pcm")):
        raise ValueError("Unknown recording attributes")
    if (any(not isinstance(r[k],str) or not 1 <= len(r[k]) <= 256
            for k in ("domain","voice","group","key","split","style","source","pcm"))
            or any(not SHA.fullmatch(r[k]) for k in ("source","pcm"))
            or type(r["frames"])!=int or not 96<=r["frames"]<=MAX_FRAMES or r["frames"]%4
            or type(r["start"])!=int or offset!=r["start"]
            or r["domain"] not in (("fixture",) if fixture else DOMAINS) or r["split"] not in ROLES
            or r["vowel"] not in (None,*"aiueo")):
        raise ValueError("Unexpected recording identity, role, or interval")
    if (r["domain"] in ("nit","pjs","reclist","fixture")) != bool(r["phones"]):
        raise ValueError("Missing or unsupported phonetic supervision")
    if r["notes"] and r["domain"] not in ("nit","pjs","fixture"):
        raise ValueError("Only independently notated performances may train score timing")
    end = 0
    for label,stop,note in r["phones"]:
        if (not isinstance(label,str) or not 1<=len(label)<=24 or type(stop)!=int
                or stop<=end or type(note)!=int or not 0<=note<=127):
            raise ValueError("Bad phone interval")
        end = stop
    if end and abs(end-r["frames"]*HOP)>6*HOP:
        raise ValueError("Phone timings do not match the waveform")
    end = 0
    for a,b,p,onset,body in r["notes"]:
        if (type(a)!=int or type(b)!=int or type(p)!=int or not 0<=p<=127
                or not end<=a<b<=MAX_FRAMES*HOP or not isinstance(onset,str)
                or not isinstance(body,str) or not 1<=len(body)<=12 or len(onset)>12):
            raise ValueError("Bad independent score")
        end = b


def validate(meta,*,lock=None):
    if (meta.get("format")!=FORMAT or (meta.get("sr"),meta.get("hop"))!=(SR,HOP)
            or meta.get("analysis")!=ac.REFINED or type(meta.get("fixture"))!=bool
            or not isinstance(meta.get("rows"),list) or not meta["rows"]
            or set(meta.get("sha256",{}))!={AUDIO,CONTROLS}):
        raise ValueError("Unsupported or incomplete singing corpus")
    rows = meta["rows"]
    seen = {k:set() for k in ("key","source","pcm")}
    roles = {}
    offset = 0
    for r in rows:
        check_row(r,offset,meta["fixture"])
        for key,values in seen.items():
            if r[key] in values:
                raise ValueError("Repeated recording "+key)
            values.add(r[key])
        group = r["domain"],r["group"]
        if roles.setdefault(group,r["split"])!=r["split"]:
            raise ValueError("The same group cannot cross the training boundary")
        offset += r["frames"]
    if ({r["split"] for r in rows}!=set(ROLES) or meta.get("frames")!=offset
            or not all(SHA.fullmatch(v) for v in meta["sha256"].values())
            or meta.get("stats")!=describe(rows) or meta.get("identities")!=identities(rows)):
        raise ValueError("Recording count, identity or content changed")
    if lock is not None and (meta["fixture"] or lineage(meta)!=lock):
        raise ValueError("This corpus does not match the frozen source partition")


def lineage(meta):
    return {k:meta[k] for k in ("format","sr","hop","analysis","identities","stats","sources")}


def write(folder,items,sources,*,fixture=False,progress=None):
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    rows = []
    start = 0
    writers = {name:hashlib.sha256() for name in (AUDIO,CONTROLS)}
    with (folder/AUDIO).open("xb") as f,(folder/CONTROLS).open("xb") as c:
        for data,x,p in items:
            if (x.shape!=(len(p)*HOP,) or p.shape!=(len(p),ac.CHANNELS)
                    or not np.isfinite(x).all() or not np.isfinite(p).all() or abs(x).max()>1.):
                raise ValueError("Bad audio or acoustic features")
            pcm = np.ascontiguousarray(x,dtype="<f4").tobytes()
            feat = np.ascontiguousarray(p,dtype="<f4").tobytes()
            row = dict(data,start=start,frames=len(p),pcm=hashlib.sha256(pcm).hexdigest())
            check_row(row,start,fixture)
            writers[AUDIO].update(pcm)
            writers[CONTROLS].update(feat)
            f.write(pcm)
            c.write(feat)
            rows.append(row)
            start += len(p)
            if progress and (len(rows)==1 or len(rows)%250==0):
                progress(len(rows),row["domain"],start)
    meta = dict(format=FORMAT,fixture=fixture,sr=SR,hop=HOP,analysis=ac.REFINED,
                rows=rows,identities=identities(rows),stats=describe(rows),frames=start,
                sources=sources,sha256={k:v.hexdigest() for k,v in writers.items()})
    validate(meta)
    with (folder/INDEX).open("xb") as target:
        target.write(canonical(meta)+b"\n")
    return meta


class Store:
    def __init__(self,folder,*,lock=None,verify=True,controls_only=False):
        self.path = Path(folder).resolve(strict=True)
        for name in ((CONTROLS,INDEX) if controls_only else FILES):
            path = self.path/name
            if path.resolve(strict=True)!=path or not path.is_file():
                raise ValueError("Use ordinary corpus files")
        raw = (self.path/INDEX).read_bytes()
        self.sha = hashlib.sha256(raw).hexdigest()
        self.meta = json.loads(raw)
        validate(self.meta,lock=lock)
        self.rows = self.meta["rows"]
        n = self.meta["frames"]
        for name,width in ((AUDIO,HOP),(CONTROLS,ac.CHANNELS)):
            if controls_only and name==AUDIO:
                continue
            f = self.path/name
            if f.stat().st_size!=n*width*4 or (verify and sha256(f)!=self.meta["sha256"][name]):
                raise ValueError("Stale or damaged "+name)
        self.features = np.memmap(self.path/CONTROLS,mode="r",dtype="<f4",shape=(n,ac.CHANNELS))
        self.wave = None if controls_only else np.memmap(self.path/AUDIO,mode="r",dtype="<f4",shape=(n,HOP))

    def recording(self,i):
        r = self.rows[i]
        sl = slice(r["start"],r["start"]+r["frames"])
        return (None if self.wave is None else self.wave[sl].reshape(-1)),self.features[sl]
