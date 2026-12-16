"""Piano/forte pairs sharing performer, exercise, key, tempo, vowel and F0.

An item is an 80 ms measurement from the singer study. Pair the exact
exercise filenames after removing only the requested loudness token. Keep
test singers separate even when matching or selecting the estimator.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from experiments import singer_data as sd
from utvocal.joint import effort as ef
from utvocal.provenance import sha256


@dataclass(frozen=True)
class Point:
    source: str
    start: int
    midi: float
    value: np.ndarray


@dataclass(frozen=True)
class Pair:
    singer: str
    vowel: int
    note: int
    task: str
    soft: Point
    loud: Point

    @property
    def contrast(self):
        return self.loud.value[:ef.D]-self.soft.value[:ef.D]


def key(item):
    if (item["style"] not in sd.ORDINARY or not item["family"].startswith("vocalset/")
            or item["task"] not in sd.TASKS or item["vowel"] not in tuple(ef.tr.VOWELS)):
        raise ValueError("Expect VocalSet arpeggios or scales")
    tempo,direction = item["style"].split("_")
    path = item["id"].split("/")
    name = path[-1].removesuffix(".wav").split("_")
    # Preserve every other token in the name. Exclude malformed file names.
    if (len(path)!=6 or path[-2]!=item["style"] or path[-3]!=item["task"]
            or path[2]!=item["family"].split("/")[1] or name.count(direction)!=1
            or tempo not in name or name[-1]!=item["vowel"] or item["task"] not in name
            or not ({"c","f"} & set(name[2:-1]))):
        return None
    name[name.index(direction)] = "dynamic"
    return tuple(name),direction


def read(measurements,data,split):
    doc = json.loads(measurements.read_text(encoding="utf8"))
    sd.verify(doc)
    manifest = data/"corpus.json"
    if (split not in doc["partitions"] or doc["manifest"]!=sha256(manifest)
            or doc["script"]!=sha256(Path(sd.__file__))):
        raise ValueError("Wrong split, analysis script or corpus")
    items = json.loads(manifest.read_text(encoding="utf8"))["items"]
    sources = {r["source_sha256"]:r for r in items if r["family"].startswith("vocalset/")}
    if len(sources)!=sum(r["family"].startswith("vocalset/") for r in items):
        raise ValueError("Duplicate audio source")
    by = defaultdict(dict)
    skipped = 0
    for r in doc["rows"]:
        t = doc["tracks"][r["track"]]
        if t["split"]!=split or t["style"] not in sd.ORDINARY:
            continue
        item = sources[t["source"]]
        if (item["family"]!="vocalset/"+t["singer"] or item["blocks"]*4!=t["frames"]
                or any(item[k]!=t[k] for k in ("split","vowel","style","task"))):
            raise ValueError("Incorrect source metadata")
        p = key(item)
        if p is None:
            skipped+=1
            continue
        name,direction = p
        group = by[t["singer"],ef.tr.VOWELS.index(t["vowel"]),r["anchor"],t["task"],name]
        if direction in group:
            raise ValueError("Multiple files or frames for the same anchor")
        group[direction] = Point(t["source"],r["start"],r["midi"],np.array(r["value"],float))
    pairs = []
    unmatched = far = 0
    for (s,v,m,task,_),group in sorted(by.items()):
        if len(group)!=2:
            unmatched+=1
            continue
        a,b = group["piano"],group["forte"]
        if a.source==b.source:
            raise ValueError("Shared audio")
        if abs(a.midi-b.midi)>.5:
            far+=1
            continue
        pairs.append(Pair(s,v,m,task,a,b))
    if {p.singer for p in pairs}!=sd.allowed(split):
        raise ValueError("Expected contributions from every reserved singer")
    return pairs,dict(split=split,malformed=skipped,unmatched=unmatched,far=far,pairs=len(pairs),
                      files=len({(p.soft.source,p.loud.source) for p in pairs}),
                      per_person=dict(Counter(p.singer for p in pairs)),
                      per_vowel=dict(Counter(ef.tr.VOWELS[p.vowel] for p in pairs)),
                      median_cents=float(np.median([(p.loud.midi-p.soft.midi)*100. for p in pairs])),
                      manifest=doc["manifest"],analysis=doc["analysis"],rows=sha256(measurements))


def controls(measurements,data,features,pairs):
    """Read the precise contexts of both recordings. No new window search."""
    meta = json.loads(measurements.read_text(encoding="utf8"))
    side = json.loads((features/"features.json").read_text(encoding="utf8"))
    if (meta["analysis"]!=sha256(features/"features.json")
            or side["features_sha256"]!=sha256(features/"frames.f32")):
        raise ValueError("Wrong analysis cache")
    source,_,frames = sd.features.load(data,features,verify=False,full=True,version=sd.ac.REFINED)
    items = {r["source_sha256"]:r for r in source["items"] if r["family"].startswith("vocalset/")}
    result = []
    for p in pairs:
        both = []
        for q in (p.soft,p.loud):
            entry = items[q.source]
            f = frames[entry["start"]:entry["start"]+entry["blocks"]].reshape(-1,sd.ac.CHANNELS)
            take = f[(q.start+np.arange(-sd.WINDOW,2*sd.WINDOW)).clip(0,len(f)-1)]
            if not np.allclose(sd.summary(take[sd.WINDOW:2*sd.WINDOW]),q.value,rtol=0.,atol=1.e-6):
                raise ValueError("Source and summary differ")
            both.append(take)
        result.append(both)
    return np.asarray(result)
