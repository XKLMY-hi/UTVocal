"""Compare label-blind and Japanese onset estimates without looking at a bank during indexing."""
import argparse
from collections import defaultdict
from itertools import groupby
import json
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np

from experiments.tune_pitch import split
from experiments.worldline_reference import verify_panel
from utvocal import loose,resampling
from utvocal.dsp import SR
from utvocal.inference import load_audio
from utvocal.pretrain import nitech
from utvocal.provenance import sha256
from utvocal.tuning import onset_class
from utvocal.voicebank import resolve_entry,scan


def compare(x,alias,pre):
    a = loose.timing(x,SR,len(x))
    b = loose.timing(x,SR,len(x),alias=alias)
    return dict(alias=alias,target=pre,flags=b["flags"],group=onset_class(alias),
                blind=(a["anchor_sample"]-pre)*1000/SR,japanese=(b["anchor_sample"]-pre)*1000/SR)


def tyc(bank,panel):
    if panel["panel"]!="ksnm":
        raise ValueError("Timing evaluation uses the development aliases only")
    report = scan(bank)
    for row in verify_panel(panel):
        entry = resolve_entry(report,row["alias"])
        path = bank/entry["wav"]
        if (sha256(path)!=row["sha256"] or row["start"]!=entry["start_sample"]
                or row["stop"]!=entry["end_sample"] or round(entry["preutterance_ms"]*SR/1000)!=row["pre"]):
            raise ValueError("Different source or landmark")
        audio = load_audio(path,start=row["start"],stop=row["stop"],resampler=resampling.VERSION)
        alias = row["alias"][2:3]
        value = compare(audio,alias,row["pre"])
        yield dict(**value,layer=row["layer"],source=row["sha256"])


def notes(labels):
    for (_,_,midi),unit in groupby(labels,key=lambda q:(q.score_start,q.score_stop,q.midi)):
        if midi is None:
            continue
        seq = list(unit)
        v = next((p for p in seq if p.symbol in set("aiueo")),None)
        if v:
            yield seq,v


def nitech_set(raw):
    splits = split()
    leads = defaultdict(list)
    validation = []
    skipped = defaultdict(int)
    for file,sha,x,labels in nitech.load(raw/nitech.ARCHIVE):
        key = file[-3:]
        if key in splits["test"]:
            continue
        for seq,v in notes(labels):
            first = seq[0]
            if key in splits["train"]:
                leads[first.symbol].append((v.start-first.start)*1000/SR)
                continue
            if not (seq==[v] or seq==[first,v]):
                skipped["not_single_cv"] += 1
                continue
            token = (first.symbol if first!=v else "")+v.symbol
            if token not in loose.KANA or token in ("ti","tu","di","du"):
                skipped["unknown"] += 1
                continue
            # The annotation bounds the snippet only. Its internal consonant /
            # vowel boundary is never sent to either estimator.
            lead = 2400
            sample = np.pad(x[first.start:v.stop],(lead,lead))
            try:
                case = compare(sample,loose.KANA[token],v.start-first.start+lead)
            except ValueError as err:
                if str(err)!="Silent clip":
                    raise
                skipped["silent"] += 1
                continue
            validation.append(dict(**case,source=sha,song=key,start=first.start))
    medians = {k:dict(observations=len(v),median=float(np.median(v))) for k,v in leads.items()}
    return dict(train_songs=splits["train"],valid_songs=splits["valid"],medians=medians,
                skipped=skipped,validation=validation)


def stats(rows):
    if not rows:
        raise ValueError("Empty evaluation group")
    info = dict(n=len(rows),flagged=sum(bool(r["flags"]) for r in rows))
    for key in ("blind","japanese"):
        y = np.array([r[key] for r in rows])
        x = abs(y)
        info[key] = dict(bias=float(np.median(y)),mae=float(x.mean()),median=float(np.median(x)),
                         p90=float(np.percentile(x,90)),p95=float(np.percentile(x,95)),
                         maximum=float(x.max()),within_25=int((x<=25.05).sum()))
    info["improved"] = sum(abs(r["japanese"])<abs(r["blind"]) for r in rows)
    info["regressed"] = sum(abs(r["japanese"])>abs(r["blind"]) for r in rows)
    return info


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[str(row["group"])].append(row)
    return dict(all=stats(rows),by_onset={k:stats(items) for k,items in groups.items()})


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",type=Path,default=Path("data/raw"))
    p.add_argument("--bank",type=Path,default=Path("data/tyc"))
    p.add_argument("--panel",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    if args.out.exists() or any(args.out.resolve().is_relative_to(d.resolve()) for d in (args.raw,args.bank)):
        p.error("Use a fresh result outside the recordings")
    result = dict(panel=sha256(args.panel),estimator=sha256(Path(loose.__file__)),source=nitech.CREDIT)
    data = nitech_set(args.raw)
    data["summary"] = summary(data["validation"])
    result["nitech"] = data
    print("NIT",data["summary"]["all"],flush=True)
    panel = json.loads(args.panel.read_text(encoding="utf8"))
    cases = list(tyc(args.bank,panel))
    result.update(tyc=dict(cases=cases,summary=summary(cases)))
    print("TYC",result["tyc"]["summary"]["all"],flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False,ensure_ascii=False,indent=2)
