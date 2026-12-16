"""Replay manual pitch edits through the recorded-envelope inverse, without wave exports."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import original_phrase as orig
from utvocal import phrase, score, tuning
from utvocal.joint import recovery
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


def evaluate(a):
    prior = json.loads(a.prior.read_text(encoding="utf8"))
    s = score.read_ust(a.score)
    tune = tuning.Tuner.load(a.tuner)
    normal = V2Codec(a.checkpoint,a.device,retune_upper=True)
    modified = V2Codec(a.checkpoint,a.device,retune_upper=True)
    recovery.enable(modified)
    if (prior["script"]!=sha256(Path(orig.__file__)) or prior["network"]!=normal.checkpoint
            or prior["tuner"]!=sha256(a.tuner) or prior["score"]!=sha256(a.score)):
        raise ValueError("Use the same score, synthesizer and tuner")
    results = {}
    for bank,root in (("cv",a.cv),("vcv",a.tyc)):
        reference = prior["banks"][bank]
        renderer = phrase.PhraseRenderer(root,normal)
        second = phrase.PhraseRenderer(root,modified)
        base,curves = orig.automation(s,renderer.report,tune)
        p = renderer.prepare(s,tuner=tune)
        if (p.units!=base.units or [sha256(root/u.entry["wav"]) for u in p.units]!=reference["sources"]
                or {k:hashlib.sha256(x.tobytes()).hexdigest() for k,x in curves.items()}!=reference["command_sha256"]):
            raise ValueError("Different recorded unit or pitch control")
        outputs,elapsed = {},{}
        for name,engine in (("base",renderer),("recovered",second)):
            outputs[name] = {k:engine.render(p,x) for k,x in curves.items()}
        for i in range(a.runs):
            for k in (("base","recovered") if i%2 else ("recovered","base")):
                engine = second if k=="recovered" else renderer
                start = time.perf_counter()
                y = engine.render(p,curves["edit"])
                elapsed.setdefault(k,[]).append((time.perf_counter()-start)*1000)
                if not np.allclose(y,outputs[k]["edit"],atol=1.e-5,rtol=0.):
                    raise ValueError("Non-reproducible pitch edit")
        stats = orig.measure(p,curves,outputs)
        if a.device==prior["device"]:
            for k,r in stats.items():
                expected = reference["summary"][k]["neural"]
                if any(expected[j]!=r["base"][j] for j in ("total","within_50","detected")):
                    raise ValueError("Prior synthesis did not repeat")
        results[bank] = dict(measurements=stats,ms=elapsed,samples=p.samples)
        print(bank,stats["response"],flush=True)
    return dict(device=a.device,banks=results,proof=sha256(a.prior),script=sha256(Path(__file__)),
                code={m.__name__:sha256(Path(m.__file__)) for m in (phrase,recovery,recovery.deblur,orig)})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("score","cv","tyc","checkpoint","tuner","prior","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--runs",type=int,default=10)
    args = parser.parse_args()
    if (args.runs<1 or args.out.exists() or args.out.suffix.lower()!=".json"
            or any(args.out.resolve().is_relative_to(x.resolve()) for x in (args.cv,args.tyc))):
        parser.error("Choose a positive run count and a fresh result outside the banks")
    torch.set_num_threads(4)
    result = evaluate(args)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False)
