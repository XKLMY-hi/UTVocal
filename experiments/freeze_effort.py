"""Export the validated response for use on neutral scores. No held singers."""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from experiments import calibrate_effort as cal
from utvocal.joint import effort_curve as curve
from utvocal.provenance import sha256


def freeze(path,valid,out):
    learner = cal.ew.checked(path)
    doc = json.loads(valid.read_text(encoding="utf8"))
    s = doc["source"]
    if (doc["valid"] is not None or doc["proof"]["model"]!=sha256(path)
            or doc["proof"]["script"]!=sha256(Path(cal.__file__))
            or s["split"]!="valid" or set(s["per_person"])!=cal.ep.sd.allowed("valid")
            or s["rows"]!=learner.proof["pairs"]["rows"] or doc["choice"]!=cal.ew.choose(doc["reports"])):
        raise ValueError("Use the original, independent calibration split")
    chosen = doc["choice"]["arm"]
    kind,model = cal.variant(learner,chosen)
    if kind=="base":
        raise ValueError("Validation chose to skip the spectral response")
    proof = dict(kind=curve.PROFILE,training=sha256(path),calibration=sha256(valid),choice=chosen,
                 estimator=learner.proof["choice"],bands=kind=="both",script=sha256(Path(__file__)))
    cal.ef.Model(model.table,proof).save(out)
    result = curve.Response.load(out)
    print(chosen,result.fingerprint)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model","valid","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a = p.parse_args()
    if a.out.exists() or a.out.suffix.lower()!=".json":
        p.error("Use a fresh JSON file")
    freeze(a.model,a.valid,a.out)
