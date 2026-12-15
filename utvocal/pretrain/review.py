"""Read-only checks for completed training segments, including stop-and-resume pilots."""
import json
import math

import numpy as np
import torch

from .. import v2
from ..provenance import sha256
from . import runner


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def finite(values, label):
    check(all(type(value) in (float,int) and math.isfinite(value) for value in values),
          "Invalid or nonfinite "+label)


def check_history(rows, cfg, last):
    expected = list(range(0,last+1,cfg.validation_every))
    if last == cfg.steps and last != expected[-1]:
        expected.append(last)
    check([r["step"] for r in rows] == expected,"Unexpected validation steps")
    families = {"generated/glass","generated/tube"}
    if "vocalset" in rows[0]["domains"]:
        families.update(("vocalset/female6","vocalset/male6"))
    check(cfg.purpose == "smoke" or "vocalset" in rows[0]["domains"],"Missing validation singers")
    for row in rows:
        by = row["families"]
        check(set(by)==families,"Unexpected validation panel")
        groups = row["domains"]
        check(set(groups)=={k.split("/")[0] for k in families},"Unexpected domains")
        for d,r in groups.items():
            parts = [v for k,v in by.items() if k.startswith(d+"/")]
            check(all(part.keys()==r.keys() for part in parts),"Validation columns differ")
            for k in r:
                values = [p[k] for p in parts]
                finite(values+[r[k]],"validation values")
                check(math.isclose(np.mean(values),r[k],abs_tol=1e-7),"Validation aggregate changed")
        score = float(np.mean([d["full"] for d in groups.values()]))
        check(math.isfinite(row["score"]) and math.isclose(row["score"],score,abs_tol=1e-7),
              "Validation score mismatch")
    return min(rows,key=lambda r:r["score"])


def check_log(records, start, last, cfg, summary):
    step,elapsed = start,0.
    waits = 0.
    for row in records:
        finite(row.values(),"training log")
        step += row["steps"]
        check(step == row["step"] and row["steps"]>0 and
              math.isclose(row["lr"],cfg.rate(step),rel_tol=1e-6,abs_tol=1e-12),
              "Invalid log step or learning rate")
        elapsed += row["steps"]*row["last_s"]
        waits += row["steps"]*row["mean_wait_s"]
        check(row["last_s"]>0 and 0 <= row["mean_wait_s"] <= row["last_s"]
              and math.isclose(elapsed,row["train_s"],rel_tol=1e-6),"Inconsistent step timing")
    check(step==last and last>start,"Incomplete training log")
    check(math.isclose(elapsed,summary["train_s"],rel_tol=1e-6)
          and math.isclose(waits,summary["data_wait_s"],abs_tol=1e-6,rel_tol=1e-6),
          "Timing summary mismatch")


def projection(summary,cfg,price=None):
    """Estimate the remaining compute from this segment. Exclude setup and restarts."""
    steps = summary["steps_ran"]
    left = cfg.steps-summary["step"]
    wall = summary["wall_s"]-summary["startup_s"]
    finite([steps,left,wall,summary["train_s"],summary["mean_s"]],"runtime")
    check(steps>0 and left>=0 and wall>=summary["train_s"]>0,"Invalid timing window")
    if price is not None:
        check(math.isfinite(price) and price>=0,"Invalid hourly price")
    seconds = wall*left/steps
    interval = cfg.validation_every
    end = summary["step"]
    result = dict(steps_left=left,seconds_per_update=wall/steps,
                  sampled_audio_hours=cfg.seconds_per_step*cfg.steps/3600,
                  estimated_remaining_hours=seconds/3600,
                  included_scheduled_validation=(end==cfg.steps or end//interval>(end-steps)//interval))
    if price is not None:
        result.update(hourly_price=price,estimated_remaining_compute_charge=price*seconds/3600)
    return result


def equal_weights(first,second):
    return first.keys()==second.keys() and all(
        first[k].dtype==second[k].dtype and torch.equal(first[k],second[k]) for k in first)


def weights(folder,run,history,best):
    """Verify the optimizer checkpoint and both inference exports describe the same segment."""
    provenance = run["provenance"]
    cfg = runner.Recipe.parse(provenance["recipe"])
    with torch.random.fork_rng(devices=[]):
        model = v2.EditableCodec(cfg.model)
    check(sum(p.numel() for p in model.parameters())==run["parameters"],"Incorrect parameter count")
    result = {}
    state = torch.load(folder/"resume.pt",map_location="cpu",weights_only=True)
    check(state["format"]==runner.TRAIN_FORMAT and state["provenance"]==provenance
          and state["validation"]==history and state["step"]==run["target"],"Wrong resume state")
    opt = state["optimizer"]["state"]
    check(len(opt)==len(list(model.parameters())),"Missing optimizer state")
    for value in opt.values():
        check(float(value["step"])==run["target"]
              and torch.isfinite(value["exp_avg"]).all() and torch.isfinite(value["exp_avg_sq"]).all(),
              "Invalid optimizer state")
    result["resume.pt"] = sha256(folder/"resume.pt")
    for name,key,step in (("last.pt","model",run["target"]),("best.pt","best_model",best["step"])):
        data = torch.load(folder/name,map_location="cpu",weights_only=True)
        check(data["format"]==v2.FORMAT and data["provenance"]==provenance and data["step"]==step,
              "Wrong inference export "+name)
        model.load_state_dict(data["model"],strict=True)
        check(equal_weights(data["model"],state[key]) and
              all(torch.isfinite(t).all() for t in data["model"].values()),"Weights differ for "+name)
        result[name] = sha256(folder/name)
    return result


def review(folder,*,audit=None,price=None):
    def load(name):
        return json.loads((folder/name).read_text(encoding="utf8"))

    run,history,summary = load("run.json"),load("validation.json"),load("summary.json")
    records = [json.loads(line) for line in (folder/"train.jsonl").read_text(encoding="utf8").splitlines()]
    cfg = runner.Recipe.parse(run["provenance"]["recipe"])
    start,last = run["start"],run["target"]
    check(0<=start<last<=cfg.steps and summary["step"]==last and summary["steps_ran"]==last-start,
          "Training segment incomplete")
    if audit is not None:
        check(audit["blocks"]==cfg.blocks and (audit["full"] or cfg.purpose=="smoke")
              and all(audit[k]==run["provenance"][k] for k in ("corpus","features")),
              "Audit mismatch in dataset, role or window length")
    best = check_history(history,cfg,last)
    check(summary["best_score"]==best["score"] and summary["best_step"]==best["step"],
          "Wrong best step or score")
    check_log(records,start,last,cfg,summary)
    files = weights(folder,run,history,best)
    warnings = []
    if len(history)==1:
        warnings.append("no_scheduled_validation_yet")
    elif best["step"]==0:
        warnings.append("initial_weights_still_best")
    for domain,values in best["domains"].items():
        if values["full"]>=values["muted"]:
            warnings.append("no_latent_gain/"+domain)
        if best["step"]>0 and values["full"]>=history[0]["domains"][domain]["full"]:
            warnings.append("no_initial_gain/"+domain)
    peak = max(r["peak"] for r in best["families"].values())
    if peak>1.:
        warnings.append("float_peak_above_one")
    estimate = projection(summary,cfg,price)
    if not estimate["included_scheduled_validation"] and estimate["steps_left"]:
        warnings.append("estimate_excludes_periodic_validation")
    return dict(purpose=cfg.purpose,start=start,step=last,planned=cfg.steps,complete=last==cfg.steps,
                parameters=run["parameters"],initial_score=history[0]["score"],best_score=best["score"],
                best_step=best["step"],best_domains=best["domains"],best_peak=peak,
                latest_validated=history[-1]["step"],projection=estimate,warnings=warnings,
                data_wait_fraction=summary["data_wait_fraction"],local_code_matches=(
                    runner.fingerprint()==run["provenance"]["code"]),artifacts=files,
                run_sha256=sha256(folder/"run.json"),audit_checked=audit is not None)
