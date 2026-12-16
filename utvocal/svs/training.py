"""Common, resumable single-device loop for the two trainable SVS stages."""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from .. import analysis_v2, dsp, expression, v2
from ..provenance import sha256
from . import adversarial, config, precision as amp, storage, wave, wave_task

FORMAT = "utvocal.svs.training.v1"
EXPORT = "utvocal.svs.inference.v1"
ROOT = Path(__file__).resolve().parents[2]


def fingerprint(stage):
    from .. import periodicity
    modules = [storage,config,amp,analysis_v2,dsp,periodicity,expression,v2,wave,adversarial]
    if stage=="wave":
        modules.append(wave_task)
    if stage=="score":
        from .. import articulation,acoustic,tuning,score,vowel_prior
        from ..joint import sequence,tract,acoustics
        from . import score_model,score_data,score_task
        modules.extend((articulation,acoustic,tuning,score,vowel_prior,sequence,tract,
                        acoustics,score_model,score_data,score_task))
    return {m.__name__:sha256(Path(m.__file__)) for m in modules}|{"runner":sha256(Path(__file__))}


def atomic(path,value,*,binary=False):
    tmp = path.with_name(path.name+".partial")
    with tmp.open("wb") as f:
        if binary:
            torch.save(value,f)
        else:
            f.write(json.dumps(value,allow_nan=False,indent=2,ensure_ascii=False).encode("utf8")+b"\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def cpu_state(value):
    if isinstance(value,torch.Tensor):
        return value.detach().to(device="cpu",copy=True)
    if isinstance(value,dict):
        return {k:cpu_state(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return type(value)(cpu_state(v) for v in value)
    return deepcopy(value)


def read_state(path):
    obj = torch.load(path,weights_only=True,map_location="cpu")
    if not isinstance(obj,dict) or obj.get("format")!=FORMAT:
        raise ValueError("Expected an SVS training checkpoint")
    return obj


def sync(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)


def seed(value):
    torch.manual_seed(value)
    np.random.seed(value%(2**32))


def native_bf16(device):
    # PyTorch 2.3 has no including_emulation switch. On Volta reject BF16
    # before any emulation or allocation, regardless of the wheel version.
    if device.type!="cuda" or torch.cuda.get_device_capability(device)[0]<8:
        return False
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        return torch.cuda.is_bf16_supported()


def precision(device,requested):
    if device.type=="cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA not available")
    available = native_bf16(device)
    if requested=="auto":
        return "bf16" if available else "fp32"
    if requested=="fp16":
        if device.type!="cuda" or torch.cuda.get_device_capability(device)[0]<7:
            raise ValueError("Use CUDA FP16 only on Volta or newer")
        return requested
    if requested not in ("fp32","bf16") or requested=="bf16" and not available:
        raise ValueError("Unsupported precision on this device")
    return requested


def environment(device):
    report = dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
                  device=str(device),cuda=torch.version.cuda,system=platform.system(),
                  blas_threads={k:os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")})
    if device.type=="cuda":
        properties = torch.cuda.get_device_properties(device)
        report.update(hardware=properties.name,capacity_mib=properties.total_memory/2**20,
                      cudnn=torch.backends.cudnn.version(),
                      cudnn_v8_disabled=os.environ.get("TORCH_CUDNN_V8_API_DISABLED")=="1",
                      capability=list(torch.cuda.get_device_capability(device)))
    return report


def metrics(values):
    out = {k:float(v) for k,v in values.items()}
    if not all(math.isfinite(v) for v in out.values()):
        raise FloatingPointError("Nonfinite training statistics")
    return out


def timing(rows,cfg,step):
    times = [r["seconds"] for r in rows]
    # Exclude compilation and startup when there is a complete warm sample.
    warm = times[2:] if len(times)>=5 else times
    means = defaultdict(list)
    for r in rows:
        for k,v in r["train"].items():
            means[k].append(v)
    avg = float(np.mean(warm))
    return dict(steps=len(rows),warm_steps=len(warm),mean_s=avg,p50_s=float(np.median(warm)),
                p95_s=float(np.percentile(warm,95)),seconds=sum(times),
                audio_per_second=cfg.frames*cfg.batch*dsp.HOP/dsp.SR/avg,
                remaining_hours_no_io=(cfg.steps-step)*avg/3600.,
                train={k:float(np.mean(v)) for k,v in means.items()})


def verify_checkpoint(state):
    proof,history = state["proof"],state["history"]
    stage,step = proof["stage"],state["step"]
    recipe = config.Recipe.parse(proof["recipe"])
    if (stage not in ("wave","score") or type(step)!=int or not 0<=step<=getattr(recipe,stage).steps
            or set(state["optimizers"])!=({"wave","critics"} if stage=="wave" else {"score"})):
        raise ValueError("Invalid training step, task or optimizer")
    schedule = proof["recipe"][stage]
    scale = state.get("scaler")
    if (not isinstance(scale,dict) or bool(scale)!=(proof["precision"]=="fp16")
            or scale and (not math.isfinite(scale["scale"]) or scale["scale"]<=0.)):
        raise ValueError("Missing or invalid gradient scaling state")
    expected = [i for i in range(step+1) if i%schedule["validate"]==0 or i==schedule["steps"]]
    if ([h["step"] for h in history]!=expected
            or [row["step"] for row in state["pending"]]!=list(range(expected[-1]+1,step+1))):
        raise ValueError("Missing validation or incomplete training history")
    for h in history:
        if not math.isfinite(h["valid"]["score"]):
            raise ValueError("Nonfinite validation")
    for name,optimizer in state["optimizers"].items():
        want = max(0,step-proof["recipe"]["critic_start"]+1) if name=="critics" else step
        steps = {float(q["step"]) for q in optimizer["state"].values()}
        params = {idx for group in optimizer["param_groups"] for idx in group["params"]}
        if (steps!=({float(want)} if want else set())
                or set(optimizer["state"])!=(params if want else set())):
            raise ValueError("Optimizer and training counters disagree")
    # Keep the untrained initial score for comparison; only post-update
    # checkpoints can become export candidates.
    best = min(history[1:],key=lambda r:r["valid"]["score"],default=None)
    if (best is None)!=(state["best"] is None) or best and (
            best["step"]!=state["best"]["step"] or best["valid"]["score"]!=state["best"]["score"]):
        raise ValueError("Wrong validation selection")


def load_corpus(folder,recipe,*,verify=True,controls_only=False):
    lock = None
    if recipe.name!="fixture":
        lock = json.loads((ROOT/"recipes"/"svs_sources.json").read_text("utf8"))
    store = storage.Store(folder,lock=lock,verify=verify,controls_only=controls_only)
    if (recipe.name=="fixture")!=store.meta["fixture"]:
        raise ValueError("Never mix synthetic checks with real training")
    return store


def train(*,stage,store,recipe,out,device="cpu",micro=None,precision_name="fp32",stop_after=None,
          resume=False,threads=1,log_every=50):
    if stage not in ("wave","score") or threads<=0 or log_every<=0 or device not in ("cpu","cuda"):
        raise ValueError("Invalid execution configuration")
    if stage=="wave" and store.wave is None:
        raise ValueError("Waveform training requires a complete verified PCM store")
    cfg = getattr(recipe,stage)
    micro = cfg.batch if micro is None else micro
    stop = cfg.steps if stop_after is None else stop_after
    if micro<1 or cfg.batch%micro or not 1<=stop<=cfg.steps:
        raise ValueError("Microbatch must divide the global batch and stop must be an absolute step")
    if (out.resolve().is_relative_to(store.path) or store.path.is_relative_to(out.resolve())
            or (recipe.name=="fixture")!=store.meta["fixture"]):
        raise ValueError("Check corpus role and output directory")
    started = time.perf_counter()
    torch.set_num_threads(threads)
    device = torch.device(device)
    kind = precision(device,precision_name)
    software = environment(device)
    proof = dict(stage=stage,recipe=recipe.as_dict(),data=store.sha,source=store.meta["identities"],
                 partition=storage.digest(storage.lineage(store.meta)),
                 micro=micro,precision=kind,code=fingerprint(stage),threads=threads,device=software)
    path = out/"resume.pt"
    prior,history,pending,best = 0,[],[],None
    if resume:
        state = read_state(path)
        verify_checkpoint(state)
        if state["proof"]!=proof or not state["step"]<stop:
            raise ValueError("Resume with identical code, data, recipe, execution and a later stop")
        prior,history,pending,best = (state[k] for k in ("step","history","pending","best"))
    elif out.exists():
        raise FileExistsError("Use a new output or explicitly resume")
    seed(recipe.seed)
    if device.type=="cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats(device)
    if stage=="wave":
        cls = wave_task.WaveTask
    else:
        from .score_task import ScoreTask as cls
    task = cls(store,recipe,device,kind,micro)
    if resume:
        for name,model in task.models.items():
            model.load_state_dict(state["networks"][name],strict=True)
        for name,opt in task.optimizers.items():
            opt.load_state_dict(state["optimizers"][name])
        task.scaler.load_state_dict(state["scaler"])
        del state
    else:
        out.mkdir(parents=True,exist_ok=False)
    info = dict(format=FORMAT,proof=proof,model=task.info,resumed_from=prior,
                setup_s=time.perf_counter()-started,history=history)
    print(stage,kind,software.get("hardware","cpu"),"batch",cfg.batch,"micro",micro,
          "range",prior,stop,"setup",round(info["setup_s"],2),task.info,flush=True)
    first = prior+1 if resume else 0
    for i in range(first,stop+1):
        if i:
            sync(device)
            t = time.perf_counter()
            for attempt in range(9):
                seed(recipe.seed+i)
                try:
                    row = metrics(task.step(i))
                    break
                except amp.Retry:
                    if attempt==8:
                        raise
                    print(stage,i,"retry scale",task.scaler.get_scale(),flush=True)
            if kind=="fp16":
                row.update(loss_scale=task.scaler.get_scale(),retries=attempt)
            sync(device)
            elapsed = time.perf_counter()-t
            pending.append(dict(step=i,seconds=elapsed,train=row))
            if i<=3 or i%log_every==0 or i==stop:
                print(stage,i,round(row["loss"],5),f"{elapsed*1000:.1f} ms",flush=True)
        if i%cfg.validate==0 or i==cfg.steps:
            stats = timing(pending,cfg,i) if pending else None
            t = time.perf_counter()
            valid = task.validate()
            storage.canonical(valid)
            sync(device)
            history.append(dict(step=i,valid=valid,throughput=stats,validation_s=time.perf_counter()-t))
            if i and (best is None or valid["score"]<best["score"]):
                best = dict(step=i,score=valid["score"],inference=cpu_state(task.inference()))
            pending = []
            print("validation",i,round(valid["score"],6),"s",round(history[-1]["validation_s"],2),flush=True)
        if not i or (i%cfg.save and i!=stop and i!=cfg.steps):
            continue
        if proof["code"]!=fingerprint(stage):
            raise ValueError("Training modules changed, keeping the previous checkpoint")
        state = dict(format=FORMAT,proof=proof,step=i,history=history,pending=pending,best=best,
                     scaler=task.scaler.state_dict(),networks={k:v.state_dict() for k,v in task.models.items()},
                     optimizers={k:v.state_dict() for k,v in task.optimizers.items()})
        verify_checkpoint(state)
        atomic(path,state,binary=True)
        del state
        info.update(step=i,complete=i==cfg.steps,best_step=best and best["step"],best=best and best["score"],
                    elapsed_s=time.perf_counter()-started,pending=timing(pending,cfg,i) if pending else None)
        if device.type=="cuda":
            info.update(peak_mib=torch.cuda.max_memory_allocated(device)/2**20,
                        reserved_mib=torch.cuda.max_memory_reserved(device)/2**20)
        atomic(out/"report.json",info)
    return info


def add_args(p):
    p.add_argument("stage",choices=("wave","score"))
    for name in ("data","recipe","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--precision",choices=amp.MODES,default="fp32")
    p.add_argument("--micro",type=int)
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--stop-after",type=int)
    p.add_argument("--log-every",type=int,default=50)
    p.add_argument("--resume",action="store_true")


def run(a):
    recipe = config.Recipe.load(a.recipe)
    # Score losses and support extraction only need the verified frame labels.
    store = load_corpus(a.data,recipe,controls_only=a.stage=="score")
    return train(stage=a.stage,store=store,recipe=recipe,out=a.out,device=a.device,micro=a.micro,
                 precision_name=a.precision,stop_after=a.stop_after,resume=a.resume,
                 threads=a.threads,log_every=a.log_every)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_args(parser)
    run(parser.parse_args())
