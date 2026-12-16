"""Train modulation filters through a frozen 48 kHz generator on training vowels.

Only training recordings are sampled for updates. Conditional validation uses
new voiced segments and a fixed noise draw. It must be followed by a separate
test of complete songs with fully predicted pitch and intensity.
"""
import argparse
from copy import deepcopy
from dataclasses import asdict
import math
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.nn import functional as F

from experiments import fit_nuance as fit,render_motion as render
from utvocal.provenance import sha256
from utvocal.svs import artifact,checks,config,nuance as nu,precision,response,storage,training as tr,wave


class Panel:
    def __init__(self,store,role,device):
        examples = list(fit.collect(store,role))
        self.base = fit.Study(examples,device)
        pieces = []
        for v in examples:
            x = store.recording(v.index)[1][v.start:v.start+nu.HOLD]
            if x.shape!=(nu.HOLD,nu.ac.CHANNELS) or store.rows[v.index]["split"]!=role:
                raise ValueError("Changed modulation interval")
            pieces.append(x)
        self.frames = torch.as_tensor(np.stack(pieces),device=device)
        self.device = device

    def get(self,indices):
        color,guide,_ = self.base.tensors
        return (self.frames[indices],color[indices],guide[indices])

    def draw(self,rng,n):
        if self.base.role!="train":
            raise ValueError("Held segments are for scoring only")
        return self.get(rng.choice(self.base.count,n,p=self.base.prob))


def locked(a,store,device):
    identity,info,chosen = artifact.read_best(a.wave,"wave")
    if store.sha!=identity["data"] or storage.digest(storage.lineage(store.meta))!=identity["partition"]:
        raise ValueError("Wave and modulation data must be identical")
    decoder = wave.Generator(config.Recipe.parse(identity["recipe"]).generator)
    decoder.load_state_dict(chosen["weights"],strict=True)
    state,condition = nu.selected(a.flow,1.,"joint",a.solver)
    source = nu.checked(condition,state,identity)
    return (decoder.eval().requires_grad_(False).to(device),source.to(device),
            dict(wave=info,flow=condition["sha256"],solver=a.solver,data=store.sha,
                 partition=identity["partition"],balance="partial"))


class System:
    def __init__(self,decoder,motion,device,solver):
        self.decoder = decoder
        self.motion = motion
        self.solver = solver
        if (any(p.requires_grad for net in (decoder,motion) for p in net.parameters())
                or decoder.training or motion.training):
            raise ValueError("Freeze the waveform generator and motion predictor")
        self.front = render.Acoustic().to(device)
        self.meter = render.Meter().to(device)

    def measure(self,model,items,generator,*,objective="wave"):
        frames,color,guide = items
        signal = F.pad(guide,(nu.PAD,nu.PAD))
        with torch.no_grad():
            y = self.motion.sample(color,signal,generator,self.solver)
            target = self.meter.measures(self.meter.actual(frames),guide)
        z = model(y,signal,color)[:,nu.PAD:-nu.PAD]
        inputs = self.front.controls(frames,z)
        if objective=="wave":
            f0 = frames[...,nu.ac.PITCH:nu.ac.PITCH+1]
            sources = wave.random_sources(inputs,generator,training=True)
            pcm = self.decoder(inputs,f0,*sources)
            features = self.meter.generated(pcm,f0)
        elif objective=="control":
            features = self.meter.actual(inputs)
        else:
            raise ValueError("Specify a measurement point")
        return target,self.meter.measures(features,guide)


@torch.no_grad()
def evaluate(sys,model,data,limit):
    if data.base.role!="valid" or limit<1:
        raise ValueError("Evaluate a held-out modulation panel")
    model.eval()
    domains = {}
    rng = np.random.default_rng(827121)
    generator = precision.generator(data.device,12510,0,12)
    for group,items in data.base.groups.items():
        idx = rng.choice(items,min(len(items),limit),replace=False)
        target,result = [],[]
        # Both objectives are judged on the actual decoded waveform.
        for i in range(0,len(idx),16):
            a,b = sys.measure(model,data.get(idx[i:i+16]),generator)
            target.append(a)
            result.append(b)
        def flatten(group):
            return tuple(torch.cat(rows) for rows in zip(*group,strict=True))
        a,b = flatten(target),flatten(result)
        score = sys.meter.error(a,b).item()
        def summary(values):
            return dict(changes=values[0].mean(0).cpu().tolist(),coupling=values[1].mean().item(),
                        pulse=values[2].mean().item())
        domains[group] = dict(score=score,target=summary(a),generated=summary(b),n=len(idx))
    value = float(np.mean([s["score"] for s in domains.values()]))
    if not math.isfinite(value):
        raise FloatingPointError("Nonfinite rendered validation")
    return dict(score=value,domains=domains)


def run(a,store):
    if (not 1<=a.steps<=50000 or not 1<=a.interval<=a.steps or not 1<=a.batch<=128 or
            not 1<=a.solver<=16 or not 1<=a.panel<=1024 or not 0.<a.rate<=.1):
        raise ValueError("Invalid response training options")
    device = torch.device(a.device)
    tr.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    tic = time.perf_counter()
    decoder,source,info = locked(a,store,device)
    sim = System(decoder,source,device,a.solver)
    train = Panel(store,"train",device)
    valid = Panel(store,"valid",device)
    if train.base.indices&valid.base.indices:
        raise ValueError("Query recording used in training")
    spec = response.Structure(a.conditional,not a.no_phase)
    net = response.Response(spec).to(device)
    avg = deepcopy(net).eval().requires_grad_(False)
    opt = precision.adam(net,device,a.rate,(.9,.98))
    proof = dict(info,steps=a.steps,interval=a.interval,batch=a.batch,rate=a.rate,seed=a.seed,panel=a.panel,
                 device=tr.environment(device),objective=a.objective,structure=asdict(spec),
                 module=sha256(Path(response.__file__)),generator=sha256(Path(nu.__file__)),
                 meter=sha256(Path(render.__file__)),script=sha256(Path(__file__)),
                 collector=sha256(Path(fit.__file__)),code=tr.fingerprint("wave"))
    print("windows",train.base.count,valid.base.count,"params",precision.parameters(net),
          "prepared",round(time.perf_counter()-tic,1),flush=True)
    baseline = dict(step=0,**evaluate(sim,avg,valid,a.panel))
    best,history = None,[]
    print("baseline",baseline["score"],flush=True)
    timer = time.perf_counter()
    count = min(100,a.interval)
    for i in range(1,a.steps+1):
        opt.param_groups[0]["lr"] = a.rate*(.55+.45*math.cos(math.pi*i/a.steps))
        opt.zero_grad(set_to_none=True)
        batch = train.draw(rng,a.batch)
        y,z = sim.measure(net,batch,precision.generator(device,a.seed,i,32),objective=a.objective)
        loss = sim.meter.error(y,z)+.006*net.parameters_for(batch[1]).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),.8,error_if_nonfinite=True)
        opt.step()
        precision.ema(avg,net,i)
        if i%count==0:
            tr.sync(device)
            print("step",i,round(loss.item(),5),round((time.perf_counter()-timer)*1000/count,2),"ms",flush=True)
            timer = time.perf_counter()
        if i%a.interval==0 or i==a.steps:
            row = dict(step=i,**evaluate(sim,avg,valid,a.panel))
            history.append(row)
            if best is None or row["score"]<best["score"]:
                if best is None:
                    a.out.mkdir(parents=True,exist_ok=False)
                best = row
                obj = dict(format=response.FORMAT,proof=proof,validation=best,
                           weights=tr.cpu_state(avg.state_dict()))
                tr.atomic(a.out/response.NAME,obj,binary=True)
            tr.atomic(a.out/"report.json",dict(proof=proof,baseline=baseline,history=history,selected=best["step"],
                     sha256=sha256(a.out/response.NAME),seconds=time.perf_counter()-tic,
                     coverage=dict(train=train.base.coverage,valid=valid.base.coverage)))
            print("valid",i,round(row["score"],5),"best",best["step"],round(time.perf_counter()-tic,1),"s",flush=True)
            timer = time.perf_counter()
    response.selected(a.out)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=Path("data/svs-A"))
    p.add_argument("--wave",type=Path,required=True)
    p.add_argument("--flow",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--objective",choices=("control","wave"),default="wave")
    p.add_argument("--conditional",action="store_true")
    p.add_argument("--no-phase",action="store_true")
    p.add_argument("--rate",type=float,default=.008)
    for k,v in dict(seed=17231,steps=4000,interval=250,panel=96,solver=5,batch=16,threads=1).items():
        p.add_argument("--"+k,type=int,default=v)
    return p


if __name__=="__main__":
    p = parser()
    a = p.parse_args()
    if (a.out.exists() or any(a.out.resolve().is_relative_to(v.resolve()) for v in (a.wave,a.flow,a.data))
            or not 1<=a.threads<=32):
        p.error("Use a new folder outside the stage and data directories")
    torch.set_num_threads(a.threads)
    run(a,tr.load_corpus(a.data,checks.recipe("pretrain"),controls_only=True))
