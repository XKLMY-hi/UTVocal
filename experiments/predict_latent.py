"""How much of the residual can be generated from known acoustic trajectories alone?

The codec stays frozen. All predictors and normalizers are fit on training
recordings only. Controls are assumed correct, so this does not measure the
harder task of predicting controls from a score. No audio is saved.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn

from experiments.residual_probe import fixed_panel, metrics
from utvocal import analysis_v2 as ac
from utvocal.dsp import Block,expand
from utvocal.pretrain import features
from utvocal.pretrain.sampling import Sampler
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec
from utvocal.v2 import silence_gate


def inputs(p):
    # The F0 channel is supplied by the desired trajectory at generation.
    # Do not supply audio, source phase, spectral bins or latent codes.
    return torch.cat((p[...,:ac.PITCH],p[...,ac.PITCH:ac.PITCH+1]/1200,
                      p[...,ac.ACTIVE:ac.ACTIVE+1]),-1)


def labels(z):
    if z.ndim!=3 or z.size(-1)%4:
        raise ValueError("Expected four ordered tokens per block")
    return z.reshape(z.size(0),4*z.size(1),z.size(2)//4)


def stats(x):
    std,mean = torch.std_mean(x,dim=(0,1),correction=0)
    return mean,std.clamp_min(1e-4)


class Predictor(nn.Module):
    def __init__(self,x,z,width=96):
        super().__init__()
        mx,sx = stats(x)
        mz,sz = stats(z)
        for name,tensor in (("mx",mx),("sx",sx),("mz",mz),("sz",sz)):
            self.register_buffer(name,tensor.detach().clone())
        self.net = nn.Sequential(nn.Linear(x.size(-1),width),nn.GELU(),
                                 Block(width),Block(width),Block(width),
                                 nn.LayerNorm(width),nn.Linear(width,2*z.size(-1)))

    def forward(self,x):
        mu,log_variance = self.net(((x-self.mx)/self.sx).clamp(-8,8)).chunk(2,-1)
        return mu,log_variance.clamp(-5.,3.)

    def loss(self,x,z):
        mu,log_variance = self(x)
        err = ((z-self.mz)/self.sz-mu).square()
        nll = (err*torch.exp(-log_variance)+log_variance).mean()*.5
        return err.mean()+.2*nll,err.mean().detach()

    @torch.no_grad()
    def predict(self,p,rng):
        mu,log_variance = self(inputs(p))
        noise = torch.randn(mu.shape,generator=rng,device=p.device)
        return dict(mean=self.mz+mu*self.sz,
                    draw=self.mz+(mu+noise*torch.exp(.5*log_variance))*self.sz)


def draw_crops(sampler,n):
    if sampler.split!="train" or n<1:
        raise ValueError("Only training crops can enter the predictor")
    return sorted(sampler.batch(1,n),key=lambda c:c.start)


@torch.no_grad()
def encode(codec,train,crops):
    if train.split!="train" or codec.model.config.tokens_per_block!=4:
        raise ValueError("Use training examples and a 200 Hz model")
    x,z = [],[]
    for i in range(0,len(crops),12):
        wave,p = train.tensors(crops[i:i+12],codec.device)
        x.append(inputs(p))
        z.append(labels(codec.model.encode(wave,p)))
    return torch.cat(x),torch.cat(z)


def fit(x,z,steps,batch,seed):
    if x.shape[:2]!=z.shape[:2] or min(steps,batch)<1:
        raise ValueError("Invalid predictor training panel")
    torch.manual_seed(seed)
    net = Predictor(x,z).to(x.device)
    opt = torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    rng = torch.Generator(device=x.device).manual_seed(seed+17)
    history = []
    records = []
    for i in range(1,steps+1):
        select = torch.randint(0,len(x),(batch,),generator=rng,device=x.device)
        opt.param_groups[0]["lr"] = .001*(.55+.45*np.cos(np.pi*i/steps))
        opt.zero_grad(set_to_none=True)
        loss,err = net.loss(x[select],z[select])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        records.append(torch.stack((loss.detach(),err)))
        if i%100==0 or i==steps:
            average = torch.stack(records).mean(0).tolist()
            history.append(dict(step=i,loss=average[0],train_mse=average[1]))
            records.clear()
    return net.eval(),history


@torch.inference_mode()
def assess(codec,net,valid,crops):
    if valid.split!="valid":
        raise ValueError("Use the development panel only")
    model = codec.model
    rows = []
    for j,crop in enumerate(crops):
        x,p = valid.tensors([crop],codec.device)
        source = valid.items[crop.index]
        s = model.spectrum(x)
        z = model.encode_spectrum(s,p)
        reference = model.synthesize(s*model.support(p))
        q = model.carrier.quadrature(model.carrier.analyze_phase(x,p))
        tone = model.carrier(p,p[...,ac.PITCH:ac.PITCH+1],q)
        gate = expand(silence_gate(p),x.shape[1]).squeeze(2)
        prediction = net.predict(p,torch.Generator(device=x.device).manual_seed(13019+j))
        baseline = net.mz.expand_as(labels(z)).reshape_as(z)
        items = dict(oracle=z,muted=torch.zeros_like(z),population=baseline,
                     side=model.encode_spectrum(torch.zeros_like(s),p))
        items.update({k:v.reshape_as(z) for k,v in prediction.items()})
        # Same realization as the frozen residual probe, across every arm.
        noise = torch.randn(x.shape,device=x.device,generator=torch.Generator(device=x.device).manual_seed(99173+j))
        waves = {k:model.synthesize(model.residual(code,p,noise)) for k,code in items.items()}
        scores = metrics(model,reference,waves,x,tone,gate)
        for name,code in items.items():
            scores[name]["mse"] = float((code-z).square().mean())
            scores[name]["std_mse"] = float(((labels(code)-labels(z))/net.sz).square().mean())
        # Check how much decoder energy comes from the stochastic branch with the true code.
        a,b = model.predict(z,p)
        power = (b*model.spectrum(noise)).abs().square().sum()
        fraction = float(power/(power+a.abs().square().sum()).clamp_min(1e-12))
        digest = hashlib.sha256(x.cpu().numpy())
        digest.update(p.cpu().numpy())
        rows.append(dict(source=source["source_sha256"],family=source["family"],style=source["style"],
                         start=crop.start-source["start"],input_sha256=digest.hexdigest(),systems=scores,
                         reference_rms=float(reference.square().mean().sqrt()),stochastic_energy=fraction))
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["family"]].append(row)
        if row["family"].startswith("vocalset/"):
            groups["vocalset"].append(row)
    results = {}
    for group,data in groups.items():
        info = {}
        for key in data[0]["systems"]:
            def vector(name,arm=key):
                return np.array([r["systems"][arm][name] for r in data])
            stats = {k:float(np.median(vector(k))) for k in data[0]["systems"][key]}
            for field in ("mse","std_mse"):
                total = float(vector(field,"population").sum())
                stats["r2_"+field] = 1.-float(vector(field).sum())/total if total>0 else None
            change = vector("residual_sc")-vector("residual_sc","muted")
            stats.update(lower_than_muted=int((change<0).sum()),paired_vs_muted=float(change.mean()))
            info[key] = stats
        results[group] = dict(n=len(data),arms=info,stochastic=float(np.median([r["stochastic_energy"] for r in data])))
    return results


def run(args):
    store = features.load(args.data,args.features,full=True)
    train = Sampler(*store,seed=32017,blocks=60,split="train")
    valid = Sampler(*store,seed=7721,blocks=60,split="valid")
    crops = draw_crops(train,args.examples)
    panel = list(fixed_panel(valid,32))
    people = {train.items[c.index]["family"] for c in crops}
    if not people.isdisjoint(valid.names):
        raise ValueError("Overlapping recordings or source families")
    signature = hashlib.sha256(json.dumps([vars(c) for c in crops],sort_keys=True).encode("utf8"))
    report = dict(train_crops_sha256=signature.hexdigest(),families=Counter(train.items[c.index]["family"] for c in crops),
                  distinct_train_clips=len({c.index for c in crops}),steps=args.steps,batch=args.batch,
                  seed=args.seed,torch=str(torch.__version__),numpy=np.__version__,device=args.device,
                  corpus=sha256(args.data/"corpus.json"),features=sha256(args.features/"features.json"),
                  script=sha256(Path(__file__)),models={})
    for path in args.checkpoint:
        t0 = time.perf_counter()
        codec = V2Codec(path,args.device)
        if codec.checkpoint in report["models"] or any(
                codec.provenance[k]!=report[k] for k in ("corpus","features")):
            raise ValueError("Use distinct weights trained on this corpus")
        print(path,"reading",len(crops),"training crops",flush=True)
        x,z = encode(codec,train,crops)
        net,history = fit(x,z,args.steps,args.batch,args.seed)
        del x,z
        rows = assess(codec,net,valid,panel)
        table = summarize(rows)
        result = dict(parameters=sum(w.numel() for w in net.parameters()),step=codec.step,
                      config=codec.provenance["recipe"]["model"],history=history,
                      summary=table,cases=rows,total_s=time.perf_counter()-t0)
        report["models"][codec.checkpoint] = result
        for k,info in table.items():
            print(k,"R2",round(info["arms"]["mean"]["r2_mse"],3),
                  {name:round(row["residual_sc"],4) for name,row in info["arms"].items()},flush=True)
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--features",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,nargs="+",required=True)
    parser.add_argument("--examples",type=int,default=1536)
    parser.add_argument("--steps",type=int,default=1500)
    parser.add_argument("--batch",type=int,default=12)
    parser.add_argument("--seed",type=int,default=391)
    parser.add_argument("--device",choices=["cuda","cpu"],default="cpu")
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if (args.out.exists() or any(args.out.resolve().is_relative_to(p.resolve()) for p in (args.data,args.features))
            or min(args.steps,args.batch,args.examples)<1):
        parser.error("Expected positive counts and a new report outside the source stores")
    torch.set_num_threads(2)
    result = run(args)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
