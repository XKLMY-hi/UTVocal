"""Train from written notes plus independent timbre support and auxiliary crops."""
from collections import defaultdict
from copy import deepcopy

import numpy as np
import torch
from torch.nn import functional as F

from .. import analysis_v2 as ac, tuning
from ..joint import acoustics as ja, tract as tr
from . import score_data as sd
from .score_model import ScoreModel
from .wave_task import ema,generator,parameters


# Each group has one vote regardless of how many frequency bins it carries.
BAND = slice(ja.SHAPE.stop,ja.SHAPE.stop+len(ac.LIMITS)-1)
GROUPS = (("level",slice(0,1),.26),("strength",slice(1,2),.16),
          ("shape",ja.SHAPE,.32),("spectrum",BAND,.18),("air",slice(BAND.stop,None),.08))


def masked(values,weight):
    return (values*weight).flatten(1).sum(1)/weight.flatten(1).sum(1).clamp_min(1.)


def weights(mask):
    # Normalize per example, including auxiliary windows that only supply a
    # shape target. Empty channels do not silently lower the reported loss.
    parts = []
    for _,sl,importance in GROUPS:
        m = mask[...,sl]
        parts.append(m*(importance/m.sum((1,2),keepdim=True).clamp_min(1.)))
    w = torch.cat(parts,-1)
    return w/w.sum((1,2),keepdim=True).clamp_min(1.e-6)


def loss(net,batch,scale,rng,bf16):
    b = batch
    truth = ((b.target-b.base)/scale).clamp(-8.,8.)
    mask = weights(b.weights)
    device = truth.device
    with torch.autocast(device_type=device.type,enabled=bf16,dtype=torch.bfloat16):
        delta,h = net(b.tokens,b.features,b.midi,b.code,b.color)
        pitch = net.pitch(b.pitch_features)
    center = (F.smooth_l1_loss(delta,truth,reduction="none",beta=.45)*mask).sum((1,2))
    d = delta-truth
    m = weights(torch.minimum(b.weights[:,2:],b.weights[:,:-2]))
    change = ((d[:,2:]-d[:,:-2]).abs()*m).sum((1,2))
    f0 = masked(F.smooth_l1_loss(pitch,b.pitch_target,reduction="none",beta=.35),b.pitch_valid)
    motion = masked((torch.diff(pitch,dim=1)-torch.diff(b.pitch_target,dim=1)).abs(),
                    b.pitch_valid[:,:-1]*b.pitch_valid[:,1:])
    residual = torch.where(b.weights>0,(truth-delta.detach()).clamp(-4.,4.),0.)
    noise = torch.randn(residual.shape,device=device,generator=rng)
    t = torch.rand((len(noise),1,1),device=device,generator=rng)
    with torch.autocast(device_type=device.type,enabled=bf16,dtype=torch.bfloat16):
        velocity = net.flow(h.detach(),torch.lerp(noise,residual,t),t)
    flow = ((velocity-(residual-noise)).square()*mask).sum((1,2))
    total = center+.16*change+.5*f0+.15*motion+.15*flow
    return dict(loss=total.mean(),acoustics=center.mean(),motion=change.mean(),pitch=f0.mean(),
                pitch_change=motion.mean(),flow=flow.mean(),pitch_coverage=b.pitch_valid.mean())


def evaluate(net,b,scale):
    delta,_ = net(b.tokens,b.features,b.midi,b.code,b.color)
    target = (b.target-b.base)/scale
    difference = (target-delta).abs()
    w = weights(b.weights)
    metrics = dict(error=(difference*w).sum((1,2)),base=(target.abs()*w).sum((1,2)))
    for key,sl,_ in GROUPS:
        metrics[key] = masked(difference[...,sl]*scale[sl],b.weights[...,sl])
    metrics["shape_db"] = metrics.pop("shape")*tr.DB
    pred = net.pitch(b.pitch_features).clamp(-tuning.LIMIT/100.,tuning.LIMIT/100.)
    metrics.update(pitch_frames=b.pitch_valid.sum(1),
                   pitch_abs=((pred-b.pitch_target).abs()*b.pitch_valid).sum(1)*100.,
                   written_abs=(b.pitch_target.abs()*b.pitch_valid).sum(1)*100.)
    return metrics


class ScoreTask:
    def __init__(self,store,recipe,device,bf16,micro):
        self.recipe,self.cfg,self.device,self.bf16,self.micro = recipe,recipe.score,device,bf16,micro
        self.study = sd.Study(store)
        self.train,self.valid = (sd.Windows(self.study,self.cfg.frames,recipe.seed,k) for k in ("train","valid"))
        self.panel = list(self.valid.choose(0,self.cfg.panel))
        self.net = ScoreModel(recipe.acoustic).to(device)
        self.average = deepcopy(self.net).requires_grad_(False).eval()
        self.models = dict(score=self.net,average=self.average)
        self.optimizers = dict(score=torch.optim.AdamW(self.net.parameters(),lr=self.cfg.lr,
                                                       betas=(.9,.98),weight_decay=.01,foreach=False))
        self.scale = torch.as_tensor(ja.SCALE,dtype=torch.float32,device=device)
        self.info = dict(network=parameters(self.net),pitch=parameters(self.net.pitch),flow=parameters(self.net.flow),
                         validation_windows=len(self.panel),training_onsets=self.study.matched,
                         training_groups={"/".join(k):len(v) for k,v in self.train.cases.items()},
                         validation_groups={"/".join(k):len(v) for k,v in self.valid.cases.items()})

    def step(self,i):
        self.net.train()
        opt = self.optimizers["score"]
        rate = self.cfg.rate(i)
        opt.param_groups[0]["lr"] = rate
        opt.zero_grad(set_to_none=True)
        selected = list(self.train.choose(i,self.cfg.batch))
        total = defaultdict(float)
        n = self.cfg.batch//self.micro
        for start in range(0,self.cfg.batch,self.micro):
            b = self.train.batch(selected[start:start+self.micro],self.device)
            g = generator(self.device,self.recipe.seed,i,start)
            metrics = loss(self.net,b,self.scale,g,self.bf16)
            (metrics["loss"]/n).backward()
            for key,v in metrics.items():
                total[key] = total[key]+v.detach()/n
        total["grad"] = torch.nn.utils.clip_grad_norm_(self.net.parameters(),3.,error_if_nonfinite=True)
        opt.step()
        ema(self.average,self.net,i)
        return dict(total,lr=rate)

    @torch.inference_mode()
    def validate(self):
        values = defaultdict(list)
        for j in range(0,len(self.panel),4):
            items = self.panel[j:j+4]
            metrics = evaluate(self.average,self.valid.batch(items,self.device),self.scale)
            rows = torch.stack(list(metrics.values()),-1).cpu().tolist()
            for item,row in zip(items,rows):
                name = sd.identity(self.study.store.rows[item.index])
                values[item.kind,name].append(dict(zip(metrics,row)))
        domains,summary = defaultdict(list),{}
        for (kind,voice),rows in values.items():
            one = {k:float(np.mean([row[k] for row in rows])) for k in rows[0]}
            frames = one.pop("pitch_frames")
            abs_cents,baseline = one.pop("pitch_abs"),one.pop("written_abs")
            score = one["error"]
            if kind=="score":
                if frames<=0:
                    raise ValueError("No active pitch frames on the validation panel")
                one.update(pitch_mae_cents=abs_cents/frames,rule_mae_cents=baseline/frames,
                           pitch_frames=round(frames*len(rows)))
                score += .4*abs_cents/(100.*frames)
            elif kind=="aux":
                one = {k:one[k] for k in ("error","base","shape_db")}
            domains[kind].append(score)
            summary[kind+"/"+voice] = one
        scores = {k:float(np.mean(v)) for k,v in domains.items()}
        weight = dict(score=.7,aligned=.15,aux=.15)
        score = sum(weight[k]*s for k,s in scores.items())/sum(weight[k] for k in scores)
        return dict(score=score,by_task=scores,families=summary)

    def inference(self):
        s = self.study
        return dict(weights=self.average.state_dict(),curve=torch.tensor(s.field.curve),
                    table=torch.tensor(s.table),timing=torch.tensor(s.clock.weights),
                    medians=torch.tensor(s.clock.medians))
