"""Train and validate a 48 kHz neural source-filter generator on whole-recording splits."""
from collections import defaultdict
from copy import deepcopy

import numpy as np
import torch

from .. import analysis_v2 as ac
from . import adversarial as adv, wave, precision
from .precision import ema,generator,parameters


PROB = dict(vocalset=.44,nit=.13,pjs=.13,reclist=.13,texture=.09,lux=.08,fixture=1.)


class Crops:
    def __init__(self,store,frames,seed,role):
        self.store,self.frames,self.seed,self.role = store,frames,seed,role
        groups = defaultdict(list)
        for i,r in enumerate(store.rows):
            if r["split"]==role and r["frames"]>=frames:
                groups[r["domain"],r["voice"]].append(i)
        if not groups:
            raise ValueError("No usable waveform targets")
        self.keys = sorted(groups)
        self.indices = {k:np.array(v) for k,v in groups.items()}
        self.cdf = {}
        for k,v in groups.items():
            weights = np.sqrt([store.rows[i]["frames"]-frames+1 for i in v])
            self.cdf[k] = np.cumsum(weights/weights.sum())
        weight = np.array([PROB[d]/sum(other==d for other,_ in self.keys) for d,_ in self.keys])
        self.prob = weight/weight.sum()

    def select(self,step,count):
        training = self.role=="train"
        if training!=(step>0) or count<=0:
            raise ValueError("Independent training and validation draws are required")
        rng = np.random.default_rng([self.seed,step,541])
        picks = (rng.choice(len(self.keys),size=count,p=self.prob) if training
                 else np.repeat(np.arange(len(self.keys)),count))
        for j in picks:
            k = self.keys[j]
            indices = self.indices[k]
            idx = int(indices[min(len(indices)-1,self.cdf[k].searchsorted(rng.random()))])
            row = self.store.rows[idx]
            for _ in range(5):
                start = row["start"]+int(rng.integers(row["frames"]-self.frames+1))
                # Do not let empty leading/trailing pauses dominate a crop.
                if np.mean(self.store.features[start:start+self.frames,ac.LEVEL]>-1.1)>=.2:
                    break
            yield idx,start,float(rng.uniform(-5.,1.)) if training else 0.

    def batch(self,items,device):
        xs,ps = [],[]
        for i,start,gain in items:
            row = self.store.rows[i]
            stop = start+self.frames
            if (row["split"]!=self.role or start<row["start"] or stop>row["start"]+row["frames"]
                    or not -5.<=gain<=1. or self.role!="train" and gain!=0):
                raise ValueError("Out-of-split waveform window")
            x = self.store.wave[start:stop].reshape(-1)
            p = self.store.features[start:stop].copy()
            if gain:
                x = x*(10.**(gain/20.))
                p[:,ac.LEVEL] += np.log(10.)*gain/100.
                p[:,ac.BANDS] += np.log(10.)*gain/100.
            xs.append(x)
            ps.append(p)
        return (torch.as_tensor(np.stack(xs),device=device),torch.as_tensor(np.stack(ps),device=device))


def augmentation(p,g):
    """Mild analysis mismatch in training, especially near noisy voiced transitions."""
    # Smooth the waveform-derived controls toward a finite-resolution score.
    smoothed = torch.nn.functional.avg_pool1d(p.transpose(1,2),5,stride=1,padding=2,
                                              count_include_pad=False).transpose(1,2)
    amount = torch.rand((len(p),1,1),device=p.device,generator=g).square()*.45
    out = torch.lerp(p,smoothed,amount)
    out[...,ac.PITCH:] = p[...,ac.PITCH:]
    # Don't hide the intended true silence or smooth a pause into a vowel.
    out[...,ac.LEVEL] = p[...,ac.LEVEL]
    return out


class WaveTask:
    def __init__(self,store,recipe,device,kind,micro):
        self.recipe,self.cfg,self.device,self.kind,self.micro = recipe,recipe.wave,device,kind,micro
        self.scaler = precision.scaler(kind,device)
        self.train = Crops(store,self.cfg.frames,recipe.seed,"train")
        self.valid = Crops(store,self.cfg.frames,recipe.seed,"valid")
        self.panel = list(self.valid.select(0,self.cfg.panel))
        self.net = wave.Generator(recipe.generator).to(device)
        self.critics = adv.Critics(recipe.critics).to(device)
        self.average = deepcopy(self.net).requires_grad_(False).eval()
        self.objective = adv.Spectral().to(device)
        self.models = dict(wave=self.net,critics=self.critics,average=self.average)
        self.optimizers = {k:precision.adam(model,device,self.cfg.lr,(.8,.99))
                           for k,model in (("wave",self.net),("critics",self.critics))}
        # Replaying the training graph is useful only for a complete CUDA
        # batch with constant sizes. Accumulation and the CPU keep eager mode.
        self.use_graph = (device.type=="cuda" and self.micro==self.cfg.batch
                          and torch.cuda.get_device_capability(device)[0]>=7)
        self.graph = None
        self.warm = 0
        self.info = dict(generator=parameters(self.net),discriminators=parameters(self.critics),
                         validation_windows=len(self.panel),cuda_graph=self.use_graph)

    def gradients(self,audio,p,noise,phase,stage,active,n):
        # Augmentation preserves the original pitch column exactly.
        fake = self.net(p,p[...,ac.PITCH:ac.PITCH+1],noise,phase,kind=self.kind)
        metrics = self.objective(fake,audio)
        loss = metrics["spectral"]
        if active:
            # Both networks see the same generator snapshot throughout an
            # effective batch. Critic gradients accumulate only on detached audio.
            self.critics.requires_grad_(True)
            d,ref = self.critics.objective(audio,fake,kind=self.kind,save_reference=True)
            self.scaler.scale(d/n).backward()
            self.critics.requires_grad_(False)
            match = self.critics.match(audio,fake,kind=self.kind,reference=ref)
            del ref
            loss = loss+stage*(.08*match["adversarial"]+.25*match["features"])
            metrics.update(match,critic=d.detach())
        self.scaler.scale(loss/n).backward()
        return {k:v.detach()/n for k,v in dict(metrics,loss=loss).items()}

    def replay(self,args):
        """Capture only forward and backward. Keep draws, LR, clipping, scaler
        decisions, the two optimizers and EMA outside the fixed graph.
        """
        if self.graph is None:
            self.graph = torch.cuda.CUDAGraph()
            self.static = args
            # With grads set to None at capture, replay overwrites the same
            # buffers. Never zero them by detaching those buffers afterwards.
            with torch.cuda.graph(self.graph):
                self.result = self.gradients(*self.static,True,1)
        else:
            for buffer,src in zip(self.static,args,strict=True):
                buffer.copy_(src)
        self.graph.replay()
        return self.result

    def step(self,i):
        self.net.train()
        self.critics.train()
        opt,crit = self.optimizers.values()
        rate = self.cfg.rate(i)
        active = i>=self.recipe.critic_start
        stage = min(1.,max(0.,(i-self.recipe.critic_start+1)/self.recipe.critic_ramp))
        capture = active and self.use_graph and self.warm>=4
        if self.graph is not None and not capture:
            raise ValueError("Do not roll a captured batch back to an earlier training phase")
        for optimizer in (opt,crit):
            optimizer.param_groups[0]["lr"] = rate
            if self.graph is None:
                optimizer.zero_grad(set_to_none=True)
        selected = list(self.train.select(i,self.cfg.batch))
        total = defaultdict(float)
        n = self.cfg.batch//self.micro
        for start in range(0,self.cfg.batch,self.micro):
            audio,p = self.train.batch(selected[start:start+self.micro],self.device)
            g = generator(self.device,self.recipe.seed,i,start)
            control = augmentation(p,g)
            args = (audio,control,*wave.random_sources(p,g,training=True))
            if capture:
                # The ramp must keep changing after capture. A Python float
                # here would silently freeze the adversarial contribution.
                metrics = self.replay((*args,torch.tensor(stage,device=self.device)))
            else:
                metrics = self.gradients(*args,stage,active,n)
            for k,v in metrics.items():
                total[k] = total[k]+v
        updates = [("generator_grad",self.net,opt,5.)]
        if active:
            updates.append(("critic_grad",self.critics,crit,5.))
        total.update(precision.finish(self.scaler,updates))
        ema(self.average,self.net,i)
        if active:
            self.warm += 1
        return dict(total,lr=rate,adversarial_fraction=stage)

    @torch.inference_mode()
    def validate(self):
        # Evaluate a single window per forward. Seeds, weighting and windows
        # remain identical if training microbatch size or device changes.
        values = defaultdict(list)
        for j,item in enumerate(self.panel):
            audio,p = self.valid.batch([item],self.device)
            g = generator(self.device,self.recipe.seed,0,j)
            pred = self.average(p,p[...,ac.PITCH:ac.PITCH+1],*wave.random_sources(p,g,training=False))
            metrics = self.objective(pred,audio)
            metrics.update(peak=pred.abs().max(),over=(pred.abs()>1).float().mean(),
                           rms=pred.square().mean().sqrt(),reference=audio.square().mean().sqrt())
            r = self.valid.store.rows[item[0]]
            values[r["domain"],r["voice"]].append(metrics)
        summary = {}
        domains = defaultdict(list)
        for (domain,voice),rows in values.items():
            one = {k:float(torch.stack([row[k] for row in rows]).mean()) for k in rows[0]}
            one["peak"] = max(float(row["peak"]) for row in rows)
            summary[domain+"/"+voice] = one
            domains[domain].append(one["spectral"])
        scores = {k:float(np.mean(v)) for k,v in domains.items()}
        return dict(score=float(np.mean(list(scores.values()))),by_domain=scores,families=summary,
                    peak=max(v["peak"] for v in summary.values()))

    def inference(self):
        return dict(weights=self.average.state_dict())
