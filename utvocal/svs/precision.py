"""Selective autocasting and all-or-nothing gradient updates for adversarial training."""
import math

import numpy as np
import torch


MODES = ("auto","fp32","bf16","fp16")


def adam(network,device,lr,betas):
    # Fused AdamW on the GPU avoids dispatching many operations per parameter.
    # Keep the serial CPU reference for small models and exact replay tests.
    options = {"fused":True} if device.type=="cuda" else {"foreach":False}
    return torch.optim.AdamW(network.parameters(),lr=lr,betas=betas,weight_decay=.01,**options)


def generator(device,seed,step,part):
    value = int(np.random.SeedSequence([seed,step,part,817]).generate_state(1)[0])
    return torch.Generator(device=device).manual_seed(value)


@torch.no_grad()
def ema(target,source,step):
    rate = min(.999,(1+step)/(10+step))
    torch._foreach_lerp_(list(target.parameters()),list(source.parameters()),1.-rate)


def parameters(network):
    return sum(p.numel() for p in network.parameters())


def context(device,precision):
    if precision not in MODES[1:]:
        raise ValueError("Resolve hardware precision before entering the model")
    return torch.autocast(device_type=device.type,enabled=precision!="fp32",
                          dtype=torch.float16 if precision=="fp16" else torch.bfloat16)


class Retry(FloatingPointError):
    """No optimizer has moved. Replay this exact batch with a lower scale."""


def scaler(precision,device):
    return torch.amp.GradScaler(device.type,enabled=precision=="fp16",
                                init_scale=1024.,growth_interval=1000)


def finish(scaler,updates):
    """Unscale both optimizers first so a critic cannot move without its generator."""
    for _,_,opt,_ in updates:
        scaler.unscale_(opt)
    norms = {name:torch.nn.utils.clip_grad_norm_(model.parameters(),limit,error_if_nonfinite=False)
             for name,model,opt,limit in updates}
    if not torch.isfinite(torch.stack(list(norms.values()))).all():
        if not scaler.is_enabled():
            raise FloatingPointError("Nonfinite gradient norm")
        before = scaler.get_scale()
        # GradScaler has recorded every overflow in unscale_. Do not step
        # either optimizer or update the EMA until the entire batch is finite.
        scaler.update()
        after = scaler.get_scale()
        if math.isfinite(after) and 0.<after<before:
            raise Retry("Reduced FP16 gradient scale. Repeating the same step")
        raise FloatingPointError("Nonfinite FP16 gradient norm without recoverable overflow")
    for _,_,opt,_ in updates:
        scaler.step(opt)
    scaler.update()
    return norms
