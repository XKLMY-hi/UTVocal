"""Compare high-band pitch correction with reusing the original residual or skipping level calibration."""
import torch

from utvocal import upper_pitch as upper


def intervention(x):
    def render(codec,packet,p,r,target,q):
        model = codec.model
        h = torch.as_tensor(upper.analyze(x,packet.frames),device=p.device)[None]
        rng = torch.Generator(device=p.device).manual_seed(3702)
        noise = torch.randn((1,len(x)),generator=rng,device=p.device)
        sl,orig,tone,air,weight = upper.components(model,p,r,target,h,noise)
        blend,replace = r.clone(),r.clone()
        blend[...,sl] = orig*(1-weight).sqrt()+tone*weight.sqrt()
        replace[...,sl],_ = upper.combine(orig,tone,air,weight)
        calibrated = upper.retune(model,p,r,target,h,421)
        return {key:model.render(v,p,target,q) for key,v in
                (("blend",blend),("replace",replace),("calibrate",calibrated))}
    return render
