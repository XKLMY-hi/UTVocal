"""Optional temporal correction for recorded V2.1 units, after time warping."""
import torch

from .. import analysis_v2 as ac, v2
from . import deblur


class Recovered(v2.Carrier):
    def __init__(self):
        super().__init__(anchored=True)

    @staticmethod
    def enhanced(p):
        # Interpolated neighboring frames can have different peak locations.
        # Preserve their original common offset, including at phoneme boundaries.
        peak = p[...,ac.ENV].amax(-1,keepdim=True)
        normalized = p.clone()
        normalized[...,ac.ENV] -= peak
        revised = deblur.correct(normalized,2.,4.)
        delta = revised[...,ac.ENV]-normalized[...,ac.ENV]
        result = p.clone()
        result[...,ac.ENV] = torch.maximum(p[...,ac.ENV]+delta,p[...,ac.ENV].new_full((),-ac.LOG_SPAN/5))
        return result

    def forward(self,p,target,quadrature=None,*,gesture=None):
        return super().forward(self.enhanced(p),target,quadrature,gesture=gesture)


def enable(codec):
    from ..runtime_v2 import V2Codec
    if (not isinstance(codec,V2Codec) or codec.analysis!=ac.REFINED or codec.mode!="auto"
            or type(codec.model.carrier) is not v2.Carrier or not codec.model.carrier.anchored):
        raise ValueError("Use the ordinary pitched V2.1 decoder for recorded envelope recovery")
    new = Recovered()
    new.load_state_dict(codec.model.carrier.state_dict())
    codec.model.carrier = new.to(codec.device).eval()
