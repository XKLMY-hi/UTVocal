"""Optional spectrum response for the effort curve on a Japanese score."""
from dataclasses import dataclass, replace

import numpy as np

from .. import articulation, expression
from ..provenance import sha256
from ..score import score_key
from . import effort, phrasing, render


PROFILE = "utvocal.joint.effort.curve.v1"


@dataclass(frozen=True)
class Response:
    model: effort.Model
    bands: bool
    fingerprint: str

    @classmethod
    def load(cls,path):
        m = effort.Model.load(path)
        doc = m.proof
        if (doc.get("kind")!=PROFILE or type(doc.get("bands"))!=bool
                or not isinstance(doc.get("calibration"),str) or len(doc["calibration"])!=64):
            raise ValueError("Use a calibrated score effort model")
        return cls(m,doc["bands"],sha256(path))

    def apply(self,prediction,score,state,timing,curves):
        if curves is None:
            return prediction
        if (not isinstance(curves,expression.Expression) or curves.score_sha256!=prediction.score_sha256
                or curves.score_sha256!=score_key(score) or curves.lead!=prediction.plan.lead
                or curves.samples!=prediction.plan.samples+prediction.plan.lead):
            raise ValueError("Effort and acoustic timelines differ")
        z = curves.values[:,expression.EFFORT]
        if not z.any():
            return prediction
        items = articulation.from_score(score)
        marks = timing.predict(items)
        lengths = render.lengths(items,{} if state is None else state)
        script = phrasing.timeline(items,marks,score.samples,lengths,lead=prediction.plan.lead)
        if not np.array_equal(script.on,prediction.plan.on):
            raise ValueError("Unexpected difference in the breath and note timeline")
        x = self.model.apply(prediction.controls,script,z,bands=self.bands)
        return replace(prediction,controls=x)
