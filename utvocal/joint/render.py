"""Prepared joint voice. Rendering consumes the score, a small code and pitch.

The voicebank is not accessed at render time. Breath suggestions are inert
until explicitly enabled for the corresponding connected note.
"""
import numpy as np

from .. import acoustic as am, performance as perf, score_commands
from ..articulation import from_score
from ..provenance import sha256
from . import acoustics as ja, anchor, phrasing, recenter
from .profile import Profile


MODES = ("none", "soft", "center", "mean50", "mean75", "mean100")


def suggestions(score, timing, path):
    items = from_score(score)
    marks = timing.predict(items)
    model, _ = phrasing.Model.load(path)
    eligible = phrasing.mask(items)
    amounts = model.predict(items, marks, flags=eligible)
    probability = model.probability(items)
    return dict(model=sha256(path), notes=[
        dict(index=i, start=m.start, probability=float(probability[i]), enabled=False,
             suggested=bool(amounts[i] and probability[i] >= model.threshold),
             samples=int(amounts[i])) for i, m in enumerate(items)])


def lengths(items, state):
    if "breaths" not in state:
        return np.zeros(len(items), dtype=np.int64)
    doc = state["breaths"]
    if (not isinstance(doc, dict) or not isinstance(doc.get("notes"), list)
            or len(doc["notes"]) != len(items)):
        raise ValueError("Expect a breath setting for each written note")
    result = []
    for i, (m, row) in enumerate(zip(items, doc["notes"], strict=True)):
        if (not isinstance(row, dict) or type(row.get("index")) is not int or row["index"] != i
                or type(row.get("start")) is not int or row["start"] != m.start
                or type(row.get("enabled")) is not bool or type(row.get("samples")) is not int
                or not 0 <= row["samples"] <= 2**31-1 or row["enabled"] and not row["samples"]):
            raise ValueError(f"Invalid breath flag for note {i}")
        result.append(row["samples"] if row["enabled"] else 0)
    return np.asarray(result, dtype=np.int64)


def apply(controls, script, bank, method):
    if method not in MODES:
        raise ValueError("Unknown correction for sustained vowels")
    if method == "none":
        return controls
    if method in ("soft", "center"):
        return anchor.blend(controls, script, bank, .5 if method == "soft" else 1.)
    return recenter.adjust(controls, script, bank, int(method[4:])/100.)


class Engine(ja.ScoreVoice):
    """Prepare a single profile, with explicit clock matching for manual edits."""

    def __init__(self, model, field, timing, tuner, profile=None, correction=None, *, device="cpu"):
        super().__init__(model, field, timing, tuner, device=device)
        if (self.proof.get("timing") != sha256(timing) or self.proof.get("tuner") != sha256(tuner)
                or self.prior.model.mode != "guided"):
            raise ValueError("Use a refined guided model with its original timing and tuner")
        self.anchor = "none" if correction is None else correction
        if self.anchor not in MODES:
            raise ValueError("Unknown vowel correction")
        self.profile = Profile.load(profile) if profile is not None else None
        self.bank = self.profile.bank(self) if self.profile else self.prior.projection.bank()

    def preview(self, score, breath_path=None):
        doc = score_commands.settings(score, self.timing, self.tuner, self.proof["timing"], self.proof["tuner"])
        if breath_path is not None:
            doc["breaths"] = suggestions(score, self.timing, breath_path)
        return doc

    def prepare(self, score, state=None):
        if state is None:
            state = self.preview(score)
        notes, marks, lead, key, curve = score_commands.landmarks(self, score, state)
        plan = am.design(notes, marks, score.samples, lead=lead, pitch=curve)
        timeline = phrasing.timeline(notes, marks, score.samples, lengths(notes, state), lead=lead)
        controls = self.prior.predict(timeline, self.bank, plan=plan)
        y = apply(controls, timeline, self.bank, self.anchor)
        spans, nuclei = perf.segments(notes, marks)
        return perf.Prediction(key, plan, y, spans, nuclei)
