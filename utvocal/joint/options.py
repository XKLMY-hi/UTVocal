"""Opt-in calibration and pitch models for the existing score commands."""

from dataclasses import dataclass
from pathlib import Path

from ..provenance import sha256


def register(commands):
    commands["joint-profile"].add_argument(
        "--atlas", type=Path, help="Test spectral scaling on reference vowels before importing the voice")
    plan = commands["score-plan"]
    plan.add_argument("--intonation", type=Path, help="Use a joint transition model to replace the default preview")
    plan.add_argument("--connection-style", type=float, help="Interpolate two pitch styles from 0 to 1 (default 0.5)")


@dataclass(frozen=True)
class Transitions:
    model: object
    fingerprint: str
    amount: float

    @classmethod
    def load(cls, path, default_sha, amount=None):
        from . import intonation
        predictor = intonation.Model.load(path)
        recipe = predictor.proof.get("recipe")
        if not isinstance(recipe, dict) or recipe.get("baseline") != default_sha:
            raise ValueError("Use an intonation model verified against this score tuner")
        return cls(predictor, sha256(path), intonation.coefficient(.5 if amount is None else amount))

    def predict(self, units, samples, lead):
        return self.model.predict(units, samples, lead, style=self.amount)

    def preview(self, score, timing, timing_sha, default_sha):
        from ..score_commands import settings
        doc = settings(score, timing, self, timing_sha, default_sha)
        doc["intonation"] = dict(model=self.fingerprint, connection_style=self.amount)
        return doc


def import_profile(a):
    from .. import bank_timbre, loose, voicebank
    from . import scaling, tract
    if a.destination.resolve().is_relative_to(a.bank.resolve()):
        raise ValueError("Keep profiles outside the voicebank")
    layers = a.register_suffix if a.register_suffix is not None else [a.suffix]
    if not layers or len(set(layers)) != len(layers):
        raise ValueError("Use distinct layers of the same singer and style")
    report = loose.read(a.bank, a.sample_index) if a.sample_index else voicebank.scan(a.bank, a.encoding)
    entries, notes = [], []
    for layer in layers:
        found, skipped = bank_timbre.collect(a.bank, report, note=a.note, suffix=layer, vowels=a.vowels)
        entries.extend(found)
        notes.append(dict(layer=a.note or layer, found="".join(r.vowel for r in found), skipped=skipped))
    if not entries:
        raise ValueError(f"No stable pitched vowels: {notes}")
    estimator = scaling.Estimator(tract.Field.load(a.field)[0], scaling.Atlas.load(a.atlas))
    voice, decision = estimator.choose(entries, sha256(a.field))
    voice.save(a.destination)
    print("Private profile", voice.coverage, "scaled" if decision["scaled"] else "standard", notes)


def run(a):
    """Return true if an extended preparation option consumed this command."""
    if a.action == "joint-profile" and a.atlas:
        if a.destination.suffix.lower() != ".json":
            raise ValueError("Write private profiles as JSON")
        import_profile(a)
        return True
    if a.action == "score-plan":
        if not a.intonation:
            if a.connection_style is not None:
                raise ValueError("--connection-style requires --intonation")
            return False
        from .. import articulation, score_commands
        from ..score import read_ust
        if a.destination.suffix.lower() != ".json":
            raise ValueError("Write pitch curves as JSON")
        s = read_ust(a.score, a.ust_encoding)
        default = sha256(a.tuner)
        model = Transitions.load(a.intonation, default, a.connection_style)
        timing = articulation.Timing.load(a.timing)
        state = model.preview(s, timing, sha256(a.timing), default)
        if a.breath_model:
            from .render import suggestions
            state["breaths"] = suggestions(s, timing, a.breath_model)
        score_commands.save_report(a.destination, state)
        print(len(state["cents_from_A4"]), "pitch frames, connection style", model.amount)
        return True
    return False
