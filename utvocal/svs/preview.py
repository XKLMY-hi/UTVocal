"""Per-request preview controls. A rendered plan is never modified here."""
from copy import copy
from dataclasses import replace


def propose(engine, score, *, vibrato_scale=1., pitch_style=None, breath_path=None):
    """Scale sustained pitch before computing its motion driver, once per preview.

    Keep the selected model, pitch center, transitions and any imported attack.
    The shallow copies share weights but cannot modify another request's settings.
    """
    if type(vibrato_scale) not in (int, float) or not 0. <= vibrato_scale <= 1.:
        raise ValueError("Expected a finite vibrato scale between zero and one")
    if vibrato_scale == 1.:
        return engine.preview(score, pitch_style=pitch_style, breath_path=breath_path)
    if engine.performance is None:
        raise ValueError("Vibrato scaling needs an SVS performance model")

    voice = copy(engine)
    voice.performance = copy(engine.performance)
    amounts = engine.performance.amounts
    voice.performance.amounts = replace(amounts, sustain=amounts.sustain * vibrato_scale)
    if pitch_style is not None and pitch_style.detail != "attack":
        # A personal style can take over the long notes. Scale that alternative
        # too, leaving its attack and the original profile file untouched.
        p = pitch_style.profile
        depth = p.depth * vibrato_scale
        style = replace(p, depth=depth, rate=p.rate if depth else 0.)
        pitch_style = replace(pitch_style, profile=style)
    plan = voice.preview(score, pitch_style=pitch_style, breath_path=breath_path)
    return dict(plan, vibrato_scale=vibrato_scale)
