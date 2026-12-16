"""Select validated EMA parameters and produce a standalone, sample-free pair."""
from dataclasses import asdict,dataclass
import json
from pathlib import Path

import torch

from ..articulation import Timing
from ..joint import acoustics as ja, tract as tr
from ..provenance import sha256
from . import accent, balance, config, diction, expressive, interpretation as ip, nuance
from . import ending, response, storage, syllables, training
from .score_model import ScoreModel
from .wave import Generator


MANIFEST = "model.json"
FIELD = "field.json"
WEIGHTS = "networks.pt"
STAGES = ("wave","score")
EXPRESSIVE = "utvocal.svs.inference.v2"
SUNG = "utvocal.svs.inference.v3"
ARTICULATED = "utvocal.svs.inference.v4"
CONNECTED = "utvocal.svs.inference.v5"
MODULATED = "utvocal.svs.inference.v6"
CALIBRATED = "utvocal.svs.inference.v7"
RESOLVED = "utvocal.svs.inference.v8"
FORMATS = (training.EXPORT,EXPRESSIVE,SUNG,ARTICULATED,CONNECTED,MODULATED,CALIBRATED,RESOLVED)


def read_best(folder,stage):
    path = Path(folder)/"resume.pt"
    state = training.read_state(path)
    training.verify_checkpoint(state)
    proof = state["proof"]
    if (proof["stage"]!=stage or proof["code"]!=training.fingerprint(stage)
            or not state["best"]):
        raise ValueError("Export a validated checkpoint from the same training code")
    identity = {k:proof[k] for k in ("recipe","data","source","partition")}
    if proof["recipe"]["name"]!="fixture":
        lock = json.loads((training.ROOT/"recipes"/"svs_sources.json").read_text(encoding="utf8"))
        if proof["source"]!=lock["identities"] or proof["partition"]!=storage.digest(lock):
            raise ValueError("Unknown source partition")
    chosen = state["best"]
    info = dict(trained=state["step"],selected=chosen["step"],validation=chosen["score"],
                code=storage.digest(proof["code"]))
    return identity,info,chosen["inference"]


@dataclass(frozen=True)
class Pair:
    generator: Generator
    frontend: ScoreModel
    field: tr.Field
    clock: Timing
    table: object
    metadata: dict
    performance: object = None
    amounts: ip.Amounts | None = None
    breath: object = None
    accent: object = None
    attacks: object = None
    motion: object = None
    ending: object = None


def checked(state,field,meta):
    recipe = config.Recipe.parse(meta["recipe"])
    extended = "performance" in meta
    modern = ("accent" in meta or "expression_law" in meta or "cadence" in meta)
    expected_format = SUNG if modern else EXPRESSIVE if extended else training.EXPORT
    expected = {"wave","score","table","timing","medians"}
    if extended:
        expected.add("performance")
    if "diction" in meta:
        expected.add("diction")
        expected_format = ARTICULATED
    if "syllables" in meta:
        if "diction" not in meta or meta["syllables"] not in syllables.MODES[1:]:
            raise ValueError("A syllable transition requires a trained consonant network")
        expected_format = CONNECTED
    if "nuance" in meta:
        if not extended:
            raise ValueError("The modulation driver requires the automatic performance preview")
        expected.add("nuance")
        expected_format = MODULATED
    if "response" in meta:
        if "nuance" not in meta:
            raise ValueError("The calibrated time response requires a modulation flow")
        expected.add("response")
        expected_format = CALIBRATED
    if "ending" in meta:
        expected.add("ending")
        expected_format = RESOLVED
    if (set(state)!=expected or meta["format"]!=expected_format or ("accent" in meta and not extended)
            or meta.get("band_balance","none") not in balance.MODES
            or ("cadence" in meta and (not extended or meta["cadence"] not in ip.CADENCES[1:]))
            or ("expression_law" in meta and meta["expression_law"]!="balanced")):
        raise ValueError("Unexpected parameter groups")
    performance = amounts = breath = None
    if extended:
        spec = meta["performance"]
        if any(spec[k]!=meta[k] for k in ("data","partition")):
            raise ValueError("Performance corpus changed")
        performance = ip.checked(spec["structure"],state["performance"])
        amounts = ip.Amounts(**spec["amounts"])
        if "breathing" in spec:
            breath = ip.breath_model(spec["breathing"])
    with torch.random.fork_rng(devices=[]):
        factory = expressive.ExpressiveGenerator if "expression_law" in meta else Generator
        wave = factory(recipe.generator)
        score = ScoreModel(recipe.acoustic)
    for key,model in (("wave",wave),("score",score)):
        chosen = meta["selection"][key]
        schedule = getattr(recipe,key)
        if (not 1<=chosen["selected"]<=chosen["trained"]<=schedule.steps
                or chosen["selected"]%schedule.validate and chosen["selected"]!=schedule.steps):
            raise ValueError("Only validated parameters may enter a rendering bundle")
        for tensor in state[key].values():
            if not torch.isfinite(tensor).all():
                raise ValueError("Nonfinite "+key+" tensor")
        model.load_state_dict(state[key],strict=True)
        model.eval().requires_grad_(False)
    clock_cls = syllables.Clock if meta.get("syllables") in ("timing","compact") else Timing
    clock = clock_cls(state["timing"].numpy(),state["medians"].numpy())
    stress = None
    if "accent" in meta:
        if amounts.dynamics:
            raise ValueError("Select one source of predicted intensity")
        stress = accent.checked(meta["accent"],meta,clock)
    attacks = diction.checked(meta["diction"],state["diction"],meta) if "diction" in meta else None
    motion = nuance.checked(meta["nuance"],state["nuance"],meta) if "nuance" in meta else None
    if "response" in meta:
        correction = response.checked(meta["response"],state["response"],meta)
        motion = response.Calibrated(motion,correction).eval()
    release = ending.checked(meta["ending"],state["ending"],meta) if "ending" in meta else None
    return Pair(wave,score,field,clock,ja.table_check(state["table"].numpy()),meta,
                performance,amounts,breath,stress,attacks,motion,release)


def export(wave,score,out,*,performance=None,amounts=None,breath=None,band_balance="none",
           accent_model=None,accent_amount=None,expression_law="original",cadence="original",
           diction_model=None,diction_amount=None,syllable_mode="standard",
           nuance_model=None,nuance_amount=None,nuance_gain=None,nuance_steps=None,response_model=None,
           ending_model=None,ending_level=None,ending_tilt=None):
    out = Path(out)
    if any(out.resolve().is_relative_to(Path(p).resolve()) for p in
           (wave,score,performance,diction_model,nuance_model,response_model,ending_model) if p is not None):
        raise ValueError("Use a separate export folder")
    shared,a,vocoder = read_best(wave,"wave")
    other,b,acoustic = read_best(score,"score")
    if shared!=other:
        raise ValueError("The two stages must use the same recipe and corpus")
    meta = dict(shared,format=training.EXPORT,selection=dict(wave=a,score=b))
    if band_balance!="none":
        meta["band_balance"] = band_balance
    field = tr.Field(acoustic["curve"].numpy())
    state = dict(wave=vocoder["weights"],score=acoustic["weights"],
                 **{k:acoustic[k] for k in ("timing","medians","table")})
    if performance is not None:
        net,info = ip.selected(performance)
        meta["format"] = EXPRESSIVE
        meta["performance"] = dict(info,amounts=asdict(amounts or ip.Amounts()))
        state["performance"] = net.state_dict()
        if breath is not None:
            meta["performance"]["breathing"] = ip.read_breath(breath)
    elif amounts is not None or breath is not None:
        raise ValueError("Supply the performance model when exporting phrasing controls")
    if accent_model is not None:
        if performance is None:
            raise ValueError("Supply the performance model when exporting accent controls")
        meta["format"] = SUNG
        meta["accent"] = accent.selected(accent_model,1. if accent_amount is None else accent_amount)
    elif accent_amount is not None:
        raise ValueError("An accent amount requires a validated model")
    if expression_law!="original":
        meta.update(format=SUNG,expression_law=expression_law)
    if cadence!="original":
        meta.update(format=SUNG,cadence=cadence)
    if diction_model is not None:
        weight = 1. if diction_amount is None else diction_amount
        state["diction"],meta["diction"] = diction.selected(diction_model,weight)
        meta["format"] = ARTICULATED
    elif diction_amount is not None:
        raise ValueError("A predicted consonant gain requires a diction model")
    if syllable_mode!="standard":
        meta.update(format=CONNECTED,syllables=syllable_mode)
    if nuance_model is not None:
        state["nuance"],meta["nuance"] = nuance.selected(
            nuance_model,1. if nuance_amount is None else nuance_amount,
            "joint" if nuance_gain is None else nuance_gain,5 if nuance_steps is None else nuance_steps)
        meta["format"] = MODULATED
    elif any(v is not None for v in (nuance_amount,nuance_gain,nuance_steps)):
        raise ValueError("Supply the validated modulation model for its controls")
    if response_model is not None:
        state["response"],meta["response"] = response.selected(response_model)
        meta["format"] = CALIBRATED
    if ending_model is not None:
        state["ending"],meta["ending"] = ending.selected(ending_model,
            1. if ending_level is None else ending_level,1. if ending_tilt is None else ending_tilt)
        meta["format"] = RESOLVED
    elif ending_level is not None or ending_tilt is not None:
        raise ValueError("Provide a trained release model to adjust the phrase ending")
    checked(state,field,meta)
    out.mkdir(parents=True,exist_ok=False)
    # Keep the field stable over checkpoints trained from the same data so a
    # user's small private profile only needs to be computed once.
    field.save(out/FIELD,dict(partition=shared["partition"]))
    training.atomic(out/WEIGHTS,dict(format=meta["format"],id=storage.digest(meta),state=state),binary=True)
    meta["sha256"] = {k:sha256(out/k) for k in (FIELD,WEIGHTS)}
    training.atomic(out/MANIFEST,meta)
    return meta


def read(folder):
    path = Path(folder).resolve(strict=True)
    meta = json.loads((path/MANIFEST).read_text(encoding="utf8"))
    if (meta.get("format") not in FORMATS
            or any((path/k).resolve(strict=True)!=path/k for k in (FIELD,WEIGHTS,MANIFEST))
            or meta["sha256"]!={k:sha256(path/k) for k in (FIELD,WEIGHTS)}):
        raise ValueError("Changed or unrecognized standalone model")
    state = torch.load(path/WEIGHTS,weights_only=True,map_location="cpu")
    field,source = tr.Field.load(path/FIELD)
    if (state.get("format")!=meta["format"] or source!=dict(partition=meta["partition"])
            or state["id"]!=storage.digest({k:v for k,v in meta.items() if k!="sha256"})):
        raise ValueError("Mismatched front end, waveform network or field")
    return checked(state["state"],field,meta)
