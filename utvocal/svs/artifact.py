"""Select validated EMA parameters and produce a standalone, sample-free pair."""
from dataclasses import dataclass
import json
from pathlib import Path

import torch

from ..articulation import Timing
from ..joint import acoustics as ja, tract as tr
from ..provenance import sha256
from . import config, storage, training
from .score_model import ScoreModel
from .wave import Generator


MANIFEST = "model.json"
FIELD = "field.json"
WEIGHTS = "networks.pt"
STAGES = ("wave","score")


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


def checked(state,field,meta):
    recipe = config.Recipe.parse(meta["recipe"])
    if set(state)!={"wave","score","table","timing","medians"}:
        raise ValueError("Unexpected parameter groups")
    with torch.random.fork_rng(devices=[]):
        wave = Generator(recipe.generator)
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
    return Pair(wave,score,field,Timing(state["timing"].numpy(),state["medians"].numpy()),
                ja.table_check(state["table"].numpy()),meta)


def export(wave,score,out):
    out = Path(out)
    if any(out.resolve().is_relative_to(Path(p).resolve()) for p in (wave,score)):
        raise ValueError("Use a separate export folder")
    shared,a,vocoder = read_best(wave,"wave")
    other,b,acoustic = read_best(score,"score")
    if shared!=other:
        raise ValueError("The two stages must use the same recipe and corpus")
    meta = dict(shared,format=training.EXPORT,selection=dict(wave=a,score=b))
    field = tr.Field(acoustic["curve"].numpy())
    state = dict(wave=vocoder["weights"],score=acoustic["weights"],
                 **{k:acoustic[k] for k in ("timing","medians","table")})
    checked(state,field,meta)
    out.mkdir(parents=True,exist_ok=False)
    # Keep the field stable over checkpoints trained from the same data so a
    # user's small private profile only needs to be computed once.
    field.save(out/FIELD,dict(partition=shared["partition"]))
    training.atomic(out/WEIGHTS,dict(format=training.EXPORT,id=storage.digest(meta),state=state),binary=True)
    meta["sha256"] = {k:sha256(out/k) for k in (FIELD,WEIGHTS)}
    training.atomic(out/MANIFEST,meta)
    return meta


def read(folder):
    path = Path(folder).resolve(strict=True)
    meta = json.loads((path/MANIFEST).read_text(encoding="utf8"))
    if (meta.get("format")!=training.EXPORT
            or any((path/k).resolve(strict=True)!=path/k for k in (FIELD,WEIGHTS,MANIFEST))
            or meta["sha256"]!={k:sha256(path/k) for k in (FIELD,WEIGHTS)}):
        raise ValueError("Changed or unrecognized standalone model")
    state = torch.load(path/WEIGHTS,weights_only=True,map_location="cpu")
    field,source = tr.Field.load(path/FIELD)
    if (state.get("format")!=training.EXPORT or source!=dict(partition=meta["partition"])
            or state["id"]!=storage.digest({k:v for k,v in meta.items() if k!="sha256"})):
        raise ValueError("Mismatched front end, waveform network or field")
    return checked(state["state"],field,meta)
