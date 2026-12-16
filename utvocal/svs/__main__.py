"""Train and check the two SVS stages, export a pair, or render a Japanese UST."""
import argparse
import json
from pathlib import Path

import torch

from .. import expression, score_commands
from ..__main__ import export_wave,peak_dbfs
from ..joint import options,onset_import,render
from ..score import read_ust
from . import artifact,balance,checks,fixture,interpretation,nuance,precision,syllables,training
from .runtime import Engine
from .preview import propose


def device(p,*,training=False):
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    if training:
        p.add_argument("--precision",choices=precision.MODES,default="fp32")
    else:
        p.add_argument("--threads",type=int,default=1)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action",required=True)
    f = sub.add_parser("fixture",help="Generate a local procedural test corpus")
    f.add_argument("--out",type=Path,required=True)
    pre = sub.add_parser("preflight",help="Report hardware and optionally verify a real corpus")
    device(pre,training=True)
    pre.add_argument("--location",type=Path,default=Path.cwd())
    pre.add_argument("--data",type=Path)
    rep = sub.add_parser("rehearse",help="Bounded train-resume-export-render check, never the long schedule")
    device(rep,training=True)
    rep.add_argument("--data",type=Path,help="Without this, use only procedural exercise signals")
    rep.add_argument("--out",type=Path,required=True)
    rep.add_argument("--full-size",action="store_true",help="Use both full architectures and batches")
    rep.add_argument("--threads",type=int,default=1)
    rep.add_argument("--micro",type=int)
    rep.add_argument("--rounds",type=int,default=7)
    train = sub.add_parser("train",help="Run one stage with the named recipe and an optional absolute stop")
    training.add_args(train)
    save = sub.add_parser("export",help="Export the best paired validated EMA snapshots")
    for name in ("wave","score","out"):
        save.add_argument("--"+name,type=Path,required=True)
    save.add_argument("--performance",type=Path,help="Validated score-only performance stage")
    save.add_argument("--breath-model",type=Path,help="Validated editable breathing proposals")
    save.add_argument("--accent-model",type=Path,help="Validated score-only syllable intensity predictor")
    save.add_argument("--accent-amount",type=float,help="Fraction of predicted gain to apply in (0,1]")
    save.add_argument("--diction-model",type=Path,help="Validated phone-aligned consonant predictor")
    save.add_argument("--diction-amount",type=float,help="Fraction of the aligned attack to use in (0,1]")
    save.add_argument("--syllables",choices=syllables.MODES,default="standard",
                      help="Keep the vowel color across consonants and optionally shorten early closures")
    save.add_argument("--nuance-model",type=Path,help="Validated vowel modulation predictor")
    save.add_argument("--nuance-amount",type=float,help="Sub-note motion strength in (0,1.5]")
    save.add_argument("--nuance-gain",choices=nuance.GAINS,help="Apply motion to level, spectral shape or both")
    save.add_argument("--nuance-steps",type=int,help="Flow integration steps (default 5)")
    save.add_argument("--response-model",type=Path,help="Calibrated temporal filters for the selected flow")
    save.add_argument("--ending-model",type=Path,help="Learned final-vowel dynamics before rests")
    save.add_argument("--ending-level",type=float,help="Fraction of predicted final level change")
    save.add_argument("--ending-tilt",type=float,help="Fraction of predicted final brightness change")
    save.add_argument("--expression-law",choices=("original","balanced"),default="original",
                      help="Balance pressure over the lowest pair of harmonics and shape breath noise")
    save.add_argument("--cadence",choices=interpretation.CADENCES,default="original",
                      help="Preview pre-beat consonants on the next pitch, optionally align vibrato to release")
    save.add_argument("--band-balance",choices=balance.MODES,default="none",
                      help="Match predicted low-band noise power to the adapted vowel envelope")
    for axis in ("center","sustain","dynamics"):
        save.add_argument("--"+axis,type=float,help="Exported performance amount in [0,1]")
    check = sub.add_parser("check",help="Check speed and controls in a standalone pair")
    device(check)
    check.add_argument("--model",type=Path,required=True)
    check.add_argument("--profile",type=Path)
    check.add_argument("--rounds",type=int,default=7)
    check.add_argument("--out",type=Path)
    for cmd in ("plan","render"):
        a = sub.add_parser(cmd,help="Export an editable pitch proposal" if cmd=="plan" else "Sing a UST at 48 kHz")
        device(a)
        a.add_argument("score",type=Path)
        a.add_argument("destination",type=Path)
        a.add_argument("--ust-encoding")
        a.add_argument("--model",type=Path,required=True)
        options.propose(a)
        a.add_argument("--breath-model",type=Path)
        if cmd=="plan":
            a.add_argument("--vibrato-scale",type=float,default=1.,
                           help="Scale sustained pitch during preview only (0 to 1, default 1)")
        if cmd=="render":
            a.add_argument("--pitch",type=Path,help="Complete pre-planned or edited pitch JSON")
            a.add_argument("--expressions",type=Path)
            a.add_argument("--profile",type=Path,help="Private 5 by 32 profile from joint-profile")
            a.add_argument("--anchor",choices=render.MODES,default="mean100")
            a.add_argument("--variation",type=float,default=0.,help="Experimental residual flow amount, 0 to 1")
            a.add_argument("--flow-steps",type=int,choices=range(1,17),default=4)
            a.add_argument("--seed",type=int,default=421)
            a.add_argument("--peak-dbfs",type=peak_dbfs,default=-1.)
            score_commands.add_techniques(a)
            onset_import.add_arguments(a)
    return p


def sing(a):
    from .. import techniques
    from ..joint.voice_pitch import Proposal
    is_plan = a.action=="plan"
    if (a.destination.suffix.lower()!=(".json" if is_plan else ".wav")
            or a.destination.resolve().is_relative_to(a.model.resolve())):
        raise ValueError("Write a new pitch JSON or WAV outside the model")
    if a.destination.exists():
        raise FileExistsError(a.destination)
    if a.pitch_detail and not a.pitch_profile:
        raise ValueError("Use --pitch-detail with --pitch-profile")
    if not is_plan and a.pitch and (a.pitch_profile or a.breath_model):
        raise ValueError("Apply style and breaths during planning, then use the edited curve exactly once")
    torch.set_num_threads(a.threads)
    score = read_ust(a.score,a.ust_encoding)
    engine = Engine(a.model,getattr(a,"profile",None),device=a.device,anchor=getattr(a,"anchor","mean100"))
    if not is_plan and a.pitch:
        state = json.loads(a.pitch.read_text(encoding="utf-8-sig"),object_pairs_hook=expression.unique_keys)
    else:
        style = Proposal.load(a.pitch_profile,a.pitch_detail) if a.pitch_profile else None
        state = propose(engine,score,vibrato_scale=a.vibrato_scale if is_plan else 1.,
                        pitch_style=style,breath_path=a.breath_model)
    if is_plan:
        score_commands.save_report(a.destination,state)
        print(len(state["cents_from_A4"]),"pitch frames, lead",state["lead"],"samples")
        return
    phrase = engine.prepare(score,state,variation=a.variation,steps=a.flow_steps,seed=a.seed)
    onset = onset_import.load([a.onset_profile] if a.onset_profile else [],a.onset_strength)
    if onset:
        phrase = onset[0].apply(phrase)
    lead = phrase.plan.lead
    expr = expression.Expression.load(a.expressions,score,lead) if a.expressions else None
    fx = techniques.from_args(a,score,lead)
    y = engine.synthesize(phrase,expression=expr,techniques=fx,seed=a.seed)
    export_wave(a.destination,y,a.peak_dbfs)
    print(len(y),"samples including lead",lead,"at 48000 Hz")


def main(argv=None):
    a = parser().parse_args(argv)
    if a.action=="train":
        training.run(a)
    elif a.action=="fixture":
        print(checks.brief(fixture.build(a.out)["stats"]))
    elif a.action=="export":
        from .interpretation import Amounts
        values = {k:getattr(a,k) for k in ("center","sustain","dynamics") if getattr(a,k) is not None}
        result = artifact.export(a.wave,a.score,a.out,performance=a.performance,
                                  amounts=Amounts(**values) if values else None,breath=a.breath_model,
                                  band_balance=a.band_balance,accent_model=a.accent_model,
                                  accent_amount=a.accent_amount,expression_law=a.expression_law,cadence=a.cadence,
                                  diction_model=a.diction_model,diction_amount=a.diction_amount,syllable_mode=a.syllables,
                                  nuance_model=a.nuance_model,nuance_amount=a.nuance_amount,
                                  nuance_gain=a.nuance_gain,nuance_steps=a.nuance_steps,response_model=a.response_model,
                                  ending_model=a.ending_model,ending_level=a.ending_level,ending_tilt=a.ending_tilt)
        print(checks.brief(dict(result["selection"],performance=result.get("performance",{}).get("step"))))
    elif a.action=="preflight":
        report = checks.system(a.device,a.precision,a.location)
        if a.data:
            store = training.load_corpus(a.data,checks.recipe("pretrain"))
            report["corpus"] = checks.source_info(store)
        print(checks.brief(report))
    elif a.action=="rehearse":
        report = checks.rehearse(a.out,data=a.data,full_size=a.full_size,device=a.device,
                                  micro=a.micro,precision=a.precision,threads=a.threads,rounds=a.rounds)
        print(checks.brief(report["renderer"]))
    elif a.action=="check":
        report = checks.benchmark(a.model,device=a.device,profile=a.profile,threads=a.threads,rounds=a.rounds)
        if a.out:
            score_commands.save_report(a.out,report)
        print(checks.brief(report))
    else:
        sing(a)


if __name__=="__main__":
    main()
