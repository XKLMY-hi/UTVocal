"""Compare complete stochastic waveforms to a real trajectory, by vowel.

All draws sharing a recording form one observation. The ensemble scores
leave the diagonal out of the second expectation. We report absolute errors
as well since random diversity can improve the distribution yet hurt a draw.
"""
import numpy as np

from experiments import variation_score as vs
from utvocal import analysis_v2 as ac
from utvocal.joint import tract as tr


def energy(draws, target):
    """Energy score using Euclidean distance normalized by sqrt(dimension)."""
    def rms(x):
        return np.sqrt(np.mean(x*x,axis=-1))
    m = len(draws)
    if m<2 or draws.shape[1:]!=target.shape or target.ndim<1 or target.shape[-1]<1:
        raise ValueError("Need paired multivariate observations")
    gap = sum(rms(draws[i]-draws[j]) for i in range(m) for j in range(i))
    return rms(draws-target).mean(0)-gap/(m*(m-1))


def cells(frames, target, local):
    """A distinct row per physical analysis window, including failed renders."""
    if (frames.ndim!=3 or frames.shape[1:]!=target.shape or frames.shape[2]!=ac.CHANNELS
            or len(frames)<2 or not np.isfinite(target).all() or not np.isfinite(frames).all()
            or not local or not all(0<=i<j<=len(target) and j-i>=3 for _,i,j in local)):
        raise ValueError("Missing, non-finite or unpaired acoustic data")
    real = tr.zero_gain(target[:,ac.ENV].astype(float))*tr.DB
    pred = tr.zero_gain(frames[...,ac.ENV].astype(float))*tr.DB
    result = []
    for _,a,b in local:
        ref = real[a:b]
        samples = pred[:,a:b]
        obs = ref[2:]-ref[:-2]
        draws = samples[:,2:]-samples[:,:-2]
        rate = vs.fair_score(draws,obs)
        amp = abs(draws).mean((1,2))
        goal = abs(obs).mean()
        length = np.linalg.norm(draws,axis=(1,2))*np.linalg.norm(obs)
        alignment = (draws*obs).sum((1,2))/np.maximum(length,1.e-10)
        mean = samples.mean(1)
        result.append(dict(velocity=float(rate.mean()),low=float(rate[:,tr.FREQ<=1500].mean()),
                           high=float(rate[:,tr.FREQ>=3500].mean()),spectrum=float(energy(draws,obs).mean()),
                           trajectory=float(energy(draws.reshape(len(draws),-1),obs.ravel())),
                           point=float(vs.fair_score(samples,ref).mean()),
                           center=float(vs.fair_score(mean,ref.mean(0)).mean()),
                           db=float(abs(mean-ref.mean(0)).mean()),frame=float(abs(samples-ref).mean()),
                           vector_error=float(abs(draws-obs).mean()),alignment=float(alignment.mean()),
                           goal=float(goal),motion=float(amp.mean()),step_error=float(abs(amp-goal).mean()),
                           spread=float(mean.std(0,ddof=1).mean())))
    return result


def mean(rows):
    if not rows:
        raise ValueError("Empty cell group")
    return {k:float(np.mean([r[k] for r in rows])) for k in rows[0]}


def locked(pred, script, model, amount, seed):
    from dataclasses import replace
    orig = pred.controls
    x = model.apply(orig,script,amount,seed=seed)
    if (not np.array_equal(x[:,:ac.ENV.start],orig[:,:ac.ENV.start])
            or not np.array_equal(x[:,ac.ENV.stop:],orig[:,ac.ENV.stop:])
            or not np.array_equal(x[~script.vowels],orig[~script.vowels])):
        raise ValueError("Unexpected changes to non-envelope or consonant controls")
    return replace(pred,controls=x)


def verified(a):
    """Apply the validation choices unchanged, including the white control."""
    import json
    from pathlib import Path
    from utvocal.provenance import sha256
    model = vs.verify_model(a.model,a.data)
    doc = json.loads(a.valid.read_text(encoding="utf8"))
    proof = doc["proof"]
    if (doc["split"]!="valid" or doc["selection"]!=vs.selection(doc["reports"])
            or proof["script"]!=sha256(Path(vs.__file__)) or proof["seeds"]!=list(vs.DRAWS)
            or any(sha256(getattr(a,k))!=value for k,value in proof["inputs"].items())):
        raise ValueError("Use held validation choices with their original model and data")
    systems = {"base":(model,0.)}
    for name in vs.METHODS:
        pick = doc["selection"][name]["best"]
        if pick!="base":
            systems[pick] = model.baseline(name),float(pick.split("/")[1])
    return systems
