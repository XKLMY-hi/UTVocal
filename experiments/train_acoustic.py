"""Learn 200 Hz acoustic controls from Japanese score landmarks without the target waveform.

The only data open to the predictor are a sequence of primary CVs, proposed
timing, and a notated pitch. The separate tuner supplies the final F0 track.
All normalization and templates are estimated on training songs only.
"""

import argparse
import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.nn import functional as F

from experiments import performance_data as songs
from experiments.fit_attacks import attacks
from utvocal import acoustic as am, analysis_v2 as ac
from utvocal.articulation import INITIALS, Timing
from utvocal.dsp import HOP
from utvocal.pretrain import nitech
from utvocal.provenance import sha256
from utvocal.timbre import centered
from utvocal.tuning import Tuner


DB = 100/np.log(10)


@dataclass(frozen=True)
class Row:
    key: str
    plan: am.Plan
    written: np.ndarray
    frames: np.ndarray


def load_priors(data, timing_path, tuner_path):
    aligner = Timing.load(timing_path)
    tuner = Tuner.load(tuner_path)
    provenance = json.loads(timing_path.read_text(encoding="utf8"))["provenance"]
    if (provenance["panel"] != sha256(data/"index.json") or provenance["splits"] != songs.split()
            or tuner.provenance["splits"] != songs.split() or tuner.provenance["credit"] != nitech.CREDIT):
        raise ValueError("Expected the performance priors from the same fixed song split")
    return aligner, tuner


def plan_song(items, n, timing, tuner):
    # The waveform length defines where to stop scoring. No measured phone
    # boundary, voicing bit, loudness or measured F0 enters the inputs.
    marks = timing.predict(items)
    plan = am.design(items, marks, n*HOP, tuner=tuner)
    t = np.arange(n)*HOP+HOP//2
    i = np.maximum(0, np.searchsorted([m.start for m in items], t, side="right")-1)
    written = (t >= np.array([m.start for m in items])[i]) & (t < np.array([m.end for m in items])[i])
    return plan, written


def rows(data, split, timing, tuner):
    result = []
    for song in songs.read(data, split):
        items = attacks(song).items
        plan, on = plan_song(items, len(song.frames), timing, tuner)
        result.append(Row(song.key, plan, on, song.frames))
    return result


def templates(training):
    """One mean per predicted state. Pool consonants when the onset is unseen."""
    state = np.concatenate([r.plan.state for r in training])
    y = np.vstack([am.target(r.frames) for r in training])
    consonants = (state > 0) & (state < len(INITIALS))
    nuclei = state >= len(INITIALS)
    if not consonants.any() or not nuclei.any() or not (state == 0).any():
        raise ValueError("Training data must include rests, onsets and vowels")
    table = []
    for k in range(am.STATES):
        mask = state == k
        if not mask.any():
            mask = consonants if k < len(INITIALS) else nuclei
        table.append(y[mask].mean(0, dtype=np.float64))
    return np.array(table, dtype=np.float32)


def measure(row, p):
    """Keep the reference denominators unchanged across all predictions."""
    true = row.frames
    gate = row.written
    voiced = (true[:, ac.STRENGTH] >= .8) & (true[:, ac.LEVEL] > np.log(.008)/5) & gate
    audible = (true[:, ac.LEVEL] > np.log(.003)/5) & gate
    if not voiced.any() or not audible.any():
        raise ValueError("Empty evaluation set")
    level = np.maximum(p[:, ac.LEVEL]*DB, -80)
    target = np.maximum(true[:, ac.LEVEL]*DB, -80)
    env = abs(centered(p[voiced, ac.ENV])-centered(true[voiced, ac.ENV]))*DB
    diff = abs(p[audible, ac.BANDS]-true[audible, ac.BANDS])*DB
    strength = abs(p[:, ac.STRENGTH]-true[:, ac.STRENGTH])
    reference = (true[:, ac.STRENGTH] > .5) & gate
    classified = (p[:, ac.STRENGTH] > .5) & gate
    tp = (classified & reference).sum()
    values = dict(level_db=float(abs(level[gate]-target[gate]).mean()),
                  envelope_db=float(env.mean()), bands_db=float(diff.mean()),
                  strength=float(strength[gate].mean()),
                  periodic_f1=float(2*tp/max(1, reference.sum()+classified.sum())),
                  off_voice=int((voiced & ~row.plan.on).sum()), voiced=int(voiced.sum()),
                  audible=int(audible.sum()), written=int(gate.sum()))
    values["score"] = (values["level_db"]/8+values["envelope_db"]/6
                       +values["bands_db"]/8+values["strength"]/.25)/4
    return values


def evaluate(rows, prior, *, network):
    records = {r.key:measure(r, prior.predict(r.plan, use_model=network)) for r in rows}
    summary = {}
    for k, v in next(iter(records.values())).items():
        x = [s[k] for s in records.values()]
        summary[k] = sum(x) if type(v) is int else float(np.mean(x))
    return dict(per_song=records, summary=summary)


class Batches:
    """Uniform songs, then a contiguous crop within a single song."""
    def __init__(self, rows, table, length, seed):
        self.length = length
        self.rng = np.random.default_rng(seed)
        self.data = []
        for r in rows:
            if len(r.frames) < length:
                raise ValueError("Crop longer than training song")
            p = r.frames
            y = (am.target(p)-table[r.plan.state])/am.SCALE
            confidence = np.clip((p[:, ac.LEVEL]*DB+60)/22, 0., 1.)
            level = r.plan.on.astype(np.float32)
            weight = np.column_stack((level, level*(.2+.8*confidence),
                                      level*(.1+.9*confidence)*(.3+.7*p[:, ac.STRENGTH])))
            self.data.append(np.column_stack((r.plan.features, y, weight)).astype(np.float32))

    def take(self, batch, device):
        selected = self.rng.integers(len(self.data), size=batch)
        values = []
        for k in selected:
            full = self.data[k]
            start = self.rng.integers(len(full)-self.length+1)
            values.append(full[start:start+self.length])
        return torch.from_numpy(np.stack(values)).to(device).split([am.INPUT, am.OUT, 3], dim=-1)


def loss(pred, truth, weight):
    error = F.smooth_l1_loss(pred, truth, reduction="none", beta=.35)
    level, tone, env, bands, flat = error.split((1, 1, len(ac.KNOTS), len(ac.EDGES)-1, 4), -1)

    def weighted(e, k):
        w = weight[..., k]
        return (e.mean(-1)*w).sum()/w.sum().clamp_min(1)

    value = (weighted(level, 0)+weighted(tone, 0)+1.6*weighted(env, 2)
             +weighted(bands, 1)+.25*weighted(flat, 1))
    return value


def train(training, valid, device, config, *, steps, interval, batch, frames, seed):
    table = templates(training)
    sample = Batches(training, table, frames, seed)
    torch.manual_seed(seed)
    model = am.AcousticModel(**config).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    prior = am.AcousticPrior(table, model, device=device)
    baseline = evaluate(valid, prior, network=False)
    print("state means", baseline["summary"], flush=True)
    best = None
    history = []
    start = time.perf_counter()
    for step in range(1, steps+1):
        model.train()
        x, y, w = sample.take(batch, device)
        opt.param_groups[0]["lr"] = .0015*min(1., step/100)*(.55+.45*math.cos(math.pi*step/steps))
        opt.zero_grad(set_to_none=True)
        objective = loss(model(x), y, w)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        opt.step()
        if step % interval and step != steps:
            continue
        model.eval()
        report = evaluate(valid, prior, network=True)
        score = report["summary"]["score"]
        elapsed = time.perf_counter()-start
        history.append(dict(step=step, elapsed=elapsed, loss=float(objective.detach()), **report["summary"]))
        print(step, round(elapsed, 2), "seconds", round(score, 5), flush=True)
        if best is None or score < best[0]:
            best = (score, step, copy.deepcopy(model.state_dict()), report)
    return dict(config=config, network=best[2], table=torch.from_numpy(table)), dict(
        step=best[1], parameters=sum(p.numel() for p in model.parameters()),
        history=history, typical=baseline, learned=best[3])


def run(args):
    timing, tuner = load_priors(args.data, args.timing, args.tuner)
    provenance = dict(panel=sha256(args.data/"index.json"), timing=sha256(args.timing),
                      tuner=sha256(args.tuner), splits=songs.split(), credit=nitech.CREDIT,
                      feature_code=sha256(Path(am.__file__)), training_code=sha256(Path(__file__)))
    args.out.mkdir(parents=True)
    if args.frozen:
        state, proof = am.AcousticPrior.load(args.frozen, device=args.device)
        if proof != provenance:
            raise ValueError("Data, prior or code changed since validation")
        test = rows(args.data, "test", timing, tuner)
        report = dict(split="test", typical=evaluate(test, state, network=False),
                      learned=evaluate(test, state, network=True))
        path = args.frozen
    else:
        build = rows(args.data, "train", timing, tuner)
        valid = rows(args.data, "valid", timing, tuner)
        config = dict(width=args.width, dilations=[] if args.framewise else [1, 2, 4, 8])
        training = dict(steps=args.steps, interval=args.interval, batch=args.batch, frames=args.frames, seed=args.seed)
        state, report = train(build, valid, args.device, config, **training)
        report.update(split="valid", config=config, training=training)
        path = args.out/"acoustic.pt"
        with path.open("xb") as file:
            torch.save(dict(format=am.FORMAT, **state, provenance=provenance, step=report["step"],
                            training=training), file)
        reloaded, proof = am.AcousticPrior.load(path, args.device)
        if proof != provenance or evaluate(valid, reloaded, network=True) != report["learned"]:
            raise ValueError("Saved acoustic model did not replay validation")
    report.update(provenance=provenance, checkpoint=sha256(path), torch=str(torch.__version__),
                  numpy=np.__version__, device=args.device, threads=torch.get_num_threads())
    with (args.out/"metrics.json").open("x", encoding="utf8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--timing", type=Path, required=True)
    parser.add_argument("--tuner", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--frozen", type=Path, help="Only test the fixed acoustic model, no fitting")
    parser.add_argument("--seed", type=int, default=2802)
    parser.add_argument("--steps", type=int, default=2400)
    parser.add_argument("--interval", type=int, default=200)
    parser.add_argument("--frames", type=int, default=192)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--framewise", action="store_true", help="Use the pointwise MLP without temporal blocks")
    a = parser.parse_args()
    if (a.out.exists() or a.out.resolve().is_relative_to(a.data.resolve())
            or min(a.threads, a.steps, a.interval, a.frames, a.batch, a.width) < 1):
        parser.error("Use new output and positive sizes")
    torch.set_num_threads(a.threads)
    report = run(a)
    for arm in ("typical", "learned"):
        print(arm, report[arm]["summary"])
