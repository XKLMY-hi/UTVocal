"""Audit register leakage, style prompting and repeated references on a frozen prior."""

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from experiments import reference_cases as rc, singer_data as ds, train_singer as learner
from utvocal import singer_prior as sp
from utvocal.provenance import sha256


LABELS = np.arange(-6., 7., 3.)
PERMUTATIONS = 500


def balanced(panel):
    """Use a complete octave for every probe singer. Never infer a label from sex."""
    present = panel.count[:, 0, 0].min(-1) > 0
    blocks, omitted = [], []
    for i, name in enumerate(panel.names):
        for center in (54, 66):
            index = np.array([sp.NOTES.index(int(z)) for z in center+LABELS])
            if present[i, index].all():
                blocks.append((i, index))
                break
        else:
            omitted.append(name)
    if not blocks:
        raise ValueError("No complete low or high octave")
    s, z = zip(*blocks)
    return np.repeat(s, len(LABELS)), np.concatenate(z), omitted


def representations(panel, prior):
    """Provide exactly the same singers, vowels and input registers to every probe."""
    d = rc.Design(panel, prior.support, prior.population)
    s, z, omitted = balanced(panel)
    raw = panel.support[s, z, :, :sp.N]
    centered = d.x[s, z]
    features = dict(raw=raw, pooled_raw=raw.mean(1), residual=centered, pooled=centered.mean(1))
    if isinstance(prior.model, sp.SetModel):
        with torch.inference_mode():
            features["learned_set"] = prior.model.encode(
                torch.tensor(centered), torch.ones((len(z), sp.K), dtype=torch.bool)).numpy()
    # For this probe no query measurements are used, even when the reference
    # register coincides with the fixed target. Query MIDI is always 60.
    v = np.tile(np.arange(sp.K), len(z))
    src = np.repeat(z, sp.K)
    rows = np.column_stack((np.repeat(s, sp.K), np.zeros_like(v),
                            np.full_like(v, sp.NOTES.index(60)), v, src, src))
    for label, masks in (("hide", ~rc.FIVE[v]), ("full", np.ones((len(v), sp.K), bool))):
        y = rc.predict(d, prior.gains, prior.model, rows, masks)
        for arm in ("scalar", "learned"):
            features[label+"_"+arm] = y[arm].reshape(len(s), sp.K, sp.N)
    arrays = {k:np.asarray(a, dtype=float).reshape(len(z), -1) for k, a in features.items()}
    return arrays, dict(omitted=omitted, selected={panel.names[i]:int(sp.NOTES[n])+6
                                                  for i, n in zip(s[::5], z[::5])})


def predict_weights(x, y, kind):
    """Median distance and intercept are fitted solely on training observations."""
    a = x-x.mean(0)
    b = y-x.mean(0)
    dist = ((a[:, None]-a[None])**2).sum(-1)
    scale = max(1.e-12, float(np.median(dist[np.triu_indices(len(a), 1)])))
    if kind == "rbf":
        train = np.exp(-dist/scale)
        test = np.exp(-((b[:, None]-a[None])**2).sum(-1)/scale)
    elif kind == "linear":
        train, test = (a@a.T)/scale, (b@a.T)/scale
    else:
        raise ValueError("Unknown probe")
    # Center the kernel in the training feature space. Labels have zero mean.
    offset = train.mean(0)
    train -= offset
    train -= train.mean(1, keepdims=True)
    test -= offset
    test -= test.mean(1, keepdims=True)
    return np.linalg.solve(train+.1*np.eye(len(train)), test.T).T


def readout(x, y, kind, *, seed=881):
    if (min(len(x), len(y)) == 0 or len(x) % len(LABELS) or len(y) % len(LABELS)
            or x.shape[1:] != y.shape[1:] or x.ndim != 2):
        raise ValueError("Probe requires identical features on full five-register panels")
    train = np.tile(LABELS, len(x)//len(LABELS))
    test = np.tile(LABELS, len(y)//len(LABELS))
    rng = np.random.default_rng(seed)
    blocks = train.reshape(-1, len(LABELS))
    labels = np.broadcast_to(blocks, (PERMUTATIONS, *blocks.shape))
    # Shuffle within singer, keeping marginal pitch coverage and sample count.
    perms = rng.permuted(labels, axis=2).reshape(PERMUTATIONS, -1)
    predictions = predict_weights(x, y, kind) @ np.vstack((train, perms)).T
    err = predictions-test[:, None]
    r2 = 1.-np.mean(err**2, 0)/np.mean(test**2)
    mae = abs(err).mean(0)
    return dict(r2=float(r2[0]), mae_semitones=float(mae[0]), null_r2_median=float(np.median(r2[1:])),
                null_r2_p95=float(np.quantile(r2[1:], .95)), null_mae_median=float(np.median(mae[1:])),
                per_singer_mae=abs(err[:, 0]).reshape(-1, len(LABELS)).mean(1).tolist())


def probe(training, target, prior):
    if (not set(training.names) <= ds.allowed("train") or set(target.names).intersection(training.names)):
        raise ValueError("Disjoint probe singers required")
    x, a = representations(training, prior)
    y, b = representations(target, prior)
    scores = {}
    for kind in ("linear", "rbf"):
        scores[kind] = {arm:readout(x[arm], y[arm], kind) for arm in x}
    return dict(fit=a, evaluation=b, permutations=PERMUTATIONS, scores=scores,
                center_mae=float(abs(LABELS).mean()))


def controlled(estimate, neutral, actual, ordinary):
    """Compare two requested modes on identical input and target cells."""
    def dist(x, y):
        return abs(x-y).mean(-1)*rc.DB

    def win(a, b):
        return float(((a < b)+.5*(a == b)).mean())

    d = dist(estimate, actual)
    baseline = dist(neutral, actual)
    neutral_win = win(dist(neutral, ordinary), dist(estimate, ordinary))
    prompt_win = win(d, baseline)
    delta = estimate-neutral
    real = actual-ordinary
    alignment = (delta*real).sum(-1)/np.maximum(1.e-10, np.linalg.norm(delta, axis=1)*np.linalg.norm(real, axis=1))
    return dict(request_db=float(d.mean()), forced_ordinary_db=float(baseline.mean()),
                benefit_db=float((baseline-d).mean()), prompt_win=prompt_win, neutral_win=neutral_win,
                paired_win=(prompt_win+neutral_win)*.5, direction_cosine=float(alignment.mean()),
                actual_distance_db=float(dist(ordinary, actual).mean()),
                prompted_distance_db=float(dist(neutral, estimate).mean()))


def style(d, prior, count, *, limit_cents=50.):
    s, m, t, v, z, _ = d.episodes.T
    q = d.panel.pitch[:, 1]
    matched = ((m != 0) & (d.panel.count[s, 1, 0, t, v] > 0)
               & (abs(q[s, m, t, v]-q[s, 0, t, v])*100 <= limit_cents))
    stats = {}
    for i, name in enumerate(sp.MODES[1:], 1):
        by_singer = {}
        for j, singer in enumerate(d.panel.names):
            rows = d.episodes[matched & (s == j) & (m == i)]
            if not len(rows):
                continue
            promoted = rows.copy()
            promoted[:, 1] = 0
            mask = next(rc.masks(count))[rows[:, 3]]
            prompt = rc.predict(d, prior.gains, prior.model, rows, mask)
            neutral = rc.predict(d, prior.gains, prior.model, promoted, mask)
            target = d.real[tuple(rows[:, :4].T)]
            ordinary = d.real[tuple(promoted[:, :4].T)]
            arms = {k:controlled(prompt[k], neutral[k], target, ordinary)
                    for k in ("population", "scalar", "learned")}
            by_singer[singer] = dict(queries=len(rows), cells=len(np.unique(rows[:, :4], axis=0)), arms=arms)
        macro = {}
        if by_singer:
            for arm, values in next(iter(by_singer.values()))["arms"].items():
                macro[arm] = {k:float(np.mean([r["arms"][arm][k] for r in by_singer.values()])) for k in values}
        stats[name] = dict(macro=macro, singers=by_singer,
                           cells=sum(r["cells"] for r in by_singer.values()))
    return stats


def multilayer(d, prior, training, count):
    """Pool different support registers. Never pool the query register.

    Keep the original episode weights by repeating the pooled answer for each
    source register. The number of anchor cells and unique voices is smaller
    than the number of weighted evaluations.
    """
    if count not in (4, 5):
        raise ValueError("Multi-register comparison expects four or five observed vowels")
    by_singer = {}
    for i, singer in enumerate(d.panel.names):
        rows = d.episodes[(d.episodes[:, 0] == i) & (d.episodes[:, 1] == 0)]
        v = rows[:, 3]
        mask = next(rc.masks(count))[v]
        x = np.empty((len(rows), sp.K, sp.N), np.float32)
        for note in np.unique(rows[:, 2]):
            eligible = np.unique(rows[rows[:, 2] == note, 4])
            if len(eligible) < 2 or note in eligible:
                raise ValueError("Invalid support registers")
            x[rows[:, 2] == note] = d.x[i, eligible].mean(axis=0)
        arms = {}
        for n, obs in (("single", None), ("all", x)):
            y = rc.predict(d, prior.gains, prior.model, rows, mask, observations=obs)
            for method in ("learned", "scalar"):
                values = rc.metrics(d, rows, y[method], gallery=training)
                arms[n+"_"+method] = {k:float(values[k]) for k in ("mae_db", "vowel", "identity", "top1")}
        by_singer[singer] = dict(queries=len(rows), cells=len(np.unique(rows[:, :4], axis=0)), arms=arms)
    macro = {}
    for arm, row in next(iter(by_singer.values()))["arms"].items():
        macro[arm] = {k:float(np.mean([v["arms"][arm][k] for v in by_singer.values()])) for k in row}
    return dict(singers=by_singer, macro=macro)


def swap(d, prior, count):
    """Can two unseen voices be assigned to the right references?

    Both singers must have exactly the same source and query registers, vowel
    and requested mode. The gallery contains no member of the training set.
    """
    if count not in (4, 5):
        raise ValueError("Use four or five reference vowels")
    pairs = []
    names = d.panel.names
    cases = d.episodes[d.episodes[:, 1] == 0]
    for i, a in enumerate(names):
        for j, b in enumerate(names[:i]):
            if a.startswith("female") != b.startswith("female"):
                continue
            groups = [{tuple(row[1:5]):row for row in cases[cases[:, 0] == q]} for q in (i, j)]
            common = sorted(set(groups[0]).intersection(groups[1]))
            if not common:
                continue
            rows = np.stack([np.stack([g[k] for k in common]) for g in groups])
            flat = rows.reshape(-1, 6)
            mask = next(rc.masks(count))[flat[:, 3]]
            estimates = rc.predict(d, prior.gains, prior.model, flat, mask)
            real = d.real[tuple(flat[:, :4].T)].reshape(2, -1, sp.N)
            arms = {}
            for arm, value in estimates.items():
                pred = value.reshape(real.shape)
                own = abs(pred-real).mean((0, 2))
                swapped = abs(pred-real[::-1]).mean((0, 2))
                margin = (swapped-own)*rc.DB
                arms[arm] = dict(margin_db=float(margin.mean()),
                                 correct=float(((margin > 1.e-6)+.5*(abs(margin) <= 1.e-6)).mean()))
            pairs.append(dict(names=[a, b], observations=len(common), arms=arms))
    macro = {}
    if pairs:
        for arm in pairs[0]["arms"]:
            macro[arm] = {k:float(np.mean([p["arms"][arm][k] for p in pairs]))
                          for k in ("margin_db", "correct")}
    return dict(pairs=pairs, macro=macro)


def one_waveform(info, d, prior, training, count):
    """Use one stable 80 ms span per supplied vowel, with its measured pitch.

    Never require a complete hidden row, nor let it determine the available
    reference pitch range. File selection uses only a deterministic hash.
    """
    if count not in (4, 5):
        raise ValueError("Sparse probes require four or five reference vowels")
    by_singer = {}
    selected = {}
    for row in info["rows"]:
        track = info["tracks"][row["track"]]
        if (track["singer"] not in d.panel.names or track["task"] != ds.TASKS[0]
                or track["style"] not in ds.ORDINARY):
            continue
        key = (d.panel.names.index(track["singer"]), sp.NOTES.index(row["anchor"]),
               sp.VOWELS.index(track["vowel"]))
        if key not in selected or track["source"] < selected[key][0]:
            selected[key] = (track["source"], row)
    x = np.zeros_like(d.x)
    seen = np.zeros(x.shape[:3], bool)
    for (s, z, v), (_, row) in selected.items():
        base = sp.at_note(prior.support, row["midi"])[v]
        x[s, z, v] = (sp.centered(row["value"][:sp.N])-base)/sp.SIGMA
        seen[s, z, v] = True
    patterns = next(rc.masks(count))
    for j, singer in enumerate(d.panel.names):
        rows = []
        for t in np.flatnonzero(d.panel.count[j, 1, 0].min(-1) > 0):
            for v, mask in enumerate(patterns):
                eligible = np.flatnonzero(seen[j][:, mask].all(1))
                origins = [n for n in eligible if n != t]
                if len(origins) >= 2:
                    rows.extend((j, 0, t, v, z, z) for z in origins)
        if not rows:
            raise ValueError("No independent cross-register examples")
        rows = np.asarray(rows)
        mask = patterns[rows[:, 3]]
        predictions = rc.predict(d, prior.gains, prior.model, rows, mask, observations=x[j, rows[:, 4]])
        by_singer[singer] = {arm:rc.metrics(d, rows, y, gallery=training) for arm, y in predictions.items()}
        for arm in by_singer[singer]:
            by_singer[singer][arm]["queries"] = len(rows)
    macro = {}
    for arm, example in next(iter(by_singer.values())).items():
        macro[arm] = {k:(sum(row[arm][k] for row in by_singer.values()) if k in ("queries", "compared")
                         else float(np.mean([row[arm][k] for row in by_singer.values()]))) for k in example}
    return dict(macro=macro, singers=by_singer)


def run(a):
    info = ds.read(a.data)
    training = ds.aggregate(info, "train")
    prior, proof = sp.SingerPrior.load(a.frozen)
    if proof != learner.proof(a.data) or info["script"] != sha256(Path(ds.__file__)):
        raise ValueError("Changed singer model, experiment or source data")
    if a.reserved is None:
        split, target = "valid", ds.aggregate(info, "valid")
    else:
        reserved = ds.read(a.reserved)
        if (any(info[k] != reserved[k] for k in ("script", "manifest", "analysis", "version"))
                or {r["source"] for r in info["tracks"]} & {r["source"] for r in reserved["tracks"]}):
            raise ValueError("Incompatible panel or reused WAV")
        split, target = "test", ds.aggregate(reserved, "test")
    d = rc.Design(target, prior.support, prior.population)
    return dict(proof=proof, script=sha256(Path(__file__)), checkpoint=sha256(a.frozen),
                split=split, reserved=sha256(a.reserved) if a.reserved else None,
                credit=info["credit"], pitch=probe(training, target, prior),
                modes={str(k):style(d, prior, k) for k in (4, 5)},
                swap={str(k):swap(d, prior, k) for k in (4, 5)},
                single={str(k):one_waveform(info if a.reserved is None else reserved, d, prior, training, k)
                        for k in (4, 5)},
                references={str(k):multilayer(d, prior, training, k) for k in (4, 5)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--frozen", required=True, type=Path)
    parser.add_argument("--reserved", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.out.suffix.lower() != ".json":
        parser.error("Expected a fresh JSON file")
    torch.set_num_threads(1)
    result = run(args)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    for k, row in result["pitch"]["scores"]["rbf"].items():
        print(k, round(row["r2"], 4), round(row["mae_semitones"], 3))
    for k, row in result["modes"]["4"].items():
        if row["cells"]:
            print(k, row["cells"], round(row["macro"]["learned"]["benefit_db"], 4))
