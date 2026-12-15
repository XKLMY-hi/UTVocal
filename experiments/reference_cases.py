"""Synchronized vowel-masking tasks using separate source and query recordings."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch

from experiments import singer_data as data
from utvocal.analysis_v2 import KNOTS
from utvocal import singer_prior as sp


DB = 100/np.log(10)
NAMES = np.array(sp.NOTES)
FIVE = np.eye(sp.K, dtype=bool)
OTHERS = np.array([[k for k in range(sp.K) if k != v] for v in range(sp.K)])


def smooth(values, count, width=2.):
    """Smooth inside each singer first, then average with capped support weights."""
    mask = count > 0
    kernel = np.exp(-.5*((NAMES[:, None]-NAMES[None, :])/width)**2)
    density = np.einsum("zt,stv->szv", kernel, mask)
    sums = np.einsum("zt,stvd->szvd", kernel, values*mask[..., None], optimize=True)
    denom = np.minimum(1., density).sum(0)
    if (denom <= 0.).any():
        raise ValueError("Training panel lacks an entire vowel")
    return (sums/np.maximum(1., density)[..., None]).sum(0)/denom[..., None]


def within(values, count, prior):
    """Fit note and singer offsets separately, then discard the singer table.

    Different singers cover different note ranges. The naive note mean
    changes both the note and the population. A regularized singer intercept
    anchors the note trend to within-singer measurements, with weak support
    from the pooled mean in sparsely recorded registers.
    """
    nt, nv, k = prior.shape
    ns = len(count)
    diff = np.diff(np.eye(nt), axis=0, n=2)
    curves = []
    for v in range(nv):
        s, z = np.where(count[:, :, v] > 0)
        a = np.column_stack((np.eye(nt)[z], np.eye(ns)[s]))
        targets = values[s, z, v, :k]
        h = a.T@a+np.diag([.2]*nt+[.3]*ns)
        h[:nt, :nt] += .5*diff.T@diff
        rhs = a.T@targets
        rhs[:nt] += .2*prior[:, v]
        curves.append(np.linalg.solve(h, rhs)[:nt])
    return np.stack(curves, axis=1).astype(np.float32)


CENTERS = ("pooled", "source", "both")


def means(panel, center="pooled"):
    if (not set(panel.names).issubset(data.allowed("train")) or len(set(panel.names)) < 3
            or len(set(panel.names)) != len(panel.names) or data.ANCHORS != sp.NOTES
            or data.MODES != sp.MODES or data.VOWELS != sp.VOWELS or center not in CENTERS):
        raise ValueError("Fit a population on distinct training performers only")
    cal = smooth(panel.support[..., :sp.N], panel.count[:, 0, 0])
    pop = np.stack([smooth(panel.query[:, k, ..., :sp.N], panel.count[:, 1, k])
                    for k in range(len(sp.MODES))])
    if center != "pooled":
        cal = within(panel.support, panel.count[:, 0, 0], cal.astype(np.float32))
    if center == "both":
        pop = np.stack([within(panel.query[:, k], panel.count[:, 1, k], p.astype(np.float32))
                        for k, p in enumerate(pop)])
    return cal.astype(np.float32), pop.astype(np.float32)


def tasks(panel):
    """Hold target register fixed. Vary source register, always different from target.

    Require two distinct source registers for a spread estimate. Set the partner
    for a consistency update halfway around that register list. No shared WAV
    across arpeggios and scales.
    """
    all_tasks = []
    support = panel.count[:, 0, 0].min(-1) > 0
    target = panel.count[:, 1].min(-1) > 0
    for s in range(len(panel.names)):
        selected = np.flatnonzero(support[s])
        for m, t in np.argwhere(target[s]):
            origins = selected[selected != t]
            if len(origins) < 2:
                continue
            for v in range(sp.K):
                for i, z in enumerate(origins):
                    other = origins[(i+len(origins)//2) % len(origins)]
                    all_tasks.append((s, m, t, v, z, other))
    if len({r[0] for r in all_tasks}) != len(panel.names):
        raise ValueError("A singer lacks complete cross-register pairs")
    return np.asarray(all_tasks, dtype=np.int64)


@dataclass
class Design:
    panel: data.Panel
    support: np.ndarray
    population: np.ndarray

    def __post_init__(self):
        self.episodes = tasks(self.panel)
        self.x = ((self.panel.support[..., :sp.N]-self.support)/sp.SIGMA).astype(np.float32)
        self.real = self.panel.query[..., :sp.N].astype(np.float32)
        self.y = ((self.real-self.population[None])/sp.SIGMA).astype(np.float32)
        singer, mode = self.episodes.T[:2]
        # Half ordinary and half other techniques, equal singer weights per group.
        group = 2*singer+(mode != 0)
        sizes = np.bincount(group, minlength=2*len(self.panel.names))
        if min(sizes) <= 0:
            raise ValueError("Every performer must have ordinary and additional techniques")
        self.weights = 1./(sizes[group]*len(sizes))


def moments(d, v, count, present):
    """Exact expected mean and summed variance across all eligible masks."""
    n = sp.K-1
    m = count-int(present)
    if not 0 <= m <= n or count < 1:
        raise ValueError("Impossible support size")
    index = np.arange(len(d))
    support = d[index[:, None], OTHERS[v]]
    local = d[index, v] if present else np.zeros_like(d[:, 0])
    mean = (m*support.mean(1)+local)/count
    variance = m*(n-m)/(n-1)*support.var(1).sum(-1)/(count*count)
    return mean, local, variance


def fit_gains(d):
    """Two scalar coefficients for pooled and local deviations, per coverage."""
    if not set(d.panel.names).issubset(data.allowed("train")) or len(set(d.panel.names)) < 3:
        raise ValueError("Fit gains on training performers only")
    s, m, t, v, z, _ = d.episodes.T
    x = d.x[s, z].astype(float)
    y = d.y[s, m, t, v].astype(float)

    def dot(a, b):
        return np.sum(d.weights*(a*b).sum(-1))

    result = np.zeros((2, sp.K, 2), dtype=np.float32)
    for present in [0, 1]:
        for count in range(1, sp.K+present):
            mu, local, var = moments(x, v, count, present)
            a = dot(mu, mu)+d.weights@var
            b, c = dot(mu, local), dot(local, local)
            gain = np.linalg.solve(np.array([[a, b], [b, c]])+np.eye(2)*.01,
                                   [dot(mu, y), dot(local, y)])
            result[present, count-1] = gain
    return result


def select(gains, x, valid, v):
    """All channels of hidden observations are removed before any statistic."""
    idx = np.arange(len(v))
    observed = np.where(valid[..., None], x, 0.)
    n = valid.sum(1)
    if (n <= 0).any():
        raise ValueError("The set is empty")
    w = gains[valid[idx, v].astype(np.int64), n-1]
    mean = observed.sum(1)/n[:, None]
    fitted = w[:, :1]*mean+w[:, 1:]*observed[idx, v]
    return observed, fitted.astype(np.float32), mean.astype(np.float32)


def augmented(d, rows, rng, amount):
    """Apply the same simulated spectral stretch to both supports and target.

    This creates variations of training observations, never new speakers.
    No estimated equipment filters or user audio enter this augmentation.
    """
    s, m, t, v, z, alt = rows.T
    x = np.concatenate([d.x[s, z], d.x[s, alt]])
    y = d.y[s, m, t, v]
    if amount == 0.:
        return x, y
    n = len(rows)
    anchors = np.concatenate((d.support[z], d.support[alt]))
    target = d.population[m, t, v]
    raw = np.concatenate(((anchors+sp.SIGMA*x).reshape(2, n, sp.K, sp.N).transpose(1, 0, 2, 3)
                          .reshape(n, 2*sp.K, sp.N), (target+sp.SIGMA*y)[:, None]), axis=1)
    freq = np.asarray(KNOTS)
    factors = np.exp2(rng.uniform(-amount, amount, n))
    h = (freq[None, None]/factors[:, None, None]).clip(freq[0], freq[-1])
    i = np.searchsorted(freq, h).clip(1, len(freq)-1)
    alpha = (h-freq[i-1])/(freq[i]-freq[i-1])
    warped = ((1-alpha)*np.take_along_axis(raw, i-1, axis=-1)
              +alpha*np.take_along_axis(raw, i, axis=-1))
    warped = sp.bound(warped)
    warped = (warped-warped.mean(-1, keepdims=True)).astype(np.float32)
    support = np.concatenate((warped[:, :sp.K], warped[:, sp.K:2*sp.K]))
    return (support-anchors)/sp.SIGMA, (warped[:, -1]-target)/sp.SIGMA


class Sampler:
    def __init__(self, d, gains, seed, *, stretch=0.):
        self.d = d
        self.gains = gains
        self.rng = np.random.default_rng(seed)
        self.stretch = stretch
        self.augment_rng = np.random.default_rng(seed+7001)
        self.cumulative = d.weights.cumsum()
        self.cumulative[-1] = 1.

    def draw(self, n):
        index = self.cumulative.searchsorted(self.rng.random(n))
        s, m, t, v, z, alt = self.d.episodes[index].T
        # Retain the requested vowel in a minority of episodes. Every count
        # from one through four is possible for a wholly unobserved vowel.
        present = self.rng.random(n) < .3
        cnt = self.rng.integers(1, sp.K+present.astype(int))
        ranks = self.rng.random((n, sp.K))
        ranks[np.arange(n), v] = np.where(present, -1., 2.)
        mask = ranks.argsort(1).argsort(1) < cnt[:, None]
        x, truth = augmented(self.d, self.d.episodes[index], self.augment_rng, self.stretch)
        valid = np.tile(mask, (2, 1))
        v2 = np.tile(v, 2)
        clean, fitted, _ = select(self.gains, x, valid, v2)
        return tuple(torch.from_numpy(a) for a in (
            clean, valid, v2, np.tile(NAMES[t], 2).astype(np.float32),
            np.tile(m, 2), fitted, truth))


def masks(count):
    """All combinations hiding the target, or all five when count is five."""
    indices = tuple(combinations(range(sp.K-1), count)) if count != sp.K else ((),)
    for choice in indices:
        m = np.ones((sp.K, sp.K), bool) if count == sp.K else np.zeros_like(FIVE)
        if choice:
            m[np.arange(sp.K)[:, None], OTHERS[:, choice]] = True
        yield m


def predict(d, gains, model, cases, mask, *, observations=None):
    s, m, t, v, z, _ = cases.T
    if observations is None:
        observations = d.x[s, z]
    if observations.shape != (len(cases), sp.K, sp.N):
        raise ValueError("Expected one set of deviations per case")
    observed, fixed, mean = select(gains, np.asarray(observations, np.float32), mask, v)
    base = d.population[m, t, v]
    result = dict(population=base, additive=base+.6*sp.SIGMA*mean, scalar=base+sp.SIGMA*fixed)
    if model is not None:
        delta = []
        model.eval()
        with torch.inference_mode():
            x = [torch.tensor(a) for a in (observed, mask, v, NAMES[t].astype(np.float32), m)]
            for batch in zip(*(a.split(1024) for a in x)):
                delta.append(model(*batch).numpy())
        result["learned"] = base+sp.SIGMA*(fixed+np.concatenate(delta))
    bound = {}
    for k, x in result.items():
        q = sp.bound(x)
        bound[k] = q-q.mean(-1, keepdims=True)
    return bound


def spread(y, boundaries):
    """Average channelwise standard deviation across competing source registers."""
    n = np.diff(np.r_[boundaries, len(y)])[:, None]
    if (n < 2).any():
        raise ValueError("Every comparison requires two source registers")
    mu = np.add.reduceat(y, boundaries, axis=0)/n
    err = (y-np.repeat(mu, n[:, 0], axis=0))**2
    return float(np.sqrt(np.add.reduceat(err, boundaries, axis=0)/n).mean()*DB)


def metrics(d, cases, y, *, gallery=None):
    s, m, t, v, z, _ = cases.T
    boundaries = np.r_[0, 1+np.flatnonzero((np.diff(cases[:, :4], axis=0) != 0).any(1))]
    order = np.arange(len(v))
    real = d.real[s, m, t]
    diff = abs(y[:, None]-real).mean(-1)
    own = diff[order, v]
    diff[order, v] = np.inf
    values = dict(mae_db=float(np.mean(own)*DB), source_sd_db=spread(y, boundaries),
                  vowel=float((own < diff.min(-1)).mean()))
    if gallery is not None:
        # Fixed note, prompted technique and vowel. Other singers come only
        # from the training gallery. A query singer is never its own distractor.
        if len(set(s)) != 1:
            raise ValueError("Score each singer independently")
        name = d.panel.names[s[0]]
        same = np.array([a != name and a.startswith("female") == name.startswith("female")
                         for a in gallery.names])
        rivals = gallery.query[same][..., :sp.N]
        seen = gallery.count[same, 1].min(-1) > 0
        distance = abs(y[None]-rivals[:, m, t, v]).mean(-1)
        available = seen[:, m, t]
        competitors = available.sum(0)
        use = competitors > 0
        beating = ((distance > own[None]) & available).sum(0)
        if not use.any():
            raise ValueError("No identity distractors at matching pitches")
        values.update(identity=float((beating[use]/competitors[use]).mean()),
                      top1=float((beating[use] == competitors[use]).mean()),
                      chance=float((1/(1+competitors[use])).mean()), compared=int(use.sum()))
    return values


def evaluate(d, gains, model, *, gallery=None, counts=(4,), modes=(0,)):
    report = {}
    for count in counts:
        result = {}
        for j, name in enumerate(d.panel.names):
            cases = d.episodes[(d.episodes[:, 0] == j) & np.isin(d.episodes[:, 1], modes)]
            if not len(cases):
                raise ValueError(f"No complete query grid for {name}")
            by_arm = {}
            for pattern in masks(count):
                batch = predict(d, gains, model, cases, pattern[cases[:, 3]])
                for k, y in batch.items():
                    row = metrics(d, cases, y, gallery=gallery)
                    by_arm.setdefault(k, []).append(row)
            result[name] = {}
            for k, parts in by_arm.items():
                summary = {key:float(np.mean([p[key] for p in parts])) for key in parts[0] if key != "compared"}
                summary["queries"] = len(parts)*len(cases)
                if "compared" in parts[0]:
                    summary["compared"] = sum(p["compared"] for p in parts)
                result[name][k] = summary
        overall = {}
        for k, summary in next(iter(result.values())).items():
            overall[k] = {key:(sum(row[k][key] for row in result.values()) if key in ("queries", "compared")
                               else float(np.mean([row[k][key] for row in result.values()]))) for key in summary}
        report[str(count)] = dict(singers=result, macro=overall)
    return report
