"""Read-only numerical and integrity checks on a prepared training store."""
from collections import Counter, defaultdict
import hashlib
import json

import numpy as np

from .. import analysis_v2 as ac
from ..dsp import SR
from ..provenance import sha256
from . import corpus, features, sampling


def inspect_frames(row, params):
    p = params.reshape(-1, ac.CHANNELS)
    active = p[:, ac.ACTIVE]
    strength = p[:, ac.STRENGTH]
    if (not np.isfinite(p).all() or not np.isin(active, [0, 1]).all() or
            (strength < 0).any() or (strength > active).any() or
            (p[:, ac.PITCH][active == 0] != 0).any() or
            (row["mode"] == "material" and active.any()) or
            (abs(p[:, ac.PITCH]) > 3300).any() or (p[:, ac.FLAT] < 0).any() or
            (p[:, ac.FLAT] > 1.001).any() or (p[:, ac.ONSET] < 0).any() or
            p[:, ac.ENV].min() < -ac.LOG_SPAN/5-.0001 or p[:, ac.ENV].max() > .0001):
        raise ValueError("Invalid controls for "+row["id"])
    power = np.exp(p[:, ac.BANDS]*10).sum(-1)
    total = np.exp(p[:, ac.LEVEL]*10)
    if not np.allclose(power, total, rtol=.0001, atol=2e-11):
        raise ValueError("Band and full-frame energy disagree for "+row["id"])


def high_band(wave):
    # Four windows at fixed relative positions per recording. Source rate
    # and measured energy are different properties. Resampling adds no labels.
    n = 4096
    offset = np.rint(np.linspace(0, len(wave)-n, 6)[1:-1]).astype(int)
    slices = np.stack([wave[i:i+n] for i in offset])
    window = np.hanning(n)
    f = np.fft.rfftfreq(n, 1/SR)
    power = abs(np.fft.rfft(slices*window))**2
    levels = power.sum(-1)
    active = levels > n*np.sum(window**2)*.001**2/2
    values = {}
    for a, b in ((16000, 20000), (20000, 22050), (22050, 24000)):
        e = power[:, (f>=a) & (f<b)].sum(-1)
        values[f"{a}-{b}"] = (10*np.log10((e[active]+1e-20)/levels[active])).tolist()
    return values


def summarize(meta, blocks):
    groups = defaultdict(list)
    for row in meta["items"]:
        groups[row["split"], row["family"].split("/")[0]].append(row)
    result = {}
    for (split, source), rows in sorted(groups.items()):
        eligible = [r for r in rows if sampling.eligible(r, blocks)]
        result[f"{split}/{source}"] = dict(
            items=len(rows), families=len({r["family"] for r in rows}), eligible=len(eligible),
            seconds=.02*sum(r["blocks"] for r in rows), eligible_seconds=.02*sum(r["blocks"] for r in eligible),
            clipped=sum(r["rail_fraction"] > .001 for r in rows), short=sum(r["blocks"] < blocks for r in rows),
            rates=Counter(r["rate"] for r in rows))
    return result


def check(data, controls, *, blocks, full):
    # Single sequential hash pass per file, including each individual PCM record.
    meta, pcm, frames = features.load(data, controls, full=full, verify=False)
    table = json.loads((controls/"features.json").read_text(encoding="utf8"))
    version = features.extractor(table)
    n = len(meta["items"])
    if len(table["stats"]) != n:
        raise ValueError("Missing per-record controls")
    for role in ("train", "valid", "test"):
        sampling.Sampler(meta, pcm, frames, split=role, blocks=blocks, seed=0)
    report = dict(corpus=sha256(data/"corpus.json"), features=sha256(controls/"features.json"),
                  blocks=blocks, full=full, groups=summarize(meta, blocks), n=n, analysis=version,
                  exclusions=Counter(r["reason"] for r in meta["exclusions"]))
    digest = hashlib.sha256()
    seen, verified = {}, 0
    levels = defaultdict(lambda:defaultdict(list))
    for i, row in enumerate(meta["items"]):
        source = row["family"].split("/")[0]
        sl = slice(row["start"], row["start"]+row["blocks"])
        wave = pcm[sl].reshape(-1)
        digest.update(wave)
        if hashlib.sha256(wave).hexdigest() != row["pcm_sha256"] or not np.isfinite(wave).all():
            raise ValueError("PCM record mismatch for "+row["id"])
        if not 0. <= row["rail_fraction"] <= 1. or abs(wave).max() > .8001:
            raise ValueError("Invalid level for "+row["id"])
        # Aligned half-second windows. Exclude silence. This is not an
        # acoustic fingerprint for transformed or partially overlapping songs.
        for j in range(0, len(wave)-SR//2+1, SR//2):
            portion = wave[j:j+SR//2]
            if abs(portion).max() < .001:
                continue
            h = hashlib.blake2s(portion, digest_size=16).digest()
            if seen.setdefault(h, row["split"]) != row["split"]:
                raise ValueError("Identical non-silent 500 ms window shared between roles")
            verified += 1
        if row["split"] == "train" and sampling.eligible(row, blocks):
            for band, vals in high_band(wave).items():
                levels[source][band].extend(vals)
        if i % 500 == 499:
            print("PCM", i+1, "/", n, flush=True)
    if digest.hexdigest() != meta["pcm_sha256"]:
        raise ValueError("PCM digest mismatch")
    report["active_half_seconds"] = verified
    report["unique_windows"] = len(seen)
    report["high_band_train"] = {source: {band:dict(
        windows=len(vals), over_minus_60_db=sum(v > -60 for v in vals),
        median_db=float(np.median(vals)) if vals else None,
        p90_db=float(np.percentile(vals, 90)) if vals else None) for band,vals in bands.items()}
        for source,bands in levels.items()}
    digest = hashlib.sha256()
    activity = defaultdict(Counter)
    first = set()
    for i, (row, stats) in enumerate(zip(meta["items"], table["stats"], strict=True)):
        sl = slice(row["start"], row["start"]+row["blocks"])
        arr = frames[sl]
        digest.update(arr)
        inspect_frames(row, arr)
        p = arr.reshape(-1, ac.CHANNELS)
        if (row["id"] != stats["id"] or abs(stats["voiced"]-p[:, ac.ACTIVE].mean()) > 1e-5
                or abs(stats["periodic"]-p[:, ac.STRENGTH].mean()) > 1e-5):
            raise ValueError("Misaligned analysis statistics")
        if row["split"] == "train" and sampling.eligible(row, blocks):
            counts = activity[row["family"].split("/")[0]]
            counts.update(frames=len(p), quiet=int((p[:, ac.LEVEL] < np.log(.001)/5).sum()),
                          active=int(p[:, ac.ACTIVE].sum()), strong=int((p[:, ac.STRENGTH] > .95).sum()))
        if row["family"] not in first:
            # Verify waveform to frame alignment without training on or scoring any test unit.
            expected = ac.analyze(pcm[sl].reshape(-1), row["mode"], version=version)
            if not np.allclose(expected, p, rtol=1e-5, atol=2e-4):
                raise ValueError("Feature replay differs for "+row["id"])
            first.add(row["family"])
    if digest.hexdigest() != table["features_sha256"]:
        raise ValueError("Feature digest mismatch")
    report["families_replayed"] = len(first)
    report["activity_train"] = dict(activity)
    return report
