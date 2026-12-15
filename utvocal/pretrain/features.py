"""Precompute aligned controls. Parallel workers never change corpus order."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from .. import analysis_v2 as analysis
from .. import periodicity
from ..provenance import sha256
from . import corpus


def ordered_map(function, items, workers):
    """Limit in-flight windows on older Python versions without map(buffersize=...)."""
    if not 1 <= workers <= 16:
        raise ValueError("Use between one and sixteen workers")
    with ThreadPoolExecutor(workers) as executor:
        queue = deque()
        for item in items:
            queue.append(executor.submit(function, item))
            if len(queue) >= 2*workers:
                yield queue.popleft().result()
        while queue:
            yield queue.popleft().result()


def build(folder, out, workers=2, *, version=analysis.VERSION):
    if version not in analysis.VERSIONS:
        raise ValueError("Unknown feature extraction version")
    if out.exists():
        raise ValueError("Use a new feature directory")
    meta, samples = corpus.load(folder)
    out.mkdir(parents=True)
    feature_path = out/"frames.f32"

    def process(row):
        start = row["start"]
        x = samples[start:start+row["blocks"]].reshape(-1)
        params = analysis.analyze(x, row["mode"], version=version)
        return params, dict(id=row["id"], voiced=float(params[:, analysis.ACTIVE].mean()),
                            periodic=float(params[:, analysis.STRENGTH].mean()),
                            quiet=float(np.mean(params[:, analysis.LEVEL] < np.log(.001)/5)))

    stats = []
    with feature_path.open("xb") as f:
        for params, measures in ordered_map(process, meta["items"], workers):
            f.write(params.astype("<f4", copy=False).tobytes())
            stats.append(measures)
            if len(stats) % 100 == 0:
                print(len(stats), "/", len(meta["items"]), flush=True)
    info = dict(format=version, analysis_sha256=sha256(Path(analysis.__file__)),
                periodicity_sha256=sha256(Path(periodicity.__file__)),
                corpus_sha256=sha256(folder/"corpus.json"), features_sha256=sha256(feature_path),
                channels=analysis.CHANNELS, frames=meta["blocks"]*4, stats=stats)
    with (out/"features.json").open("x", encoding="utf8", newline="\n") as f:
        json.dump(info, f, indent=2, allow_nan=False)
    print(info["frames"], "frames", info["features_sha256"])
    return info


def extractor(info):
    """Match either the original single-file extractor or both current modules."""
    v = info["format"]
    if v not in analysis.VERSIONS:
        raise ValueError("Unknown analysis version")
    if (v==analysis.VERSION and "periodicity_sha256" not in info and
            info["analysis_sha256"]=="126c128697151c3343401897252b1a7521d1c15b670f703eb73c6df6567787f5"):
        return v
    if (info["analysis_sha256"]!=sha256(Path(analysis.__file__))
            or info.get("periodicity_sha256")!=sha256(Path(periodicity.__file__))):
        raise ValueError("Feature extractor digest mismatch")
    return v


def load(folder, controls, *, verify=True, full=False, version=None):
    meta, samples = corpus.load(folder, verify=verify, full=full)
    info = json.loads((controls/"features.json").read_text(encoding="utf8"))
    n = analysis.CHANNELS
    path = controls/"frames.f32"
    actual = extractor(info)
    if ((version is not None and version!=actual) or info["corpus_sha256"] != sha256(folder/"corpus.json")
            or info["frames"] != meta["blocks"]*4 or info["channels"] != n
            or path.stat().st_size != meta["blocks"]*4*n*4
            or (verify and sha256(path) != info["features_sha256"])):
        raise ValueError("Features, extractor and corpus must agree")
    frames = np.memmap(path, mode="r", dtype="<f4", shape=(meta["blocks"], 4, n))
    return meta, samples, frames
