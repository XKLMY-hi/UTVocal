"""Bound decoder memory by splitting at rests. Independent evaluation on real song clocks."""

import numpy as np
import torch

from experiments.check_pitch import track
from utvocal import analysis_v2 as ac, performance as perf
from utvocal.dsp import SR, HOP
from utvocal.joint import tract as tr


def ranges(spans, lead, n, maximum=4000):
    """Partition a song into groups of complete runs with four-frame block starts."""
    ab = np.asarray(spans)+lead
    if (ab.ndim != 2 or ab.shape[1] != 2 or len(ab) == 0 or ab[0,0] < 0 or ab[-1,1] > n*HOP
            or (ab[:,1] <= ab[:,0]).any() or (ab[1:,0] < ab[:-1,1]).any() or maximum < 4):
        raise ValueError("Invalid connected intervals")
    # Expand runs outward to integral 20 ms blocks. Only split in a silent gap.
    quantum = 4*HOP
    starts = ab[:,0]//quantum*4
    stops = np.minimum(n, (ab[:,1]+quantum-1)//quantum*4)
    first, last = int(starts[0]), int(stops[0])
    parts = []
    for a,b in zip(starts[1:],stops[1:],strict=True):
        if b-first > maximum and a >= last:
            parts.append((first,last))
            first = int(a)
        last = int(b)
    parts.append((first,last))
    if any(b-a > maximum for a,b in parts):
        raise ValueError("A connected phrase is longer than the decoder budget")
    return parts


@torch.inference_mode()
def audio(pred, codec, texture, upper, oscillators, seed=421):
    """Within a block share the exact residual, pitch and seed across treatments."""
    N = len(pred.plan.pitch)
    if N*HOP != pred.plan.samples+pred.plan.lead or not oscillators:
        raise ValueError("Expected a whole-frame clock")
    waves = {name:np.zeros(N*HOP, dtype=np.float32) for name in oscillators}
    pieces = ranges(pred.spans, pred.plan.lead, N)
    original = codec.model.carrier
    try:
        for a,b in pieces:
            seed_block = (seed + a*23917) % 2**32
            p = torch.as_tensor(pred.controls[a:b], dtype=torch.float32, device=codec.device)[None]
            pitch = torch.as_tensor(pred.plan.pitch[a:b], dtype=torch.float32, device=codec.device)[None,:,None]
            codec.model.carrier = original
            spec = perf.residual(codec, p, texture, seed_block)
            spec = upper.apply(codec, p, spec, pitch)
            for key, carrier in oscillators.items():
                codec.model.carrier = carrier
                x = codec.render(spec, p, pitch, None, None, seed_block)[0].cpu().numpy()
                if not np.isfinite(x).all():
                    raise ValueError("Invalid generated audio")
                waves[key][a*HOP:b*HOP] = x
    finally:
        codec.model.carrier = original
    return {k:pred.gate(v) for k,v in waves.items()}, pieces


def align(wave, pred, frames):
    lead = pred.plan.lead
    if lead % HOP or len(wave) != pred.plan.samples+lead or frames < 1:
        raise ValueError("Invalid alignment")
    cut = wave[lead:lead+frames*HOP]
    return np.pad(cut, (0, frames*HOP-len(cut)))


def indices(windows, frames):
    if not windows or any(not 0 <= a < b <= frames or b-a < 3 for _,a,b in windows):
        raise ValueError("Expected nonempty labeled intervals")
    starts = np.cumsum([0]+[b-a for _,a,b in windows])
    indices = np.concatenate([np.arange(a,b) for _,a,b in windows])
    local = [(v,int(starts[i]),int(starts[i+1])) for i,(v,_,_) in enumerate(windows)]
    return indices, local


def analyze(x, rows):
    """Extract only frames used by scoring, with the real waveform on both sides."""
    if x.ndim != 1 or len(x)%HOP or len(rows) == 0 or rows.min() < 0 or rows.max() >= len(x)//HOP:
        raise ValueError("Bad measurement centers")
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x,(ac.WINDOW-HOP)//2), ac.WINDOW)[::HOP]
    return np.concatenate([ac.analyze_frames(frames[rows[i:i+512]], "auto", version=ac.REFINED)
                           for i in range(0, len(rows), 512)])


def motion(x, windows):
    shape = tr.zero_gain(x[:, ac.ENV])
    return np.asarray([np.mean(abs(shape[a+2:b]-shape[a:b-2]))*tr.DB for _,a,b in windows])


def evidence(x, windows, pred):
    """One independent 50 ms F0 reading per annotated vowel. Rejects remain misses."""
    centers = np.array([(a+b)*HOP//2 for _,a,b in windows], int)
    size = SR//20
    samples = np.lib.stride_tricks.sliding_window_view(np.pad(x,size//2), size)[centers]
    hz = track(samples.reshape(-1), max_hz=1200.)[::size//(2*HOP)]
    if len(hz) != len(windows):
        raise ValueError("Bad tracking clock")
    pos = (centers+pred.plan.lead)/HOP-.5
    target = np.interp(pos, np.arange(len(pred.plan.pitch)), pred.plan.pitch)
    inside = np.any((centers[:,None] >= pred.spans[None,:,0]) & (centers[:,None] < pred.spans[None,:,1]), axis=1)
    errors = abs(1200.*np.log2(hz/440.)-target)
    # A reference may hold over a written rest. Keep these misses in 'total'.
    return dict(total=len(hz), written=int(inside.sum()), detected=int(np.isfinite(hz).sum()),
                correct=int(((errors <= 50.) & inside).sum()),
                octave=int(((abs(errors-1200.) <= 50.) & inside).sum()))
