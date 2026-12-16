"""Independent Japanese note sequences. Never derive a score clock from a performance.

NIT uses the first CV in each written event, as in the original score study.
PJS uses MIDI timing and XML lyrics only for identical sequences of pitches.
"""
from collections import Counter
import zipfile

import numpy as np

from experiments import fit_attacks, performance_data
from utvocal import acoustic as am, japanese, performance as perf
from utvocal.articulation import Mora
from utvocal.dsp import HOP, SR
from utvocal.joint import pjs, sequence as seq


EXTRA = {"しぇ":("sh", "e"), "じぇ":("j", "e"), "ちぇ":("ch", "e"), "うぉ":("w", "o")}


def moras(notes, lyrics):
    """Model the main CV only, reporting trailing closures omitted from the score."""
    flags = Counter()
    units = []
    for n, word in zip(notes, lyrics, strict=True):
        label = word.strip().replace("－", "ー")
        if label == "ー":
            if not units:
                raise ValueError("A continuation needs a written predecessor")
            initial, nucleus = "", units[-1].nucleus
            flags["continuations"] += 1
        else:
            if label.endswith("っ"):
                flags["unmodeled_closures"] += 1
                label = label[:-1]
            if label.endswith("ー"):
                flags["length_marks"] += 1
                label = label[:-1]
            pair = EXTRA.get(label) or japanese.phones(label)
            if pair is None:
                raise ValueError(f"Unexpected PJS spelling {word!r}")
            initial, nucleus = pair
        units.append(Mora(n.start, n.stop, int(n.midi), initial, nucleus))
    return tuple(units), dict(flags)


def pjs_inputs(path, split):
    release, _ = pjs.verified(path)
    scores, diagnostics = {}, {}
    with zipfile.ZipFile(release) as z:
        for k in pjs.KEYS:
            if pjs.SPLIT[k] != split:
                continue
            root = f"{pjs.NAME}/{k}/{k}"
            notes, lyrics, _ = pjs.score(k, z.read(root+".mid"), z.read(root+".musicxml"))
            if lyrics is None:
                diagnostics[k] = dict(excluded="pitch_mismatch")
            else:
                scores[k], diagnostics[k] = moras(notes, lyrics)
    return scores, diagnostics


def nit_inputs(path, split):
    scores, diagnostics = {}, {}
    for song in performance_data.read(path, split):
        grouped = fit_attacks.attacks(song)
        scores[song.key] = grouped.items
        diagnostics[song.key] = dict(multiple_nuclei=int(grouped.multi))
    return scores, diagnostics


def design(items, timing, tuner):
    """Derive output length and pitch from the musical sequence alone."""
    marks = timing.predict(items)
    lead = int((max(0, -int(marks[0, 0]))+HOP-1)//HOP*HOP)
    length = (items[-1].end+SR//5+HOP-1)//HOP*HOP
    plan = am.design(items, marks, length, lead=lead, tuner=tuner)
    sequence = seq.proposed(items, marks, length, lead=lead)
    spans, nuclei = perf.segments(items, marks)
    if not np.array_equal(sequence.on, plan.on):
        raise ValueError("Different score clocks")
    return plan, sequence, spans, nuclei


def match(frames, lead, n):
    """Align the generated signal to the scoring grid, without modifying input timing."""
    if lead < 0 or lead%HOP or n < 1:
        raise ValueError("Expected an integral number of alignment frames")
    p = frames[lead//HOP:lead//HOP+n]
    if len(p) < n:
        silent = np.zeros((n-len(p), frames.shape[1]), dtype=frames.dtype)
        silent[:, am.ac.LEVEL] = np.log(1.e-6)/5
        silent[:, am.ac.BANDS] = np.log(1.e-12)/10
        p = np.concatenate((p, silent))
    return p
