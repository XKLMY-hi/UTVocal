"""Keep the pre-existing NIT song partitions in multi-singer experiments."""

from itertools import groupby

import numpy as np

from ..pretrain import nitech
from .recordings import Note, Phone, Recording


CREDIT = nitech.CREDIT
IDS = np.random.default_rng(1821).permutation([s[-3:] for s in nitech.KEYS])
SPLIT = {str(k):("train" if i < 19 else "valid" if i < 25 else "test") for i, k in enumerate(IDS)}


def load(path):
    for stem, source, x, labels in nitech.load(path):
        key = stem[-3:]
        phones = tuple(Phone(l.symbol, l.start, l.stop) for l in labels)
        group = lambda l:(l.score_start, l.score_stop, l.midi)
        events = tuple(Note(a, b, m) for (a, b, m), _ in groupby(labels, key=group))
        row = Recording("nit", key, key, SPLIT[key], source, 48000, x, phones, events, "written", {})
        row.check()
        yield row
