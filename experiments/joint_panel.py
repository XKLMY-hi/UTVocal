"""Independent reference and query windows for the aligned Japanese study.

The classifier for one query song uses the other songs in that evaluation
split. It never sees the support bank. Its answer is a diagnostic, not an
input to the acoustic model or an estimate of listening preference.
"""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from experiments import acoustic_diagnostics as diag, aligned_cache as cache, joint_examples as ex
from experiments import joint_objective as jo
from utvocal import analysis_v2 as ac
from utvocal.dsp import SR, HOP
from utvocal.joint import tract as tr


COMMON_NOTES = (60, 63)


def windows(row):
    """Stable central 60%, max 100 ms and min 40 ms. Include every annotated vowel."""
    centers = (np.arange(len(row.frames))+.5)*HOP
    result = []
    for p in row.phones:
        if p.symbol not in tuple(tr.VOWELS):
            continue
        middle = (p.start+p.stop)*.5
        radius = min(.05*SR, .30*(p.stop-p.start))
        a, b = centers.searchsorted([middle-radius, middle+radius])
        part = row.frames[a:b]
        if (len(part) >= 8 and part[:, ac.STRENGTH].min() >= .80
                and part[:, ac.LEVEL].min() >= np.log(.008)/5):
            result.append((tr.VOWELS.index(p.symbol), int(a), int(b)))
    return result


def gallery(songs, labels, notes, shapes):
    """Leave the entire query song out of its independent five-choice gallery."""
    songs, labels, notes = map(np.asarray, (songs, labels, notes))
    if (not len(labels) or songs.shape != labels.shape or notes.shape != labels.shape
            or shapes.shape != (len(labels), tr.N)):
        raise ValueError("Need paired targets and labels")
    result = np.zeros((len(notes), tr.K, tr.N))
    for key in sorted(set(songs)):
        test = songs == key
        values = np.unique(notes[test])
        for v in range(tr.K):
            select = ~test & (labels == v)
            if not select.any():
                raise ValueError("No independent vowel templates for this song")
            weight = np.exp(-.5*((values[:, None]-notes[select][None])/2.)**2)+.003
            candidates = (weight@shapes[select])/weight.sum(1, keepdims=True)
            result[test, v] = candidates[np.searchsorted(values, notes[test])]
    return result


def by_song(songs, values):
    return {k:float(values[songs == k].mean()) for k in sorted(set(songs.tolist()))}


@dataclass(frozen=True)
class Output:
    shapes: np.ndarray
    active: np.ndarray
    frames: dict


class Panel:
    def __init__(self, rows):
        self.rows = [ex.example(r) for r in rows]
        names = {x.singer for x in rows}
        splits = {x.split for x in rows}
        if (len(names) != 1 or len(splits) != 1 or "train" in splits
                or len({r.key for r in rows}) != len(rows)):
            raise ValueError("Expected distinct evaluation clips for one singer, one split")
        self.singer = next(iter(names))
        self.windows = {r.key:windows(r) for r in rows}
        self.songs = np.array([r.song for r in self.rows for _ in self.windows[r.key]])
        self.labels = np.array([v for r in self.rows for v, _, _ in self.windows[r.key]])
        self.notes = np.array([r.sequence.midi[(a+b)//2] for r in self.rows for _, a, b in self.windows[r.key]])
        self.true = self.extract({r.key:r.frames for r in self.rows})
        self.gallery = gallery(self.songs, self.labels, self.notes, self.true.shapes)
        self.recorded = self.classify(self.true)

    def extract(self, estimates):
        if set(estimates) != set(self.windows):
            raise ValueError("Different recording inventory")
        frames = defaultdict(list)
        collected = []
        for row in self.rows:
            y = estimates[row.key]
            group = self.windows[row.key]
            if group:
                collected.append(diag.features(y, group))
            frames[row.song].append((row.frames, y, row.sequence.state))
        stats = {k:jo.measure(*(np.concatenate(values) for values in zip(*parts, strict=True)))
                 for k, parts in frames.items()}
        return Output(*(np.concatenate(v) for v in zip(*collected, strict=True)), stats)

    def classify(self, output):
        return diag.retrieve(output.shapes, output.active, self.gallery)

    def measure(self, output):
        error = abs(output.shapes-self.true.shapes).mean(-1)*tr.DB
        pred = self.classify(output)
        stats = by_song(self.songs, error)
        result = dict(window_db=float(np.mean(list(stats.values()))),
                      windows_by_song=stats, all=diag.compare_labels(self.labels, self.recorded, pred))
        for name, mask in (("low", self.notes < 60), ("overlap", (self.notes >= 60) & (self.notes <= 66)),
                           ("high", self.notes >= 69)):
            result[name] = diag.compare_labels(self.labels[mask], self.recorded[mask], pred[mask])
        if output.frames:
            result.update(metrics=jo.aggregate({self.singer:output.frames})[self.singer], by_song=output.frames)
        return result

    def predict(self, model, profile=None, *, learned=True):
        if profile is not None and profile.singer == self.singer and any(
                row.song in profile.songs for row in self.rows):
            raise ValueError("Overlapping reference song")
        bank = None if profile is None else profile.bank
        return self.extract({r.key:model.predict(r.sequence, bank, learned=learned) for r in self.rows})

    def masked(self, model, hidden):
        """Forecast every query vowel from four others. Never change the query grid."""
        if len(hidden) != tr.K or any(p.counts[v] != 0 or p.singer != self.singer for v, p in enumerate(hidden)):
            raise ValueError("Need independently masked profiles for the query singer")
        estimates = [self.predict(model, p) for p in hidden]
        rows = np.arange(len(self.labels))
        return Output(np.stack([x.shapes for x in estimates])[self.labels, rows],
                      np.stack([x.active for x in estimates])[self.labels, rows], {})


def ablations(panel, model, support, hidden, layers):
    result = dict(full=panel.measure(panel.predict(model, support)),
                  fixed_only=panel.measure(panel.predict(model, support, learned=False)))
    if model.model.mode == "bare":
        return result
    result["no_bank"] = panel.measure(panel.predict(model))
    result["missing"] = panel.measure(panel.masked(model, hidden))
    groups = defaultdict(list)
    for who, items in layers.items():
        for note, profile in items.items():
            output = panel.predict(model, profile)
            groups[who].append((note, output))
    ours = groups[panel.singer]
    if any([n for n, _ in g] != list(COMMON_NOTES) for g in groups.values()):
        raise ValueError("Require common measured reference registers")

    def summarize(source):
        estimates = np.stack([x.shapes for _, x in source])
        losses = abs(estimates-panel.true.shapes).mean(-1)*tr.DB
        errors = by_song(panel.songs, losses.mean(0))
        hits = [int((panel.classify(x) == panel.labels).sum()) for _, x in source]
        return dict(mae_db=float(np.mean(list(errors.values()))), by_song=errors, correct=hits,
                    total=len(panel.labels)*len(source), std_db=float(estimates.std(0).mean()*tr.DB))

    result["layers"] = {s:summarize(g) for s, g in groups.items()}
    paired = {}
    for singer, rival in groups.items():
        if singer == panel.singer:
            continue
        # Fixed query audio, identical nominal reference and query registers.
        differences = np.stack([abs(b.shapes-panel.true.shapes).mean(-1)-abs(a.shapes-panel.true.shapes).mean(-1)
                                for (_, a), (_, b) in zip(ours, rival, strict=True)])*tr.DB
        overlap = (panel.notes >= 60) & (panel.notes <= 66)
        winners = (differences > 0.)+.5*(differences == 0.)
        paired[singer] = dict(votes=differences.size, win=float(winners.mean()),
                              advantage_db=float(differences.mean()), overlap_votes=int(overlap.sum()*len(ours)),
                              overlap_win=float(winners[:, overlap].mean()) if overlap.any() else None)
    result["swap"] = paired
    return result


def load(root, singer, projection, split):
    if singer not in ex.TRAIN+ex.EVALUATION or split not in ("valid", "test"):
        raise ValueError("Unknown evaluation group")
    data = root/singer
    observations = [w for row in cache.read(data, singer, "train") for w in ex.fd.measurements(row)]
    support = ex.profile(projection, observations)
    masks = tuple(ex.profile(projection, observations, hidden=v, name="omit-"+tr.VOWELS[v]) for v in range(tr.K))
    layers = {note:ex.profile(projection, ex.single_layer(observations, note), name="layer-"+str(note))
              for note in COMMON_NOTES}
    panel = Panel(list(cache.read(data, singer, split)))
    return panel, support, masks, layers
