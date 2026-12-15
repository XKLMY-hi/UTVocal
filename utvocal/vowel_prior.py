"""Small-sample prior for a withheld vowel, calibrated without query voices.

The final feature axis uses utvocal.analysis_v2.ENV. Input order is "aiueo".
The fitted model retains means and second moments, not per-singer templates.
"""

import numpy as np

from .timbre import centered, transfer


VOWELS = "aiueo"


class VowelPrior:
    """Population envelope plus a deviation inferred from *other* vowels.

    Calibration shape [singers, registers, 5 vowels, 32 knots]. Use independent
    singers, with a complete rectangular reference grid, not query recordings.
    """

    def __init__(self, midi, calibration):
        grid = np.array(midi, dtype=np.float64, copy=True)
        x = centered(calibration)
        if (grid.ndim != 1 or grid.size < 2 or not np.isfinite(grid).all()
                or not (np.diff(grid) > 0).all() or x.ndim != 4 or len(x) < 3
                or x.shape[1:3] != (grid.size, len(VOWELS))):
            raise ValueError("Expected at least 3 complete calibration voices and 2 increasing pitches")
        self.midi = grid
        self.mean = x.mean(axis=0)
        # Demeaning all singers is equivalent to leaving one out here: the
        # latter scales all deviations (and both normal equations) equally.
        d = x-self.mean
        source, query = np.where(~np.eye(grid.size, dtype=bool))
        a = d[:, source].transpose(0, 1, 3, 2).reshape(-1, len(VOWELS))
        b = d[:, query].transpose(0, 1, 3, 2).reshape(a.shape)
        self.gram = (a.T @ a)/len(a)
        self.cross = (a.T @ b)/len(a)

    def templates(self, midi):
        """Interpolate only within calibration coverage. No silent extrapolation."""
        notes = np.asarray(midi, dtype=np.float64)
        if (not np.isfinite(notes).all() or (notes < self.midi[0]).any()
                or (notes > self.midi[-1]).any()):
            raise ValueError("Pitch outside calibration grid")
        right = np.searchsorted(self.midi, notes, side="right").clip(1, len(self.midi)-1)
        left = right-1
        t = ((notes-self.midi[left])/(self.midi[right]-self.midi[left]))[..., None, None]
        return (1-t)*self.mean[left]+t*self.mean[right]

    def gain(self, count):
        """LOSO scalar for an average of count distinct vowels, averaged over all masks."""
        if count not in range(1, len(VOWELS)):
            raise ValueError("Need 1 to 4 different supporting vowels")
        n = len(VOWELS)
        same = self.gram.trace()/n
        other = (self.gram.sum()-self.gram.trace())/(n*(n-1))
        useful = (self.cross.sum()-self.cross.trace())/(n*(n-1))
        variance = (same+(count-1)*other)/count
        return float(np.clip(useful/max(variance, 1e-12), 0., 1.))

    def weights(self, seen, target, method="ridge"):
        """One coefficient per supplied vowel, in input order. Never use the target."""
        if (not isinstance(seen, str) or not seen or len(set(seen)) != len(seen)
                or not set(seen).issubset(VOWELS) or target not in tuple(VOWELS)
                or target in seen):
            raise ValueError("Supply unique vowels distinct from the requested vowel")
        n = len(seen)
        if method == "fixed":
            return np.full(n, self.gain(4)/n)
        if method == "population":
            return np.zeros(n)
        pooled = np.full(n, self.gain(n)/n)
        if method == "pooled":
            return pooled
        if method != "ridge":
            raise ValueError("Unknown vowel transfer method")
        idx = [VOWELS.index(v) for v in seen]
        g = self.gram[np.ix_(idx, idx)]
        c = self.cross[idx, VOWELS.index(target)]
        # Shrink toward uniform weights rather than erasing a shared deviation.
        penalty = max(.25*g.trace()/n, 1e-12)
        return np.linalg.solve(g+penalty*np.eye(n), c+penalty*pooled)

    def predict(self, envelopes, seen, source_midi, target, requested_midi, *, method="ridge"):
        """Transfer from one register. Leading batch dimensions may broadcast.

        'envelopes' must already exclude the held-out vowel. Supply one curve
        per observed vowel in the same order as 'seen'. No survey of the rest
        of the target voice is needed for normalization.
        """
        coeff = self.weights(seen, target, method)
        x = centered(envelopes)
        if x.ndim < 2 or x.shape[-2] != len(seen):
            raise ValueError("Expected exactly one envelope per observed vowel")
        source = self.templates(source_midi)[..., [VOWELS.index(v) for v in seen], :]
        signature = ((x-source)*coeff[:, None]).sum(-2)
        mean = self.templates(requested_midi)[..., VOWELS.index(target), :]
        return transfer(mean, signature, 1.)
