"""Offline unit checks for a proposed UTvTU bridge, without loading UTvTU or a model.

Run with python experiments/utvtu_timeline.py. Requires numpy and scipy.
The production C# adapter should use the project's TimeAxis and AudioSettings.
"""
import unittest

import numpy as np
from scipy.signal import resample_poly


def sample_pitch(host_cents, tick_start, tempo_ticks, bpms, frame_count):
    """Return phrase-relative ticks and model cents for each 5 ms frame center.

    tick_start is the negative lead-in relative to the phrase. The first tempo
    starts at tick zero and extends back over the lead-in in this fixture.
    """
    ms_per_tick = 60000 / (480 * np.asarray(bpms))
    boundaries = np.r_[0, np.cumsum(np.diff(tempo_ticks) * ms_per_tick[:-1])]
    times = tick_start * ms_per_tick[0] + (np.arange(frame_count) + 0.5) * 5
    sections = np.maximum(0, np.searchsorted(boundaries, times, side="right") - 1)
    ticks = (np.asarray(tempo_ticks)[sections]
             + (times - boundaries[sections]) / ms_per_tick[sections])
    grid = tick_start + np.arange(len(host_cents)) * 5
    return ticks, np.interp(ticks, grid, host_cents) - 6900.0


class TimelineTests(unittest.TestCase):
    def test_tempo_change_with_leading(self):
        # 100 ms lead, then 4 beats at 120 BPM and 4 at 80 BPM (5 s).
        grid = np.arange(-96, 3840 + 5, 5)
        ticks, cents = sample_pitch(6900 + grid * 0.1, -96, [0, 1920],
                                    [120, 80], 1020)
        np.testing.assert_allclose(ticks[[0, 20, 419, 420, -1]],
                                   [-93.6, 2.4, 1917.6, 1921.6, 3838.4])
        np.testing.assert_allclose(cents, ticks * 0.1, atol=1e-9)

    def test_editable_pitch_units(self):
        for midi in (60, 69, 72):
            _, cents = sample_pitch([midi * 100] * 100, 0, [0], [120], 90)
            np.testing.assert_allclose(69 + cents / 100, midi)
            np.testing.assert_allclose(440 * np.exp2(cents / 1200),
                                       440 * 2 ** ((midi - 69) / 12))

    def test_host_playback_length_and_onset(self):
        # No model inference. A marker at the tempo change must stay at 2 s.
        source = np.zeros(240000, dtype=np.float32)
        source[96000] = 1
        host = resample_poly(source, 147, 160)
        self.assertEqual(len(host), 220500)
        self.assertEqual(int(np.argmax(np.abs(host))), 88200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
