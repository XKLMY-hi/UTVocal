import copy
import unittest

import numpy as np

from experiments import original_reference as ref
from experiments import compare_vowels_v2 as panel, worldline_reference as world
from experiments import engine_summary as combined


def measurements():
    row = dict(layer="X", midi=61, ctx="k", label=0, alias="k", sha256="f"*64, start=3, stop=20000, pre=2100)
    actual = dict(hit=True, pred=0, margin_db=1., own_db=2.)
    def result(names):
        data = dict(row, pitch={}, prediction={"raw":actual})
        for k in panel.SHIFTS:
            for name in names:
                signal = name+"/"+str(k)
                flag = name == "v2"
                data["pitch"][signal] = dict(frames=7, detected=7, within_50=6+int(flag), octave_errors=0)
                for mode in ("own", "raw"):
                    data["prediction"][signal+"/"+mode] = dict(actual, hit=flag, pred=0 if flag else 1)
        return dict(panel="ksnm", templates=[], cases=[data], summary=panel.summarize([data]))
    baseline = result(["original"])
    baseline.update(engine="UTAU resampler.exe", engine_sha256=ref.ORIGINAL)
    return baseline, result(["v1", "v2"]), result(["worldline"])


class OriginalTests(unittest.TestCase):
    def test_moving_classes_and_paired_changes(self):
        values = []
        for predictions in ((0, 0, 0), (1, 0, 0), (0, 0, 2), (1, 1, 1), (-1, -1, -1)):
            values.append({s:{"raw":{"pred":q,"hit":q == 0}}
                           for s, q in zip(panel.SHIFTS, predictions, strict=True)})
        summary = combined.movement(values, "raw")
        self.assertEqual(summary, {"all_correct":1, "stable_response":2, "down_lost":1, "up_lost":1})
        self.assertEqual(combined.transition([False, True, True], [True, True, False]),
                         {"improved":1, "regressed":1})
        with self.assertRaises(ValueError):
            combined.transition([False], [])
        with self.assertRaises(ValueError):
            combined.join({"a":1}, {}, {})
        with self.assertRaises(ValueError):
            combined.aggregate([])

    def test_no_bank_filenames_or_commands(self):
        item = dict(start_sample=4410, end_sample=35280, consonant_ms=72.3,
                    wav="bad command.wav", alias="unsafe flags")
        args = ref.arguments(item, 44100, 61, 24000)
        self.assertEqual(args[:5], ["input.wav", "tone61.wav", "C#4", "100", ""])
        self.assertEqual(list(map(float, args[5:9])), [100., 500., 72.3, -700.])
        self.assertEqual(args[9:], ["100", "0", "!120", "AA"])
        for bad in [(48000, 60, 24000), (44100, 130, 42), (44100, 20, 0)]:
            with self.assertRaises(ValueError):
                ref.arguments(item, *bad)

    def test_trim_extra_millisecond_no_padding(self):
        native = np.sin(2*np.pi*220.*np.arange(22094)/44100).astype(np.float32)
        self.assertEqual(ref.align(native, 44100, 24000).shape, (24000,))
        for x, rate in ((native[:-50], 44100), (native, 48000), (native[:, None], 44100),
                        (np.r_[native, native[:50]], 44100), (native*np.nan, 44100)):
            with self.assertRaises(ValueError):
                ref.align(x, rate, 24000)

    def test_original_and_worldline_keep_distinct_engine_keys(self):
        before, after, host = measurements()
        stats = ref.compare(before, after)["0"]
        self.assertEqual(stats["pitch_utau"]["within_50"], 6)
        self.assertEqual(stats["pitch_candidate"]["within_50"], 7)
        self.assertEqual(stats["vowels"]["raw"]["utau"], 0)
        self.assertEqual(stats["vowels"]["raw"]["improved"], 1)
        self.assertIn("pitch_utvtu", world.pair(host, after)["0"])
        for condition in ("summary", "cases", "engine_sha256", "length"):
            broken = copy.deepcopy(before)
            if condition == "summary":
                broken["summary"]["pitch"]["original/0"]["within_50"] = 7
            elif condition == "cases":
                broken["cases"][0]["start"] += 1
            elif condition == "length":
                broken["cases"][0]["pitch"]["original/0"]["frames"] += 1
                broken["summary"] = panel.summarize(broken["cases"])
            else:
                broken["engine_sha256"] = "different"
            with self.assertRaises(ValueError):
                ref.compare(broken, after)
