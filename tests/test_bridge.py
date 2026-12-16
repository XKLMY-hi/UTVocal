import io
import unittest
from unittest.mock import patch

import numpy as np

from experiments.worker_probe import message, read
from utvocal import bridge, worker
from utvocal.articulation import CHANNELS, INITIALS, Timing
from utvocal.dsp import SR
from utvocal.score import Note, Score


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.score = Score((Note("か", 60, 0, SR//2), Note("a い", 66, SR, 2*SR)), 2*SR+147)
        self.phrase = bridge.serialize(self.score)

    def test_notes_and_negative_onset(self):
        self.assertEqual(bridge.parse(self.phrase), self.score)
        template = np.zeros((len(INITIALS), 2))
        template[INITIALS.index("k")] = [-80., 17.]
        model = Timing(np.zeros((CHANNELS, 2)), template)
        keep = bridge.editable(self.score, model, 3840)
        self.assertEqual(len(keep), 417)
        self.assertFalse(any(keep[:19]))
        self.assertTrue(all(keep[25:110]))
        self.assertFalse(any(keep[120:210]))
        self.assertTrue(all(keep[220:410]))
        with self.assertRaises(ValueError):
            bridge.editable(self.score, model, 0)

    def test_reject_bad_score_clock_and_fields(self):
        for key, val in (("start", False), ("midi", 0.0), ("start", -1), ("end", SR+1), ("lyric", "R"),
                         ("lyric", "???"), ("lyric", "\x01"), ("midi", 128), ("path", "a.wav")):
            notes = [dict(self.phrase["notes"][0], **{key:val}), self.phrase["notes"][1]]
            with self.assertRaises(ValueError):
                bridge.parse(dict(self.phrase, notes=notes))
        with self.assertRaises(ValueError):
            bridge.parse(dict(self.phrase, samples=61*SR))

    def test_absolute_placement_and_fir_phase(self):
        rng = np.random.default_rng(92)
        x = rng.standard_normal(SR*2).astype(np.float32)
        for origin in (-1308, -1, 0, 51, 80, 260011):
            for rate in bridge.RATES:
                placement, full = bridge.place(x, origin, 273, rate)
                self.assertEqual(placement["origin"], round((origin-273)*rate/SR))
                self.assertEqual(len(full), rate*2)
                self.assertEqual(placement["origin"]+placement["lead"], round(origin*rate/SR))
                off = 23789
                left, a = bridge.place(x[:off], origin, 273, rate)
                right, b = bridge.place(x[off:], origin-273+off, 0, rate)
                self.assertEqual(left["origin"]+len(a), right["origin"])
                self.assertEqual(len(a)+len(b), len(full))
                # Different cut edges have different FIR margins, everything else is identical.
                np.testing.assert_array_equal(a[:-128], full[:len(a)-128])
                np.testing.assert_array_equal(b[128:], full[len(a)+128:])
                if rate == SR:
                    np.testing.assert_array_equal(full, x)
        with self.assertRaises(ValueError):
            bridge.place(x, 0, 0, 96000)

    def test_pipe_recovers_after_bad_input(self):
        class Stub:
            def warm(self):
                return {}

            def dispatch(self, op, data, cancel):
                return dict(samples=3, encoding="f32le"), np.asarray([.5, 1., 2.], "<f4")

        source = io.BytesIO(b'not-json\n{"op":"preview","op":"cancel"}\n'
                            +message(1, "render")+message(1, "render")+message(2, "close"))
        buf = io.BytesIO()
        worker.Pipe(source, buf).run(Stub)
        buf.seek(0)
        results = [read(buf) for _ in range(6)]
        self.assertEqual(results[0][0]["op"], "ready")
        self.assertEqual(sum(x[0].get("error") == "invalid" for x in results), 3)
        output = [x for r, x in results if r["id"] == 1 and r["ok"]]
        self.assertEqual(len(output), 1)
        np.testing.assert_array_equal(output[0], [.5, 1., 2.])
        self.assertEqual(buf.read(), b"")

    def test_cancel_pending_blocks_stale_pcm_and_limits_outstanding(self):
        class Stub:
            def warm(self):
                return {}

            def dispatch(self, op, data, cancel):
                if data["first"]:
                    cancel.wait(timeout=4.)
                return dict(samples=1, encoding="f32le"), np.ones(1, dtype="<f4")

        source = io.BytesIO(message(1, "render", 11, first=True)+message(2, "render", 12, first=False)
                            +message(3, "cancel", 13, target=1)+message(4, "close", 14))
        buf = io.BytesIO()
        with patch.object(worker, "LIMIT", 1):
            worker.Pipe(source, buf).run(Stub)
        buf.seek(0)
        result = {x["id"]:x for x, raw in [read(buf) for _ in range(5)]}
        self.assertEqual(result[1]["revision"], 11)
        self.assertEqual(result[1]["error"], "cancelled")
        self.assertEqual(result[1]["bytes"], 0)
        self.assertTrue(result[3]["accepted"])
        self.assertEqual(result[2]["error"], "busy")

    def test_request_size_and_invalid_json_numbers(self):
        with patch.object(worker, "MAX_LINE", 64):
            stream = io.BytesIO(b"x"*180+b'\n{"v":NaN}\n{}\n')
            with self.assertRaises(ValueError):
                worker.read_line(stream)
            with self.assertRaises(ValueError):
                worker.read_line(stream)
            self.assertEqual(worker.read_line(stream), {})
            self.assertIsNone(worker.read_line(stream))

    def test_bad_model_does_not_signal_readiness(self):
        out = io.BytesIO()
        with self.assertRaisesRegex(ValueError, "not ready"):
            worker.Pipe(io.BytesIO(b""), out).run(lambda:(_ for _ in ()).throw(ValueError("not ready")))
        self.assertEqual(out.getvalue(), b"")
