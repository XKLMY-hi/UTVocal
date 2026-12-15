from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
import struct
import unittest

import numpy as np

from experiments.worldline_reference import HOST_SR, pair, render, verify_panel


class WorldlineReferenceTests(unittest.TestCase):
    def test_length_and_pitch_command_without_host(self):
        # Use a non-integer conversion length and an in-memory protocol fixture.
        n = 48007
        count = (n*HOST_SR+47999)//48000
        wave = np.sin(2*np.pi*220*np.arange(count)/HOST_SR).astype("<f4")
        packet = struct.pack("<i",count)+wave.tobytes()
        host = SimpleNamespace(stdin=BytesIO(),stdout=BytesIO(packet))
        entry = dict(start_sample=4800,end_sample=38400,consonant_ms=100,
                     preutterance_ms=80,overlap_ms=45)
        y = render(host,Path("x.wav"),entry,48000,57,n)
        self.assertEqual(len(y),n)
        command = json.loads(host.stdin.getvalue())
        self.assertEqual(command["Tone"],57)
        self.assertEqual(command["Length"],700)
        self.assertEqual(command["Offset"],100)
        self.assertEqual(int(command["Required"]*HOST_SR/1000),count)
        with self.assertRaisesRegex(ValueError,"length"):
            render(host,Path("x.wav"),entry,48000,57,n)
        host.stdout = BytesIO(packet[:-10])
        with self.assertRaises(EOFError):
            render(host,Path("x.wav"),entry,48000,57,n)

    def test_missing_panel(self):
        with self.assertRaisesRegex(ValueError,"panel entries"):
            list(verify_panel(dict(panel="ksnm",templates=[],cases=[])))

    def test_pairs_require_same_truth(self):
        ref = dict(panel="ksnm",templates=[1])
        after = dict(panel="ksnm",templates=[2])
        with self.assertRaisesRegex(ValueError,"panels"):
            pair(ref,after)


if __name__=="__main__":
    unittest.main()
