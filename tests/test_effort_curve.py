import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tests.test_effort import model
from tests.test_joint_render import files
from utvocal import analysis_v2 as ac, bridge, expression, resident
from utvocal.__main__ import main
from utvocal.joint import effort_curve as curve
from utvocal.provenance import sha256
from utvocal.score import read_ust
from utvocal.v2 import EditableCodec, ModelConfig, FORMAT


class ScoreEffort(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = self.root = Path(folder.name)
        self.score_path = root/"short.ust"
        self.score_path.write_text("[#0000]\nLyric=か\nNoteNum=63\nLength=480\n"
                                   "[#0001]\nLyric=い\nNoteNum=65\nLength=480\n[#TRACKEND]\n",encoding="utf8")
        self.score = read_ust(self.score_path)
        self.path = root/"response.json"
        curve.effort.Model(model().table,dict(kind=curve.PROFILE,bands=True,calibration="a"*64)).save(self.path)
        joint,field,timing,tuner = map(str,files(root))
        self.voice = curve.render.Engine(*map(Path,[joint,field,timing,tuner]))
        self.params = ["--timing",timing,"--tuner",tuner,"--joint-model",joint,"--field",field]

    def test_breath_pitch_and_inactive_regions(self):
        s,v = self.score,self.voice
        state = v.preview(s)
        state["breaths"] = dict(notes=[dict(index=i,start=n.start,enabled=(i==0),samples=1920)
                                       for i,n in enumerate(s.notes)])
        prediction = v.prepare(s,state)
        fx = curve.Response.load(self.path)
        def act(p):
            z = expression.Expression.compile(s,p.plan.lead,dict(effort=.9,pressure=.7))
            return fx.apply(p,s,state,v.timing,z)
        new = act(prediction)
        np.testing.assert_array_equal(new.plan.pitch,prediction.plan.pitch)
        self.assertGreater(np.max(abs(new.controls-prediction.controls)),.01)
        disabled = (prediction.controls[:,ac.ACTIVE]<.5)|(prediction.controls[:,ac.STRENGTH]<.45)
        np.testing.assert_array_equal(prediction.controls[disabled],new.controls[disabled])
        high = act(prediction.with_pitch(prediction.plan.pitch+1200))
        np.testing.assert_array_equal(high.controls,new.with_pitch(prediction.plan.pitch+1200).controls)
        z = expression.Expression.compile(s,prediction.plan.lead,dict(effort=0,tension=.7))
        self.assertIs(fx.apply(prediction,s,state,v.timing,z),prediction)
        template = self.root/"unknown.json"
        model().save(template)
        with self.assertRaises(ValueError):
            curve.Response.load(template)

    def test_worker_matches_offline_and_respects_noop(self):
        config = ModelConfig(width=32,depth=1,encoder_depth=1,synthesis="anchored",tokens_per_block=4)
        codec = self.root/"codec.pt"
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(182)
            torch.save(dict(format=FORMAT,step=0,model=EditableCodec(config).state_dict(),
                            provenance=dict(recipe=dict(model=asdict(config),analysis=ac.REFINED))),codec)
        params = self.params+["--device","cpu","--checkpoint",str(codec)]
        arg = ["--effort-model",str(self.path)]
        expr = self.root/"expression.json"
        z = dict(effort=[[100,.3],[550,.8],[800,-.3]])
        expr.write_text(json.dumps(dict(expression.template(self.score),curves=z)))
        out = self.root/"measure.json"
        cmd = ["score-render",str(self.score_path),str(out),*params,*arg]
        with patch("builtins.print"),patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                main(cmd)
            main([*cmd,"--expressions",str(expr)])
        result = json.loads(out.read_text())
        self.assertEqual(result["effort_model"],sha256(self.path))
        parser = argparse.ArgumentParser()
        resident.arguments(parser)
        sessions = [resident.Session(parser.parse_args(opt)) for opt in (params,params+arg)]
        request = dict(score=bridge.serialize(self.score))
        a,b = [s.dispatch("preview",request)[0] for s in sessions]
        self.assertEqual(a,b)
        self.assertEqual(sessions[1].info["effort"],sha256(self.path))
        self.path.unlink()
        def outputs(values):
            return [s.dispatch("render",dict(request,plan=b["plan"],expressions=values))[1] for s in sessions]
        np.testing.assert_array_equal(*outputs({"tension":.5}))
        x,y = outputs(z)
        self.assertGreater(np.max(abs(x-y)),1.e-4)
        self.assertEqual(len(y),result["samples"])
        self.assertAlmostEqual(float(abs(y).max()),result["peak"],places=5)
        self.assertAlmostEqual(float(np.sqrt(np.mean(y*y))),result["rms"],places=5)
