from dataclasses import asdict,replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import soundfile as sf
import torch

from experiments.expression_probe import measures
from experiments.factorial_pitch import fixture,PEAKS
from utvocal.__main__ import main
from utvocal.expression import Expression,NAMES,template
from utvocal.dsp import HOP,SR
from utvocal.phrase import PhraseRenderer
from utvocal.runtime_v2 import V2Codec
from utvocal.score import Note,Score,read_ust
from utvocal.v2 import EditableCodec,FORMAT,ModelConfig


class ExpressionTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.score = Score((Note("a",57,0,24000),Note("a",57,28800,52800)),62400)

    def test_score_grid_and_presence(self):
        curves = dict(effort=0.,tension=[[0.,0.],[100.,1.],[200.,0.]],breath=.5)
        expression = Expression.compile(self.score,HOP,curves)
        self.assertEqual(expression.values.shape,(261,5))
        self.assertTrue(expression.provided[:,1].all())
        self.assertFalse(expression.provided[:,2].any())
        self.assertFalse(expression.provided[0,0])
        self.assertTrue(expression.provided[1,0])
        self.assertAlmostEqual(expression.values[1,0],.025)
        self.assertAlmostEqual(expression.values[20,0],.975)
        self.assertAlmostEqual(expression.values[21,0],.975)
        self.assertFalse(expression.provided[41,0])
        with self.assertRaises(ValueError):
            expression.values[0,0] = .7

    def test_invalid_curves(self):
        for bad in (True,"",None,[[-11,0],[0,.1]],[[1,.5]],[[0,1.2],[1,.3]],
                    [[0,0],[0,.4]],[[1,0],[0,0]],[[1.,0.],[1400.,1.]],
                    [[0,np.nan],[1,.1]],[[0,.3],[np.inf,.4]],1.0001):
            with self.assertRaises(ValueError):
                Expression.compile(self.score,240,dict(gender=bad))
        with self.assertRaises(ValueError):
            Expression.compile(self.score,0,dict(unknown=1.))

    def test_cli_and_binding(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)/"curves.json"
            score = read_ust(Path("examples/sora.ust"))
            main(["expressions","examples/sora.ust",str(path)])
            self.assertEqual(json.loads(path.read_text(encoding="utf8")),template(score))
            self.assertFalse(Expression.load(path,score,0).provided.any())
            ex = Expression.load(Path("examples/sora.expression.json"),score,0)
            self.assertTrue(ex.provided.any(0).all())
            with self.assertRaises(ValueError):
                Expression.load(path,replace(score,samples=score.samples+1),0)
            path.write_text('{"curves":{},"curves":{}}',encoding="utf8")
            with self.assertRaisesRegex(ValueError,"Duplicate"):
                Expression.load(path,score,0)

    def make(self,temp,material=False):
        path = Path(temp)
        cfg = ModelConfig(width=32,depth=1,encoder_depth=1,synthesis="anchored")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(81)
            state = EditableCodec(cfg).state_dict()
        file = path/"model.pt"
        torch.save(dict(format=FORMAT,step=0,model=state,provenance=dict(recipe=dict(model=asdict(cfg)))),file)
        v = V2Codec(file,mode="material" if material else "auto",retune_upper=not material)
        bank = path/"bank"
        bank.mkdir()
        sf.write(bank/"a.wav",fixture(220,PEAKS[0],-6,312),SR,subtype="FLOAT")
        (bank/"oto.ini").write_text("a.wav=a,0,30,0,5,2\n",encoding="utf8")
        engine = PhraseRenderer(bank,v)
        return engine,engine.prepare(self.score,flat=True)

    def test_preserves_pitch_and_cached_source(self):
        with TemporaryDirectory() as temp:
            engine,phrase = self.make(temp)
            original = engine.render(phrase)
            pitch = phrase.pitch.copy()
            def render(**params):
                expression = Expression.compile(self.score,phrase.lead,params)
                return engine.render(phrase,expression=expression)
            neutral = render(**dict.fromkeys(NAMES,0.))
            np.testing.assert_array_equal(neutral,original)
            np.testing.assert_array_equal(original,render())
            a,b = render(pressure=1),render(pressure=-1)
            m = lambda y:measures(y[phrase.lead:phrase.lead+24000],220.)
            self.assertGreater(m(b)["h1h2"]-m(a)["h1h2"],7.)
            self.assertLess(abs(m(b)["bright"]-m(a)["bright"]),.5)
            a,b = render(tension=1.),render(tension=-1.)
            self.assertGreater(m(a)["bright"]-m(b)["bright"],4.)
            self.assertLess(abs(m(b)["h1h2"]-m(a)["h1h2"]),.2)
            self.assertGreater(m(render(breath=1))["off_grid"]-m(original)["off_grid"],3.)
            self.assertGreater(m(render(effort=.9))["attack"]-m(original)["attack"],1.5)
            late = render(gender=[[600,0],[750,1],[1200,0]],breath=[[600,0],[750,.5],[1200,0]])
            np.testing.assert_array_equal(late[:24000+phrase.lead],original[:24000+phrase.lead])
            self.assertFalse(np.array_equal(late,original))
            self.assertFalse(late[25000+phrase.lead:28000+phrase.lead].any())
            self.assertFalse(late[-8000:].any())
            np.testing.assert_array_equal(render(),original)
            np.testing.assert_array_equal(phrase.pitch,pitch)
            cmd = Expression.compile(self.score,phrase.lead,dict(tension=.5))
            engine.render(phrase,pitch+50,expression=cmd)
            with self.assertRaises(ValueError):
                engine.render(phrase,expression=replace(cmd,score_sha256="wrong"))

    def test_material_only_permits_effort(self):
        with TemporaryDirectory() as temp:
            engine,phrase = self.make(temp,material=True)
            ex = Expression.compile(self.score,phrase.lead,dict(effort=.5))
            self.assertGreater(np.linalg.norm(engine.render(phrase,expression=ex)),
                               np.linalg.norm(engine.render(phrase)))
            for k in ("tension","pressure","gender","breath"):
                with self.assertRaises(ValueError):
                    engine.render(phrase,expression=Expression.compile(self.score,phrase.lead,{k:.3}))

    def test_spectral_cues_bind_to_bank_units_and_reject_materials(self):
        from utvocal import singer_prior as sp, techniques as tc, texture
        from utvocal.score import score_key
        with TemporaryDirectory() as temp:
            engine, phrase = self.make(temp)
            base = np.zeros((len(sp.NOTES), 5, 32))
            modes = np.stack([base.copy() for _ in sp.MODES])
            modes[sp.MODES.index("belt"), :, :, 4:9] = .1
            prior = sp.SingerPrior(base, modes, np.zeros((2, 5, 2)))
            grain = texture.Texture(np.zeros(texture.COUNT), np.ones(texture.COUNT), excitation="shelf")
            idle = tc.Techniques(self.score, phrase.lead, {})
            neutral = engine.render(phrase)
            np.testing.assert_array_equal(engine.render(phrase, techniques=idle), neutral)
            for mode in ("rough", "belt"):
                cues = tc.Techniques(self.score, phrase.lead, {mode:[[640, 0], [880, .65], [1030, 0]]},
                                     prior=prior, texture=grain)
                result = engine.render(phrase, techniques=cues)
                np.testing.assert_array_equal(result[:phrase.lead+28000], neutral[:phrase.lead+28000])
                self.assertFalse(np.array_equal(result, neutral))
                np.testing.assert_array_equal(engine.render(phrase, techniques=cues), result)
                np.testing.assert_array_equal(engine.render(phrase), neutral)
            with self.assertRaises(ValueError):
                idle.validate(score_key(self.score), phrase.lead, phrase.samples, "material")
            with self.assertRaises(ValueError):
                engine.render(replace(phrase, lead=phrase.lead+1), techniques=idle)


if __name__=="__main__":
    unittest.main()
