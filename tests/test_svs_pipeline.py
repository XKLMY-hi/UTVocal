"""Complete CPU replay, interruption integrity and independent offline loading."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from utvocal import analysis_v2 as ac, score
from utvocal.joint.profile import Profile
from utvocal.svs import artifact,checks,storage,training
from utvocal.svs.__main__ import main
from utvocal.svs.runtime import Engine


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.out = cls.root/"split"
        cls.model = cls.out/"inference"
        cls.song = training.ROOT/"examples"/"sora.ust"
        with redirect_stdout(io.StringIO()):
            cls.report = checks.rehearse(cls.out,micro=1,rounds=1)
        cls.sheet = score.read_ust(cls.song)
        cls.serve = Engine(cls.model)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()
        torch.set_num_threads(cls.threads)

    def test_replay_all_parameters_and_optimizers(self):
        def compare(a,b):
            if isinstance(a,torch.Tensor):
                self.assertTrue(torch.equal(a,b))
            elif isinstance(a,dict):
                self.assertEqual(set(a),set(b))
                for k in a:
                    compare(a[k],b[k])
            elif isinstance(a,(list,tuple)):
                for u,v in zip(a,b,strict=True):
                    compare(u,v)
            else:
                self.assertEqual(a,b)
        recipe = checks.recipe("fixture")
        store = training.load_corpus(self.out/"procedure",recipe)
        for stage in ("wave","score"):
            dst = self.root/"continuous"/stage
            with redirect_stdout(io.StringIO()):
                training.train(stage=stage,store=store,recipe=recipe,out=dst,micro=1)
            fresh = training.read_state(dst/"resume.pt")
            replay = training.read_state(self.out/stage/"resume.pt")
            for key in ("networks","optimizers","proof","best","scaler"):
                compare(fresh[key],replay[key])
            self.assertEqual([h["valid"] for h in fresh["history"]],[h["valid"] for h in replay["history"]])
            broken = deepcopy(replay)
            broken["best"]["step"] = 0
            with self.assertRaises(ValueError):
                training.verify_checkpoint(broken)
            broken = deepcopy(replay)
            broken["optimizers"][stage]["state"].popitem()
            with self.assertRaises(ValueError):
                training.verify_checkpoint(broken)
            self.assertNotEqual(replay["best"]["step"],0)
            self.assertEqual(self.report["stages"][stage]["resumed"],2)

    def test_bank_preview_uses_distinct_sources_and_only_missing_vcv(self):
        from experiments import svs_bank_preview as preview
        bank = self.root/"vcv"
        bank.mkdir()
        t = np.arange(24000)/48000.
        for i in range(3):
            sf.write(bank/f"{i}.wav", .1*np.sin(2*np.pi*(330+i*55)*t), 48000)
        # Both i and u point to one recording. The isolated a takes precedence.
        oto = ("0.wav=- あ_G4,0,80,0,40,10\n1.wav=i い_G4,0,80,0,40,10\n"
               "1.wav=u う_G4,0,80,0,40,10\n2.wav=a あ_G4,0,80,0,40,10\n")
        (bank/"oto.ini").write_text(oto,encoding="utf-8-sig")
        plain = preview.references(bank,["_G4"],isolated_only=True)
        self.assertEqual([r.vowel for r in plain],["a"])
        with redirect_stdout(io.StringIO()):
            refs = preview.references(bank,["_G4"])
        self.assertEqual([r.vowel for r in refs],["a","i"])
        self.assertEqual(plain[0].source,refs[0].source)
        (bank/"oto.ini").write_text(oto+"2.wav=i い_G4,0,80,0,40,10\n",encoding="utf-8-sig")
        with self.assertRaisesRegex(ValueError,"Ambiguous"):
            preview.references(bank,["_G4"])

    def test_bank_preview_loads_only_the_matching_final_ema(self):
        from experiments import svs_bank_preview as preview
        checkpoint = self.out/"wave"/"resume.pt"
        state = training.read_state(checkpoint)
        engine = Engine(self.model)
        before = engine.preview(self.sheet)
        with torch.no_grad():
            for p in engine.wave.parameters():
                p.zero_()
        self.assertEqual(preview.last_wave(engine,checkpoint),state["step"])
        for name,tensor in engine.wave.state_dict().items():
            self.assertTrue(torch.equal(tensor,state["networks"]["average"][name]))
        self.assertEqual(before,engine.preview(self.sheet))
        with self.assertRaisesRegex(ValueError,"wave checkpoint"):
            preview.last_wave(engine,self.out/"score"/"resume.pt")
        for key in ("data","partition","code"):
            modified = deepcopy(state)
            modified["proof"][key] = "mismatch"
            with patch.object(training,"read_state",return_value=modified):
                with self.assertRaisesRegex(ValueError,"wave checkpoint"):
                    preview.last_wave(engine,checkpoint)

    def test_bank_preview_writes_only_a_fresh_wav(self):
        from experiments import svs_bank_preview as preview
        out = self.root/"preview"/"mean.wav"
        args = ["--model",str(self.model),"--out",str(out)]
        with redirect_stdout(io.StringIO()):
            preview.main(args)
        y,sr = sf.read(out)
        self.assertEqual((y.shape,sr),((240000,),48000))
        self.assertTrue(0 < np.max(abs(y)) <= .870001)
        self.assertEqual(list(out.parent.iterdir()),[out])
        with patch("sys.stderr",io.StringIO()):
            with self.assertRaises(SystemExit):
                preview.main(args)
            with self.assertRaises(SystemExit):
                preview.main(args[:-1]+[str(self.model/"bad.wav")])
            with self.assertRaises(SystemExit):
                preview.main(args[:-1]+[str(out.parent/"bad.wav"),"--bank",str(out.parent)])
        np.testing.assert_array_equal(y,sf.read(out)[0])

    def test_standalone_performance_keeps_edits_and_no_second_inference(self):
        from dataclasses import asdict
        from utvocal.joint import phrasing
        from utvocal.provenance import sha256
        from utvocal.svs import interpretation as ip,musicianship as mu
        folder = self.root/"musical"
        folder.mkdir()
        config = mu.Structure(width=32,depth=2)
        net = mu.PerformanceModel(config)
        with torch.no_grad():
            net.head[-1].bias.copy_(torch.tensor([.1,.01,.62,0.]))
        meta = self.serve.metadata
        proof = dict(data=meta["data"],partition=meta["partition"],options=dict(steps=3),
                     code=training.fingerprint("score"),module=sha256(Path(mu.__file__)))
        history = [dict(step=i,score=x) for i,x in enumerate((4.,2.,1.,3.))]
        snapshot = dict(format=mu.FORMAT,step=2,structure=asdict(config),weights=net.state_dict(),
                        validation=history[2],proof=proof)
        training.atomic(folder/ip.NAME,snapshot,binary=True)
        report = dict(proof=proof,history=history,structure=asdict(config),selected=2,
                      sha256=sha256(folder/ip.NAME))
        training.atomic(folder/"report.json",report)
        breath = self.root/"breathe"
        breath.mkdir()
        cue = phrasing.Model("duration",np.ones(4),np.array([.12,.05]),.5)
        ref = dict(code={phrasing.__name__:sha256(Path(phrasing.__file__))})
        path = breath/"breath.json"
        cue.save(path,ref)
        training.atomic(breath/"report.json",dict(proof=ref,model=sha256(path)))
        output = self.root/"expanded"
        artifact.export(self.out/"wave",self.out/"score",output,performance=folder,
                        amounts=ip.Amounts(.5,.8,.25),breath=path,band_balance="partial")
        self.assertEqual(artifact.read(output).metadata["format"],artifact.EXPRESSIVE)
        engine = Engine(output)
        self.assertEqual(engine.balance,"partial")
        plan = engine.preview(self.sheet)
        self.assertEqual(len(plan["relative_db"]),len(plan["cents_from_A4"]))
        self.assertTrue(any(r["suggested"] for r in plan["breaths"]["notes"]))
        self.assertFalse(any(r["enabled"] for r in plan["breaths"]["notes"]))
        with patch.object(engine.performance,"curves",side_effect=AssertionError("Replanned pitch")):
            before = engine.prepare(self.sheet,plan)
            values = (before.plan.pitch+100.).tolist()
            after = engine.prepare(self.sheet,dict(plan,cents_from_A4=values))
            np.testing.assert_array_equal(after.plan.pitch,values)
            keep = np.arange(ac.CHANNELS)!=ac.PITCH
            np.testing.assert_array_equal(before.controls[:,keep],after.controls[:,keep])
            with self.assertRaises(ValueError):
                engine.prepare(self.sheet,dict(plan,relative_db=[1000.]*len(values)))
        from utvocal.svs import accent
        weights = np.zeros((accent.FEATURES,len(accent.POSITIONS)))
        weights[1,:] = 2.
        source = self.root/"accent.json"
        stress = dict(format=accent.FORMAT,weights=weights.tolist(),register=True,
                      data=meta["data"],partition=meta["partition"],clock=accent.clock_id(engine.timing),
                      code=sha256(Path(accent.__file__)),selected="ridge",
                      study=dict(flat=dict(score=4.),ridge=dict(score=3.)))
        training.atomic(source,stress)
        output = self.root/"sung"
        opts = dict(performance=folder,breath=path,accent_model=source,expression_law="balanced",
                    cadence="release")
        with self.assertRaises(ValueError):
            artifact.export(self.out/"wave",self.out/"score",output,amounts=ip.Amounts(dynamics=.8),**opts)
        artifact.export(self.out/"wave",self.out/"score",output,**opts)
        source.unlink()
        engine = Engine(output)
        self.assertEqual(engine.metadata["format"],artifact.SUNG)
        from utvocal.svs import expressive
        self.assertIsInstance(engine.wave,expressive.ExpressiveGenerator)
        plan = engine.preview(self.sheet)
        self.assertEqual(len(plan["syllable_db"]),len(self.sheet.notes))
        self.assertNotIn("relative_db",plan)
        with patch.object(accent.Linear,"predict",side_effect=AssertionError("Replanned intensity")):
            before = engine.prepare(self.sheet,plan)
            with self.assertRaises(ValueError):
                engine.prepare(self.sheet,dict(plan,syllable_db=[]))
            alt = dict(plan,syllable_db=(np.array(plan["syllable_db"])+4.).tolist())
            after = engine.prepare(self.sheet,alt)
            np.testing.assert_array_equal(before.plan.pitch,after.plan.pitch)
            np.testing.assert_array_equal(before.controls[:,ac.ENV],after.controls[:,ac.ENV])
            self.assertTrue(np.isfinite(engine.synthesize(after)).all())
        from experiments import fit_diction
        attacks = self.root/"attacks"
        args = fit_diction.parser().parse_args(["--out",str(attacks),"--steps","3",
                                              "--interval","2","--width","32","--depth","1"])
        corpus = training.load_corpus(self.out/"procedure",checks.recipe("fixture"),controls_only=True)
        try:
            with redirect_stdout(io.StringIO()):
                fit_diction.run(args,corpus)
        finally:
            corpus.features._mmap.close()
        training.atomic(source,stress)
        bundle = self.root/"articulated"
        artifact.export(self.out/"wave",self.out/"score",bundle,**opts,
                        diction_model=attacks,diction_amount=.8)
        voice = Engine(bundle)
        self.assertEqual(voice.metadata["format"],artifact.ARTICULATED)
        with self.assertRaises(ValueError):
            voice.prepare(self.sheet,plan)
        preview = voice.preview(self.sheet)
        first = voice.prepare(self.sheet,preview)
        changed = dict(preview,cents_from_A4=(first.plan.pitch+123.).tolist())
        second = voice.prepare(self.sheet,changed)
        np.testing.assert_array_equal(second.plan.pitch,changed["cents_from_A4"])
        np.testing.assert_array_equal(second.controls[:,keep],first.controls[:,keep])
        self.assertTrue(np.isfinite(voice.synthesize(second)).all())
        joined = self.root/"connected"
        with self.assertRaises(ValueError):
            artifact.export(self.out/"wave",self.out/"score",joined,**opts,syllable_mode="compact")
        artifact.export(self.out/"wave",self.out/"score",joined,**opts,
                        diction_model=attacks,syllable_mode="compact")
        refined = Engine(joined)
        self.assertEqual(refined.metadata["format"],artifact.CONNECTED)
        self.assertNotEqual(voice.proof["timing"],refined.proof["timing"])
        with self.assertRaises(ValueError):
            refined.prepare(self.sheet,preview)
        refreshed = refined.preview(self.sheet)
        left = refined.prepare(self.sheet,refreshed)
        edited = dict(refreshed,cents_from_A4=(left.plan.pitch-75.).tolist())
        right = refined.prepare(self.sheet,edited)
        np.testing.assert_array_equal(left.controls[:,keep],right.controls[:,keep])
        self.assertTrue(np.isfinite(refined.synthesize(right)).all())
        from experiments import fit_nuance
        mod = self.root/"nuance"
        args = fit_nuance.parser().parse_args(["--out",str(mod),"--steps","3","--batch","3",
                                              "--interval","2","--width","32","--depth","1"])
        corpus = training.load_corpus(self.out/"procedure",checks.recipe("fixture"),controls_only=True)
        try:
            with redirect_stdout(io.StringIO()):
                fit_nuance.run(args,corpus)
        finally:
            corpus.features._mmap.close()
        target = self.root/"modulated"
        with self.assertRaises(ValueError):
            artifact.export(self.out/"wave",self.out/"score",target,nuance_model=mod)
        artifact.export(self.out/"wave",self.out/"score",target,**opts,diction_model=attacks,
                        syllable_mode="timing",nuance_model=mod,nuance_amount=.8,nuance_steps=2)
        from utvocal.svs import nuance
        from experiments import fit_response
        response = self.root/"response"
        args = fit_response.parser().parse_args([
            "--wave",str(self.out/"wave"),"--flow",str(mod),"--out",str(response),"--steps","2",
            "--batch","3","--solver","2","--interval","1","--panel","3"])
        corpus = training.load_corpus(self.out/"procedure",checks.recipe("fixture"),controls_only=True)
        try:
            with redirect_stdout(io.StringIO()):
                fit_response.run(args,corpus)
        finally:
            corpus.features._mmap.close()
        path2 = self.root/"calibrated"
        with self.assertRaises(ValueError):
            artifact.export(self.out/"wave",self.out/"score",path2,**opts,nuance_model=mod,
                            response_model=response,band_balance="partial",nuance_steps=4)
        artifact.export(self.out/"wave",self.out/"score",path2,**opts,nuance_model=mod,
                        response_model=response,band_balance="partial",nuance_steps=2)
        calibrated = Engine(path2)
        self.assertEqual(calibrated.metadata["format"],artifact.CALIBRATED)
        edited = calibrated.preview(self.sheet)
        u = calibrated.prepare(self.sheet,edited)
        v = calibrated.prepare(self.sheet,dict(edited,cents_from_A4=(u.plan.pitch-100.).tolist()))
        np.testing.assert_array_equal(u.controls[:,keep],v.controls[:,keep])
        self.assertTrue(np.isfinite(calibrated.synthesize(v)).all())
        (mod/nuance.NAME).unlink()
        modulated = Engine(target)
        self.assertEqual(modulated.metadata["format"],artifact.MODULATED)
        proposal = modulated.preview(self.sheet)
        self.check_vibrato_preview(target,modulated,proposal)
        with patch.object(modulated.performance,"curves",side_effect=AssertionError("Reran pitch model")):
            p = modulated.prepare(self.sheet,proposal)
            with self.assertRaises(ValueError):
                modulated.prepare(self.sheet,dict(proposal,vibrato_driver=[]))
            q = modulated.prepare(self.sheet,dict(proposal,cents_from_A4=(p.plan.pitch+100.).tolist()))
            np.testing.assert_array_equal(p.controls[:,keep],q.controls[:,keep])
            self.assertTrue(np.isfinite(modulated.synthesize(q)).all())
        training.atomic(folder/"report.json",dict(report,selected=3))
        with self.assertRaises(ValueError):
            ip.selected(folder)

    def check_vibrato_preview(self,target,engine,original):
        import argparse
        from utvocal import bridge,resident
        from utvocal.joint import modulation,voice_pitch
        from utvocal.svs.preview import propose
        parser = argparse.ArgumentParser()
        resident.arguments(parser)
        session = resident.Session(parser.parse_args(["--svs-model",str(target)]))
        request = dict(score=bridge.serialize(self.sheet))
        def preview(**options):
            return session.dispatch("preview",dict(request,**options))[0]["plan"]
        center = preview(vibrato_scale=0)
        self.assertFalse(any(center["vibrato_driver"]))
        self.assertTrue(any(original["vibrato_driver"]))
        half = preview(vibrato_scale=.5)
        self.assertEqual(preview(),original)
        self.assertEqual(preview(vibrato_scale=1.),original)
        self.assertEqual(half["syllable_db"],original["syllable_db"])
        self.assertEqual(half["breaths"],original["breaths"])
        self.assertAlmostEqual(half["vibrato_scale"],.5)
        self.assertGreater(np.max(np.abs(half["vibrato_driver"])),0.)
        self.assertLess(np.max(np.abs(half["vibrato_driver"])),np.max(np.abs(original["vibrato_driver"])))
        for bad in (-.1,1.1,None,".2",True,float("nan"),float("inf")):
            with self.assertRaises(ValueError):
                preview(vibrato_scale=bad)
        with self.assertRaises(ValueError):
            session.dispatch("render",dict(request,plan=half,vibrato_scale=0.))
        with patch.object(engine.performance,"curves",side_effect=AssertionError("Replanned pitch")):
            edit = np.asarray(half["cents_from_A4"],np.float32)+25.
            p = engine.prepare(self.sheet,dict(half,cents_from_A4=edit.tolist()))
            np.testing.assert_array_equal(p.plan.pitch,edit)
        style = voice_pitch.Proposal(modulation.Style(4,0.,3,3,5.,40.),"test","sustain")
        plan = propose(engine,self.sheet,vibrato_scale=0.,pitch_style=style)
        self.assertEqual(plan["cents_from_A4"],center["cents_from_A4"])
        self.assertFalse(any(plan["vibrato_driver"]))
        self.assertEqual(style.profile.depth,40.)
        self.assertEqual(engine.preview(self.sheet),original)
        path = self.root/"scaled.json"
        with redirect_stdout(io.StringIO()):
            main(["plan",str(self.song),str(path),"--model",str(target),"--vibrato-scale",".5"])
        self.assertEqual(json.loads(path.read_bytes()),half)

    def test_stop_between_validations_and_refuse_stale_resume(self):
        recipe = checks.recipe("fixture")
        store = training.load_corpus(self.out/"procedure",recipe)
        path = self.root/"detour"
        args = dict(stage="wave",store=store,recipe=recipe,out=path,micro=1)
        with redirect_stdout(io.StringIO()):
            training.train(**args,stop_after=1)
            with self.assertRaises(ValueError):
                training.train(**dict(args,micro=2),resume=True,stop_after=2)
            with self.assertRaises(ValueError):
                artifact.read_best(path,"wave")
            run = training.train(**args,resume=True,stop_after=2)
        self.assertEqual(run["history"][-1]["throughput"]["steps"],2)
        with self.assertRaises(FileExistsError):
            training.train(**args)
        with self.assertRaises(ValueError):
            training.train(**dict(args,micro=3))
        alternate = self.root/"other"
        state = training.read_state(path/"resume.pt")
        state["proof"]["data"] = "b"*64
        training.atomic(path/"resume.pt",state,binary=True)
        with self.assertRaisesRegex(ValueError,"same recipe"):
            artifact.export(path,self.out/"score",alternate)
        self.assertFalse(alternate.exists())

    def test_five_seconds_replay_without_corpus_or_global_rng(self):
        report = self.report["renderer"]
        self.assertEqual(report["signal"]["samples"],240000)
        self.assertEqual(report["repeated_sample_max_change"],0.)
        self.assertEqual(report["other_controls_max_change"],0.)
        self.assertEqual(set(self.model.iterdir()),{self.model/name for name in ("model.json","networks.pt","field.json")})
        with patch.object(storage.Store,"__init__",side_effect=AssertionError("No training data")):
            engine = Engine(self.model)
            first = engine.prepare(self.sheet)
            state = engine.preview(self.sheet)
            torch.manual_seed(5442)
            y = engine.synthesize(first)
            torch.manual_seed(12)
            again = self.serve.prepare(self.sheet,state)
            np.testing.assert_array_equal(y,self.serve.synthesize(again))
        with patch.object(engine.tuner,"predict",side_effect=AssertionError("Replaced manual curve")):
            curve = np.array(state["cents_from_A4"],np.float32)+150.
            manual = engine.prepare(self.sheet,dict(state,cents_from_A4=curve.tolist()))
            same = first.with_pitch(curve)
            np.testing.assert_array_equal(manual.controls,same.controls)
            self.assertFalse(np.array_equal(engine.synthesize(manual),y))
        for bad in (dict(hop=120),dict(score_sha256="bad"),dict(tuner="stale"),
                    dict(cents_from_A4=[0.]),dict(cents_from_A4=[float("nan")]*1000)):
            with self.assertRaises(ValueError):
                engine.prepare(self.sheet,dict(state,**bad))

    def test_voice_change_and_variation_do_not_replace_pitch(self):
        engine = Engine(self.model)
        doc = engine.preview(self.sheet)
        a = engine.prepare(self.sheet,doc)
        code = np.tile(np.linspace(-.1,.1,32),(5,1))
        with self.assertRaises(ValueError):
            engine.set_profile(Profile("f"*64,(1,)*5,code))
        engine.set_profile(Profile(engine.proof["field"],(1,)*5,code))
        b = engine.prepare(self.sheet,doc)
        self.assertGreater(np.abs(a.controls[:,ac.ENV]-b.controls[:,ac.ENV]).max(),.01)
        np.testing.assert_array_equal(a.plan.pitch,b.plan.pitch)
        c = engine.prepare(self.sheet,doc,variation=.4,seed=42)
        d = engine.prepare(self.sheet,doc,variation=.4,seed=42)
        self.assertFalse(np.array_equal(b.controls,c.controls))
        np.testing.assert_array_equal(c.controls,d.controls)
        np.testing.assert_array_equal(c.plan.pitch,a.plan.pitch)
        with self.assertRaises(ValueError):
            engine.prepare(self.sheet,doc,variation=1.5)

    def test_cli_and_changed_export(self):
        path = self.root/"editor"
        curve = path/"pitch.json"
        wave = path/"edited.wav"
        args = ["--model",str(self.model)]
        with redirect_stdout(io.StringIO()):
            main(["plan",str(self.song),str(curve)]+args)
            main(["render",str(self.song),str(wave),"--pitch",str(curve),
                  "--expressions",str(self.song.with_suffix(".expression.json"))]+args)
        x,sr = sf.read(wave)
        self.assertEqual((len(x),sr),(240000,48000))
        self.assertGreater(float(x.std()),.001)
        self.assertLessEqual(abs(x).max(),10**(-1./20.))
        with self.assertRaises(FileExistsError):
            main(["plan",str(self.song),str(curve)]+args)
        altered = self.root/"altered"
        shutil.copytree(self.model,altered)
        file = altered/"model.json"
        meta = json.loads(file.read_text(encoding="utf8"))
        meta["selection"]["score"]["selected"] = 0
        file.write_text(json.dumps(meta),encoding="utf8")
        with self.assertRaises(ValueError):
            Engine(altered)
        with (altered/"networks.pt").open("ab") as f:
            f.write(b"changed")
        with self.assertRaises(ValueError):
            Engine(altered)

    def test_worker_payload_matches_standalone_and_preserves_preroll(self):
        import argparse
        from utvocal import bridge,resident
        parser = argparse.ArgumentParser()
        resident.arguments(parser)
        args = ["--svs-model",str(self.model)]
        session = resident.Session(parser.parse_args(args))
        self.assertIsNone(session.codec)
        doc = bridge.serialize(score.Score((score.Note("か",64,0,48000),),48000))
        preview,_ = session.dispatch("preview",dict(score=doc))
        with self.assertRaises(ValueError):
            session.dispatch("preview",dict(score=doc,vibrato_scale=.2))
        lead = preview["plan"]["lead"]
        self.assertGreater(lead,120)
        self.assertFalse(preview["editable"][0])
        request = dict(score=doc,plan=preview["plan"],origin=799)
        header,y = session.dispatch("render",request)
        expected = self.serve.synthesize(self.serve.prepare(bridge.parse(doc),preview["plan"]))
        self.assertEqual(header["origin"],799-lead)
        self.assertEqual(header["native_samples"],48000+lead)
        np.testing.assert_array_equal(y,expected)
        with self.assertRaises(ValueError):
            session.dispatch("render",dict(request,bank="unexpected"))
        with self.assertRaises(ValueError):
            resident.Session(parser.parse_args(args+["--checkpoint","legacy.pt"]))
