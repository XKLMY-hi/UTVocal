"""Independent score, source-filter and corpus boundary checks."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments import prepare_svs as prep
from utvocal import analysis_v2 as ac, articulation as art
from utvocal.dsp import SR
from utvocal.joint import acoustics as ja
from utvocal.svs import checks,config,fixture,precision,score_data as sd,storage,training,wave,wave_task
from utvocal.svs.score_model import ScoreModel
from utvocal.svs.score_task import loss,weights


class NetworkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_exact_trial_geometry(self):
        target,trial = checks.recipe("pretrain"),checks.recipe("rehearsal")
        checks.verify_shapes(trial,target)
        self.assertEqual(target,config.Recipe.parse(target.as_dict()))
        self.assertGreater(target.score.rate(500),target.score.rate(1))
        self.assertLess(target.wave.rate(target.wave.steps),target.wave.rate(target.wave.warmup))
        with self.assertRaises(ValueError):
            checks.verify_shapes(replace(trial,wave=replace(trial.wave,batch=4)),target)
        with self.assertRaises(ValueError):
            replace(trial,critic_start=trial.wave.steps+1)
        with self.assertRaises(ValueError):
            training.precision(torch.device("cpu"),"bf16")

    def test_explicit_pulse_and_minimum_phase(self):
        for n in (120.,240.,600.):
            hz = torch.full((1,200,1),n)
            source = wave.pulse(hz,torch.zeros(1,1))
            self.assertEqual(tuple(source.shape),(1,SR))
            self.assertLess(abs(float(source.mean())),1.e-4)
            self.assertAlmostEqual(float(source.square().mean()),1.,places=4)
            d = int(SR/n)
            torch.testing.assert_close(source[:,d:],source[:,:-d],atol=5.e-5,rtol=1.e-5)
            mag = torch.fft.rfft(source).abs()[0]
            self.assertLess(float(mag[22200:].max()/mag.max()),1.e-4)
        self.assertEqual(wave.minimum_phase(torch.zeros(2,513)).abs().max(),0.)
        env = torch.randn(2,10,513,requires_grad=True)
        wave.minimum_phase(env).square().mean().backward()
        self.assertTrue(torch.isfinite(env.grad).all())

    def test_volta_and_older_torch_precision_detection(self):
        dev = torch.device("cuda")
        with patch.object(torch.cuda,"is_available",return_value=True):
            with patch.object(torch.cuda,"get_device_capability",return_value=(7,0)):
                with patch.object(torch.cuda,"is_bf16_supported",side_effect=AssertionError("Volta")):
                    self.assertEqual(training.precision(dev,"auto"),"fp32")
                    self.assertEqual(training.precision(dev,"fp16"),"fp16")
                    with self.assertRaises(ValueError):
                        training.precision(dev,"bf16")
            with patch.object(torch.cuda,"get_device_capability",return_value=(8,0)):
                with patch.object(torch.cuda,"is_bf16_supported",lambda:True):
                    self.assertEqual(training.precision(dev,"auto"),"bf16")

    def test_overflow_in_second_optimizer_prevents_both_updates(self):
        scale = precision.scaler("fp16",torch.device("cpu"))
        before = scale.get_scale()
        a,b = torch.nn.Linear(3,4),torch.nn.Linear(4,1)
        updates = [(k,v,torch.optim.AdamW(v.parameters()),1.) for k,v in (("a",a),("b",b))]
        initial = [p.detach().clone() for v in (a,b) for p in v.parameters()]
        def step(corrupt):
            for _,_,opt,_ in updates:
                opt.zero_grad(set_to_none=True)
            y = b(a(torch.ones(2,3)))
            scale.scale(y.sum()).backward()
            if corrupt:
                b.bias.grad.fill_(float("inf"))
            return precision.finish(scale,updates)
        with self.assertRaises(precision.Retry):
            step(True)
        self.assertLess(scale.get_scale(),before)
        self.assertTrue(all(torch.equal(i,p) for i,p in zip(initial,(*a.parameters(),*b.parameters()))))
        self.assertFalse(any(opt.state for _,_,opt,_ in updates))
        step(False)
        self.assertTrue(all(list(opt.state.values())[0]["step"]==1 for _,_,opt,_ in updates))
        new = precision.scaler("fp16",torch.device("cpu"))
        new.load_state_dict(scale.state_dict())
        self.assertEqual(scale.state_dict(),new.state_dict())

    def test_detached_features_match_frozen_reference_and_waveform_gradient(self):
        from utvocal.svs.adversarial import Critics
        net = Critics(checks.recipe("fixture").critics)
        real = torch.randn(2,4096)
        fake = torch.randn_like(real,requires_grad=True)
        d,refs = net.objective(real,fake,save_reference=True)
        d.backward()
        self.assertIsNone(fake.grad)
        self.assertFalse(any(v.requires_grad for ref in refs for v in ref))
        net.requires_grad_(False)
        def gradient(ref):
            terms = net.match(real,fake,reference=ref)
            value = terms["features"]+terms["adversarial"]
            return value,torch.autograd.grad(value,fake)[0]
        torch.testing.assert_close(gradient(refs),gradient(None),atol=1.e-6,rtol=1.e-5)

    def test_measured_pitch_never_used_as_carrier(self):
        _,_,data = fixture.utterance(0,0)
        g = wave.Generator(checks.recipe("fixture").generator).eval()
        p = torch.from_numpy(data[80:144])[None]
        f0 = torch.full((1,64,1),-600.)
        altered = p.clone()
        altered[...,ac.PITCH] += 700
        a,b = (g.synthesize_controls(q,f0) for q in (p,altered))
        self.assertTrue(torch.equal(a,b))
        self.assertGreater(float((a-g.synthesize_controls(p,f0+700)).std()),.01)
        self.assertGreater(float((a-g.synthesize_controls(p,f0,seed=422)).std()),0.)
        # A zero periodic strength still permits stochastic unvoiced speech.
        quiet = p.clone()
        quiet[...,ac.STRENGTH] = 0.
        torch.testing.assert_close(g.synthesize_controls(quiet,f0),
                                   g.synthesize_controls(quiet,f0+500),rtol=0.,atol=0.)
        p = p.clone()
        p[...,ac.LEVEL] = -2.8
        self.assertEqual(float(abs(g.synthesize_controls(p,f0)).max()),0.)

    def test_relative_pitch_and_masked_objective(self):
        a = (art.Mora(0,SR//2,64,"k","a"),art.Mora(SR//2,SR,70,"n","i"))
        first,raised = (sd.pitch_features(tuple(replace(m,midi=m.midi+k) for m in a),SR,0)
                        for k in (0,5))
        np.testing.assert_array_equal(first.features,raised.features)
        np.testing.assert_allclose(first.base+500,raised.base,atol=1.e-4)
        mask = torch.zeros(2,64,50)
        mask[0] = 1.
        mask[1,16:32,ja.SHAPE] = 1.
        w = weights(mask)
        torch.testing.assert_close(w.sum((1,2)),torch.ones(2))
        self.assertFalse(w[1,:,:2].any())
        self.assertFalse(w[1,:16].any())

    def test_recording_groups_and_source_filter(self):
        self.assertEqual(len(prep.EXCLUDE),10)
        for group in prep.EXCLUDE:
            self.assertEqual(prep.reclist_split("ja",group),"test")
        for bad in ("",None):
            with self.assertRaises(ValueError):
                prep.reclist_split("ja",bad)
        label = dict(ph_seq="hh a xn",ph_dur="0.10 0.15 0.25",note_seq="rest A4 A4")
        self.assertEqual(prep.phones(label,.5)[-1],("N",SR//2,69))
        with self.assertRaises(ValueError):
            prep.phones(dict(label,note_seq="A4 G4"),.5)
        with self.assertRaises(ValueError):
            prep.phones(label,.8)

    def test_raw_base_records_include_pinned_original_hash(self):
        import hashlib
        import io
        import soundfile as sf
        data = io.BytesIO()
        sf.write(data,.1*np.sin(np.arange(44100)/30),44100,format="WAV")
        src = data.getvalue()
        def records(raw,releases,exclusions):
            releases.update(vocalset=prep.corpus.VOCALSET_SHA,lux=prep.corpus.LUX_INDEX)
            yield dict(id="test",family="lux/lux",task="speech",style="ordinary",vowel=None),src
        with patch.object(prep.corpus,"recordings",records):
            (result,) = prep.raw_base(Path("unused"),1)
        self.assertEqual(result[0]["source"],hashlib.sha256(src).hexdigest())
        self.assertEqual(result[0]["split"],"train")
        self.assertEqual(len(result[1]),SR)


class CorpusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.temp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.temp.name)/"fixture"
        fixture.build(cls.path)
        cls.store = storage.Store(cls.path)
        cls.study = sd.Study(cls.store)

    @classmethod
    def tearDownClass(cls):
        del cls.study,cls.store
        cls.temp.cleanup()
        torch.set_num_threads(cls.threads)

    def test_exclude_bad_groups_sources_and_clocks(self):
        for what in ("group","key","source","pcm","start","phones","split"):
            meta = deepcopy(self.store.meta)
            a,b = meta["rows"][0],meta["rows"][6]
            b[what] = [] if what=="phones" else "test" if what=="split" else a[what]
            meta["identities"] = storage.identities(meta["rows"])
            meta["stats"] = storage.describe(meta["rows"])
            with self.subTest(what=what),self.assertRaises(ValueError):
                storage.validate(meta)
        with self.assertRaises(ValueError):
            storage.Store(self.path,lock=storage.lineage(self.store.meta))
        with self.assertRaises(ValueError):
            sd.timing([self.store.rows[6]])

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability()[0]>=7,
                         "Needs Volta or newer for mixed-precision CUDA replay")
    def test_cuda_graph_tracks_crops_ramp_gradients_and_dynamic_scaling(self):
        r = checks.recipe("fixture")
        r = replace(r,wave=replace(r.wave,steps=16),critic_ramp=10)
        def task(capture):
            training.seed(r.seed)
            m = wave_task.WaveTask(self.store,r,torch.device("cuda"),"fp16",r.wave.batch)
            self.assertTrue(m.use_graph)
            m.use_graph = capture
            m.scaler = torch.amp.GradScaler("cuda",init_scale=8.,growth_interval=3)
            return m
        with torch.backends.cudnn.flags(enabled=True,benchmark=False,deterministic=True,allow_tf32=False):
            eager,fast = task(False),task(True)
            for i in range(1,14):
                # Compare a single update from the same weights. Even two
                # eager FP16 runs can accumulate different FFT gradients.
                for k,m in eager.models.items():
                    m.load_state_dict(fast.models[k].state_dict())
                for k,opt in eager.optimizers.items():
                    opt.load_state_dict(deepcopy(fast.optimizers[k].state_dict()))
                a,b = eager.step(i),fast.step(i)
                torch.testing.assert_close(a,b,rtol=.002,atol=2.e-5)
                for name,m in (("wave",eager.net),("critics",eager.critics)):
                    if name=="critics" and i<r.critic_start:
                        continue
                    def gradients(model):
                        return torch.nn.utils.parameters_to_vector([p.grad for p in model.parameters()])
                    x,y = gradients(m),gradients(fast.models[name])
                    self.assertLess(float((x-y).norm()/x.norm()),.005)
                    self.assertTrue(all(q["step"]==i-(r.critic_start-1 if name=="critics" else 0)
                                        for q in fast.optimizers[name].state.values()))
                self.assertEqual(eager.scaler.state_dict(),fast.scaler.state_dict())
            self.assertIsNotNone(fast.graph)
            self.assertIsNone(eager.graph)
            self.assertGreater(fast.scaler.get_scale(),16.)
            with self.assertRaises(ValueError):
                fast.step(1)

    def test_score_stage_does_not_open_or_require_waveforms(self):
        import shutil
        isolated = self.path.parent/"controls_only"
        isolated.mkdir()
        for k in (storage.CONTROLS,storage.INDEX):
            shutil.copyfile(self.path/k,isolated/k)
        recipe = checks.recipe("fixture")
        other = training.load_corpus(isolated,recipe,controls_only=True)
        self.assertEqual(other.sha,self.store.sha)
        self.assertIsNone(other.recording(0)[0])
        np.testing.assert_array_equal(sd.Study(other).field.curve,self.study.field.curve)
        with self.assertRaisesRegex(ValueError,"PCM"):
            training.train(stage="wave",store=other,recipe=recipe,out=self.path.parent/"no")
        del other
        with self.assertRaises(FileNotFoundError):
            training.load_corpus(isolated,recipe)
        with (isolated/storage.CONTROLS).open("r+b") as f:
            f.write(b"abcd")
        with self.assertRaisesRegex(ValueError,"damaged"):
            training.load_corpus(isolated,recipe,controls_only=True)

    def test_validation_labels_cannot_modify_training_statistics(self):
        # Change every held-out vowel. No query signal can enter a feature or template.
        class Altered:
            rows = self.store.rows
            def recording(inner,i):
                x,p = self.store.recording(i)
                q = p.copy()
                if inner.rows[i]["split"]=="valid":
                    q[:,ac.ENV] = np.roll(q[:,ac.ENV],3,axis=1)
                    q[:,ac.PITCH] += 80.
                return x,q
        other = sd.Study(Altered())
        prior = self.study
        np.testing.assert_array_equal(other.table,prior.table)
        np.testing.assert_array_equal(other.field.curve,prior.field.curve)
        np.testing.assert_array_equal(other.clock.weights,prior.clock.weights)
        for i in prior.books:
            np.testing.assert_array_equal(other.books[i],prior.books[i])
        choice = sd.Choice("score",6,60,0)
        first,next_ = (a.window(choice,240,"valid") for a in (prior,other))
        for name in ("features","tokens","code","color","base","pitch_features","midi"):
            np.testing.assert_array_equal(getattr(first,name),getattr(next_,name))
        self.assertFalse(np.array_equal(first.target,next_.target))

    def test_deterministic_windows_and_full_gradient(self):
        train = sd.Windows(self.study,96,301,"train")
        valid = sd.Windows(self.study,96,301,"valid")
        a = list(train.choose(43,4))
        self.assertEqual(a,list(train.choose(43,4)))
        self.assertFalse({c.index for c in a}&{c.index for c in valid.choose(0,4)})
        with self.assertRaises(ValueError):
            self.study.window(a[0],96,"valid")
        with self.assertRaises(ValueError):
            list(valid.choose(5,1))
        crop = wave_task.Crops(self.store,128,201,"train")
        with self.assertRaises(ValueError):
            crop.batch([(6,self.store.rows[6]["start"],0.)],"cpu")
        net = ScoreModel(checks.recipe("fixture").acoustic)
        b = train.batch([sd.Choice("aligned",0,20,3)],"cpu")
        self.assertEqual(b.pitch_valid.sum(),0)
        result = loss(net,b,torch.tensor(ja.SCALE,dtype=torch.float32),
                      wave_task.generator("cpu",13,1,2),"fp32")
        result["loss"].backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()))
        self.assertTrue(all(torch.count_nonzero(p.grad)==0 for p in net.pitch.parameters()))
