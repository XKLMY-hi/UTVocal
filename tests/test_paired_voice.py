import unittest
from unittest import mock
from types import SimpleNamespace

import numpy as np

from experiments import paired_contrast as contrast, paired_voice as study, paired_vowel as inverse
from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP
from utvocal.joint.recordings import Phone


class PairedVoice(unittest.TestCase):
    def test_condition_only_receives_pitch_and_timing(self):
        parts = (Phone("k",0,6*HOP),Phone("a",6*HOP,10*HOP),Phone("i",10*HOP,16*HOP))
        pitch = np.r_[np.full(6,-2000.),np.full(4,-505.),np.full(6,-170.)]
        valid = np.arange(len(pitch))>=6
        before,plan = study.condition(parts,pitch,valid)
        self.assertEqual(plan.lead,0)
        self.assertEqual(plan.samples,len(valid)*HOP)
        self.assertEqual(set(before.midi),{64,67})
        pitch[:6] = 1345.
        after,obs = study.condition(parts,pitch,valid)
        np.testing.assert_array_equal(before.midi,after.midi)
        np.testing.assert_array_equal(plan.pitch,obs.pitch)
        np.testing.assert_array_equal(obs.pitch[:6],-505.)
        with self.assertRaises(ValueError):
            study.condition(parts,pitch,~np.ones_like(valid))

    def test_songs_are_separated_before_gallery(self):
        v = np.arange(5)
        rows = [SimpleNamespace(song=k) for k in ("A","A","B")]
        def fake(row):
            y = np.ones((5,32))*(1. if row.song == "A" else -3.)
            return dict(truth=y,labels=v,midi=60+v)
        with mock.patch.object(study,"prepare",side_effect=fake):
            tables = study.analyze(rows)
        for r,t in zip(rows,tables,strict=True):
            np.testing.assert_allclose(t["templates"],-3 if r.song == "A" else 1.)

    def test_reject_source_overlap_before_model(self):
        groups = dict(test=[SimpleNamespace(source="abc")])
        with self.assertRaisesRegex(ValueError,"Shared query"):
            study.profiles(None,None,groups,["abc"])

    def test_counts_use_actual_correct_answers_and_equal_vowel_means(self):
        y = np.array([0,0,1])
        err = np.array([1.,3.,6.])
        res = study.summarize(y,y,np.array([0,5,1]),err,
                              {"population":np.full(3,3.1),"CV":np.ones(3)})
        self.assertEqual(res["total"],3)
        self.assertEqual(res["macro_db"],4.)
        self.assertEqual(res["rejected"],1)
        self.assertEqual(res["correct"],2)
        self.assertEqual(res["vs_population"],2)
        self.assertEqual(res["vs_cv"],0)

    def test_actual_timing_has_no_score_claim(self):
        self.assertNotIn("notes",study.Performance.__annotations__)
        self.assertNotIn("frames",study.Clock.__annotations__)
        frames = np.zeros((80,ac.CHANNELS),np.float32)
        row = SimpleNamespace(phones=(),frames=frames)
        with self.assertRaisesRegex(ValueError,"clock"):
            study.onsets(None,[row],[frames[:70]])

    def test_contrast_arms_preserve_common_shape(self):
        x = np.random.default_rng(73).standard_normal((5,32))
        parts = contrast.decomposition(x)
        np.testing.assert_allclose(parts["full"],parts["shared"]+parts["residual"])
        np.testing.assert_allclose(parts["rotate"].mean(0),x.mean(0))
        np.testing.assert_allclose(parts["invert"].mean(0),x.mean(0))
        np.testing.assert_allclose(parts["residual"].mean(0),0.,atol=1.e-12)

    def test_matched_pairs_require_same_chunk_note_different_vowel(self):
        y = np.arange(5*32).reshape(5,32)
        i,j,delta = contrast.contrasts(y,np.array([0,0,1,3,4]),np.array([63,63,63,64,63]),
                                       np.array(["a","a","a","a","b"]))
        np.testing.assert_array_equal(i,[0,1])
        np.testing.assert_array_equal(j,[2,2])
        np.testing.assert_array_equal(delta,y[i]-y[j])

    def test_local_gallery_never_reuses_query_split(self):
        y = np.vstack([np.ones((5,32))*k for k in (1.,2.,3.)])
        ids = np.repeat(["a1","a2","b1"],5)
        local,ok = contrast.local_gallery(y,np.tile(np.arange(5),3),np.full(15,65),ids)
        np.testing.assert_array_equal(ok,np.arange(15)<10)
        np.testing.assert_allclose(local[:5],2.)
        np.testing.assert_allclose(local[5:10],1.)

    def test_intervention_relabels_exactly_one_vowel(self):
        step = 12*HOP
        row = SimpleNamespace(phones=(Phone("k",0,step),Phone("a",step,2*step),Phone("a",2*step,3*step)))
        sequence = inverse.seq.encode(row.phones,[60,61,62],36)
        midi = inverse.registers(row,sequence)
        changed = inverse.intervene(row,sequence,midi,(0,14,19),2)
        np.testing.assert_array_equal(np.flatnonzero(sequence.state!=changed.state),np.arange(12,24))
        np.testing.assert_array_equal(sequence.midi,changed.midi)
        np.testing.assert_array_equal(sequence.on,changed.on)
        self.assertTrue((changed.state[12:24]==inverse.seq.symbol("u")).all())
        with self.assertRaises(ValueError):
            inverse.intervene(row,sequence,midi,(0,2,6),2)

    def test_inverse_rejects_ties_and_invalid_competitors(self):
        y = np.ones((3,32))
        templates = np.ones((3,5,32))*2
        templates[:,2] = 1.
        templates[1,3] = 1.
        active = np.ones((3,5),bool)
        active[2,1] = False
        chosen,error,margin = inverse.inverse(y,templates,active,np.full(3,2))
        np.testing.assert_array_equal(chosen,[2,5,5])
        np.testing.assert_array_equal(error,0.)
        self.assertTrue(margin[0]>0.)
        self.assertEqual(margin[1],0.)
