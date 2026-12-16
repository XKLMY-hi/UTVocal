import dataclasses
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from experiments import register_response as audit
from utvocal.joint import acoustics, register_response as rr, tract as tr
from utvocal.joint.profile import Profile


class RegisterResponse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.field = tr.Field(np.zeros((tr.K,tr.B,tr.N)),harmonic=True)
        cls.profile = Profile("0"*64,(3,)*tr.K,np.zeros((tr.K,tr.N)))
        cls.note = np.repeat([54.,60.,66.],tr.K)
        cls.v = np.tile(np.arange(tr.K),3)
        cls.shape = tr.zero_gain(.14*np.cos(np.arange(tr.N)/4.)[None,:]*(np.arange(tr.K)+1)[:,None]/4.)
        cls.real = np.vstack([cls.field.predict(m,np.arange(tr.K),cls.shape*(m-60.)/12.) for m in (54,60,66)])
        cls.candidate = rr.fit(cls.field,cls.profile,cls.note,cls.v,cls.real,.25)

    def test_hold_constant_pitch_for_flat_response(self):
        x = rr.fit(self.field,self.profile,self.note,self.v,np.zeros_like(self.real),.25)
        np.testing.assert_array_equal(x.slope,0.)
        np.testing.assert_array_equal(x.offset([35,48,84]),0.)
        one = Profile("1"*64,(1,)*tr.K,self.profile.code)
        single = rr.fit(self.field,one,self.note[:5],self.v[:5],self.real[:5],1.)
        np.testing.assert_array_equal(single.slope,0.)

    def test_learn_a_slope_clip_at_endpoints(self):
        y = self.candidate
        np.testing.assert_array_equal(y.offset(60),0.)
        for a,b in ((34,54),(66,82)):
            np.testing.assert_array_equal(y.offset(a),y.offset(b))
        pred = np.vstack([audit.surface(self.field,y,n) for n in (54.,60.,66.)])
        self.assertLess(np.mean(abs(pred-self.real)),np.mean(abs(self.real))*.35)
        np.testing.assert_array_equal(y.profile.code,self.profile.code)
        self.assertFalse(y.slope.flags.writeable)
        self.assertFalse(y.bounds.flags.writeable)

    def test_only_the_nominal_grid_sees_a_change(self):
        p = acoustics.Projection(self.field)
        base = p.bank(self.profile.code)
        variant = self.candidate.project(p)
        np.testing.assert_array_equal(base.global_shape,variant.global_shape)
        np.testing.assert_array_equal(base.vowels[60],variant.vowels[60])
        self.assertGreater(float(abs(base.vowels[66]-variant.vowels[66]).max()),.01)
        for n in (54,57,60,64,66):
            np.testing.assert_allclose(variant.vowels[n],audit.surface(self.field,self.candidate,n),atol=2.e-7)
        with self.assertRaisesRegex(ValueError,"Wrong frequency field"):
            self.candidate.bank(SimpleNamespace(proof={"field":"x"}))

    def test_missing_vowel_needs_explicit_transfer(self):
        keep = self.v!=2
        profile = Profile("0"*64,(3,3,0,3,3),self.profile.code)
        data = (self.field,profile,self.note[keep],self.v[keep],self.real[keep],.25)
        hidden = rr.fit(*data)
        estimated = rr.fit(*data,transfer=True)
        np.testing.assert_array_equal(hidden.slope[2],0.)
        self.assertGreater(float(abs(estimated.slope[2]).max()),0.)
        for x in (hidden,estimated):
            self.assertEqual(x.profile.coverage[2],0)
        with self.assertRaises(ValueError):
            rr.fit(self.field,self.profile,*data[2:])

    def test_json_round_trip_and_rejections(self):
        with TemporaryDirectory() as root:
            p = Path(root)/"voice.json"
            self.candidate.save(p)
            other = rr.Response.load(p)
            np.testing.assert_array_equal(other.slope,self.candidate.slope)
            np.testing.assert_array_equal(other.bounds,self.candidate.bounds)
            with self.assertRaises(FileExistsError):
                other.save(p)
            doc = json.loads(p.read_text(encoding="utf8"))
            doc["bounds"][0] = [67,60,52]
            p.write_text(json.dumps(doc),encoding="utf8")
            with self.assertRaises(ValueError):
                rr.Response.load(p)
        with self.assertRaises(ValueError):
            dataclasses.replace(self.candidate,slope=np.zeros((tr.K,tr.N+1)))
        with self.assertRaises(ValueError):
            dataclasses.replace(self.candidate,slope=np.full((tr.K,tr.N),np.nan))
        with self.assertRaises(ValueError):
            self.candidate.offset(200.)

    def test_support_is_disjoint(self):
        grid = SimpleNamespace(count=np.ones((3,5),int),pitch=self.note.reshape(3,5),env=self.real.reshape(3,5,32))
        fixed = audit.fit(self.field,"0"*64,grid,1,3,(.25,))
        grid.env = grid.env.copy()
        grid.env[1] = 999.
        grid.env[:,3] = -200.
        after = audit.fit(self.field,"0"*64,grid,1,3,(.25,))
        np.testing.assert_array_equal(after["static"].code,fixed["static"].code)
        np.testing.assert_array_equal(after["0.25"].slope,fixed["0.25"].slope)
        self.assertEqual(after["static"].coverage,(2,2,2,0,2))
