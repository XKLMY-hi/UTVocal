"""Ground-truth clocks must never enter score synthesis."""
from dataclasses import replace
import unittest

import numpy as np

from experiments import svs_score_audio as bench,svs_singing as analysis,svs_phrasing as phr
from experiments import svs_gestures as gestures,svs_wave_detail as detail
from experiments import compare_svs_songs as contrast
from experiments import svs_detection as detection
from experiments import svs_diction as diction,initial_probe as phone
from experiments import svs_transfer as transfer
from experiments import svs_dynamics as dynamics,svs_vowel_edges as edges
from experiments import vocal_phrases as shapes
from utvocal import acoustic as am,analysis_v2 as ac,articulation as art,score
from utvocal.dsp import HOP,SR
from utvocal.svs import balance,interpretation as ip,musicianship as mu


class SingingTests(unittest.TestCase):
    def setUp(self):
        self.items = (art.Mora(0,SR,69,"","a"),art.Mora(SR,3*SR//2,74,"k","i"),
                      art.Mora(SR*6,SR*7,69,"m","o"))
        self.s = bench.sheet(self.items)

    def test_phrase_envelope_uses_written_edges_and_counts_missing_synthesis(self):
        p = np.full((1600,ac.CHANNELS),.9,np.float32)
        p[:,ac.LEVEL] = -24./shapes.DB
        p[290:300,ac.LEVEL] -= 6./shapes.DB
        p[1390:1400,ac.LEVEL] -= 4./shapes.DB
        p[1400:,ac.LEVEL] -= 60./shapes.DB
        times = shapes.landmarks(p,self.items)
        q = shapes.measure(p,times)
        self.assertEqual(len(q["shape_attack"]),2)
        self.assertEqual(len(q["shape_join_cv"]),1)
        self.assertNotIn("shape_join_vowel",q)
        np.testing.assert_allclose(q["shape_release"],[-6.,-4.],atol=1.e-4)
        np.testing.assert_allclose(q["shape_last50"],[-6.,-4.],atol=1.e-4)
        self.assertEqual(q["shape_trail"][-1],-30.)
        np.testing.assert_allclose(shapes.measure(p[:300],times)["shape_missing"],[0.,0.,1.])
        p[:300,ac.LEVEL] -= 42./shapes.DB
        self.assertEqual(shapes.measure(p,times)["shape_missing"],[1.,1.,0.])
        self.assertEqual(len(shapes.landmarks(p,self.items)["shape_missing"][0]),1)

    def test_diction_uses_written_clock_and_silent_padding(self):
        marks = np.array([[0,0],[SR-1000,SR+400],[6*SR-700,6*SR+20]])
        y,w = diction.locations(self.items,marks)
        np.testing.assert_array_equal(y,[phone.ROWS.index("k"),phone.ROWS.index("m")])
        np.testing.assert_array_equal(w["beat"],[SR,6*SR])
        np.testing.assert_array_equal(w["nucleus"],marks[1:,1])
        p = np.full((40,ac.CHANNELS),.6,np.float32)
        regions = diction.windows(p,np.array([0,40*HOP]))
        self.assertLess(regions[0,0,ac.LEVEL],-2.)
        self.assertLess(regions[1,-1,ac.LEVEL],-2.)
        self.assertAlmostEqual(float(regions[0,-1,ac.LEVEL]),.6)

    def test_same_evaluation_windows_when_the_key_is_manually_edited(self):
        s = transfer.test_score(60)
        self.assertEqual(s.samples%(4*HOP),0)
        frames = np.zeros((s.samples//HOP,ac.CHANNELS))
        frames[:,ac.LEVEL] = -.55
        frames[:,ac.STRENGTH] = 1.
        frames[:,ac.PITCH] = -600.
        grid,hits,n = transfer.readout(frames,s,63)
        self.assertEqual(hits,n)
        other,errors,count = transfer.readout(frames,s,60)
        self.assertEqual((errors,count),(0,n))
        np.testing.assert_array_equal(grid,other)
        with self.assertRaises(ValueError):
            transfer.readout(frames[:80],s,60)

    def test_vowel_centers_and_attack_attribution(self):
        marks = np.array([[0,0],[SR-4800,SR+480],[6*SR-1440,6*SR]])
        windows,labels,notes,groups = edges.layout(self.items,marks,self.s.samples//HOP)
        self.assertEqual(len(windows["written"]),3)
        self.assertNotEqual(windows["aligned"][0],windows["written"][0])
        np.testing.assert_array_equal(notes,[69,74,69])
        orig = dict(written=labels,aligned=labels)
        changed = dict(written=np.array([5,*labels[1:]]),aligned=labels)
        stats = edges.aggregate(labels,groups,orig,changed)
        self.assertEqual(stats["vowel/a"]["lost_but_aligned"],1)
        self.assertEqual(stats["all"]["rejected"],1)
        self.assertEqual(stats["all"]["center_lost"],0)

    def test_gain_invariant_modulation_and_total_silence(self):
        n = 120
        x = np.zeros((n,ac.CHANNELS))
        phase = np.arange(n)*2*np.pi*6./200.
        x[:,ac.PITCH] = 51.*np.sin(phase)
        x[:,ac.LEVEL] = -.5+.05*np.sin(phase)
        x[:,ac.ACTIVE] = 1.
        y = x.copy()
        y[:,ac.LEVEL] += .06
        y[:,ac.PITCH] += 700.
        z = np.zeros_like(x)
        g = {k:dynamics.changes(p,[(0,4,110)]) for k,p in zip(("human","match","silent"),(x,y,z))}
        r = dynamics.compare(g)
        self.assertGreater(r["match"]["pitch_am"]["sung"],.999)
        self.assertLess(r["match"]["level10"]["mae"],1.e-6)
        self.assertEqual(r["silent"]["coverage"]["mae"],1.)
        self.assertEqual(r["silent"]["pitch_am"]["sung"],0.)
        self.assertEqual(dynamics.reduce([r,r])["human"]["env40"]["n"],2)

    def test_transition_study_preserves_rests_and_relative_key(self):
        from utvocal.svs import glide
        from experiments import svs_glides
        units = am.units(self.items)
        positions,_,diff,_,x = glide.events(units)
        np.testing.assert_array_equal(positions,[SR])
        np.testing.assert_array_equal(diff,[500.])
        net = glide.Glide(glide.Structure()).eval()
        base = score.pitch_plan(units,self.s.samples,0,vibrato=False)
        out,_ = svs_glides.glissando(net,.7,units,0,base,base,base)
        higher = am.units(tuple(replace(v,midi=v.midi+5) for v in self.items))
        np.testing.assert_array_equal(glide.events(higher)[-1],x)
        np.testing.assert_allclose(glide.predict(net,higher,0,base+500.,.7),out+500.,atol=1.e-4)
        t = (np.arange(len(base))+.5)*HOP
        mask = abs(t-SR)>glide.SPAN*SR
        np.testing.assert_array_equal(base[mask],out[mask])
        np.testing.assert_array_equal(glide.predict(net,units[:1],0,base,1.),base)

    def test_exact_clock_and_leap(self):
        parts = list(bench.sections(self.s))
        self.assertEqual([len(s.notes) for _,s in parts],[2,1])
        recovered = []
        for offset,segment in parts:
            self.assertEqual(offset%HOP,0)
            for n in segment.notes:
                recovered.append(replace(n,start=n.start+offset,end=n.end+offset))
        self.assertEqual(tuple(recovered),self.s.notes)
        t = np.arange(25,7000,10)
        pitches = np.where((t>=1000)&(t<1500),500.,0.)
        grid = np.asarray([(m.start,m.end,m.midi) for m in self.items])
        f = np.column_stack((pitches,pitches))
        song = analysis.jp.tp.song("demo",grid,f,self.s.samples,np.array([0,3,1]))
        masks,_,_,_,_ = analysis.regions(song)
        self.assertEqual(masks["legato"].sum(),16)
        np.testing.assert_array_equal(masks["leap"],masks["legato"])
        self.assertEqual(masks["all"].sum(),248)
        x = score.pitch_plan(song.units,song.samples,0,flat=True)
        stats = analysis.assess(song,x)
        self.assertEqual(stats["parts"]["all"]["mae"],0.)
        self.assertEqual(stats["held"]["gap"],0.)
        self.assertEqual(stats["held"]["notes"],3)

    def test_missing_detections_and_octaves_count(self):
        tests = np.array([0.,np.nan,100.,1200.,33.])
        outcome = bench.distances(tests,np.zeros(5),np.array([True]*4+[False]))
        self.assertEqual(outcome,dict(n=4,measured=3,within50=1,over200=1,octave=1,penalty=125.))
        self.assertIsNone(bench.distances(tests,np.zeros(5),np.zeros(5,bool)))

    def test_coverage_can_hide_worse_detected_pitch(self):
        # Half the frames are missing in the first signal. It is more
        # accurate on the frames which *are* detected.
        a = bench.distances(np.array([20.,np.nan,60.,np.nan]),np.zeros(4),np.ones(4,bool))
        b = bench.distances(np.full(4,60.),np.zeros(4),np.ones(4,bool))
        self.assertEqual(detection.observed(a),(.5,40.))
        parts = detection.decompose(a,b)
        self.assertEqual(parts,dict(gain=60.,coverage_component=75.,error_component=-15.,
                                   detected_gain=-20.,coverage_points=50.,half_penalty_gain=10.))
        self.assertEqual(detection.decompose(b,a),{k:-v for k,v in parts.items()})

    def test_common_pitch_intersects_both_outputs_and_the_reference_mask(self):
        from experiments import svs_common_pitch as common
        a = np.array([np.nan,75.,300.,50.,0.])
        b = np.array([0.,np.nan,50.,60.,1200.])
        ref = np.zeros(5)
        mask = np.arange(5)<4
        row = common.overlap(a,b,ref,mask)
        self.assertEqual(row,dict(n=4,shared=2,rule=125.,auto=55.,uncapped_rule=175.,
                                  uncapped_auto=55.,hits_rule=1,hits_auto=1))
        sums,d = common.paired([[dict(all=row)],[dict(all=row)]*2])
        self.assertEqual(sums["all"],dict(n=12,shared=6,hits_rule=3,hits_auto=3))
        self.assertEqual(d["all.capped"]["gain"],70.)
        self.assertEqual(d["all.uncapped"]["gain"],120.)
        self.assertEqual(d["all.within50"]["gain"],0.)
        with self.assertRaises(ValueError):
            common.overlap(a,b,ref,np.arange(5)<2)

    def test_detection_decomposition_preserves_weighting_and_rejects_undefined_means(self):
        a = dict(n=10,measured=9,penalty=29.)
        b = dict(n=10,measured=10,penalty=20.)
        def song(x,y):
            return dict(left=dict(reference=dict(all=x)),right=dict(reference=dict(all=y)))
        result = detection.summarize(dict(nit=[song(a,b)],pjs=[song(b,a)]*4),"left","right")
        self.assertEqual(result["all.gain"]["gain"],0.)
        self.assertEqual(result["all.gain"]["wins"],1)
        for bad in (dict(a,n=11),dict(a,measured=0),dict(a,penalty=19.),dict(a,penalty=float("nan"))):
            with self.assertRaises(ValueError):
                detection.decompose(bad,a)

    def test_paired_bootstrap_uses_singers_as_clusters_and_entire_songs(self):
        # Unequal song counts must not over-weight the second artist.
        groups = [[dict(error=-2.)],[dict(error=1.) for _ in range(12)]]
        x = contrast.paired(groups,100)
        self.assertEqual(x["error"],dict(gain=-.5,low=-.5,high=-.5,wins=12,ties=0,
                                         songs=13,nit=-2.,pjs=1.))
        groups[0].append(dict(error=float("nan")))
        with self.assertRaises(ValueError):
            contrast.paired(groups,100)

    def test_phrase_dynamics_are_gain_invariant_but_silence_counts(self):
        y = np.array([-30.,-20.,-19.,-28.])
        a = phr.energy(y,y+3.)
        b = phr.energy(np.full_like(y,-100.),y)
        self.assertEqual(a["correct"],2)
        self.assertEqual(a["db"],0.)
        self.assertEqual(b["quiet"],4)
        self.assertEqual(b["correct"],0)
        self.assertEqual(phr.combine([a,b])["windows"],8)

    def test_shared_post_gain_uses_rendered_audio_without_moving_pitch(self):
        from experiments import svs_exchange as ex
        marks = np.asarray([[0,0],[SR-2400,SR],[6*SR-2400,6*SR]])
        x = (.06*np.sin(2.*np.pi*260*np.arange(self.s.samples)/SR)).astype(np.float32)
        frames = np.zeros((len(x)//HOP,ac.CHANNELS),np.float32)
        frames[:,ac.LEVEL] = -.6
        goals = np.array([[-12.]*5,[18.]*5,[0.]*5])
        y = ex.adjust(x,frames,self.items,marks,goals,1.)
        self.assertEqual(x.shape,y.shape)
        np.testing.assert_array_equal(np.signbit(x),np.signbit(y))
        self.assertLess(float(np.std(y[:SR//2])),float(np.std(x[:SR//2])))
        self.assertGreater(float(np.std(y[SR:SR*3//2])),float(np.std(x[SR:SR*3//2])))
        self.assertLessEqual(float(abs(y).max()),.06*10.**(8./20)+1.e-6)
        np.testing.assert_array_equal(ex.adjust(x,frames,self.items,marks,goals,0.),x)

    def test_vibrato_metric_rejects_slides_and_ignores_phase_or_key(self):
        t = np.arange(.64,step=.01)
        glide = t*250.-70.
        self.assertEqual(gestures.periodic(t,glide),(0.,0.))
        for phase in (.0,1.,2.5):
            pitch = glide+1200.+65.*np.cos(phase+t*2.*np.pi*5.8)
            depth,hz = gestures.periodic(t,pitch)
            self.assertAlmostEqual(depth,65.)
            self.assertAlmostEqual(hz,5.8)

    def test_silence_rejects_each_written_vowel_even_with_identical_templates(self):
        frames = np.zeros((8*SR//HOP,ac.CHANNELS))
        frames[:,ac.LEVEL] = -2.
        z = bench.sung_vowels(frames,self.items,np.zeros((128,5,32)))
        self.assertEqual((z["total"],z["hit"],z["rejected"]),(3,0,3))
        self.assertEqual(z["macro"],0.)

    def test_waveform_study_includes_voicing_failures(self):
        n = detail.LENGTH
        p = np.zeros((n,ac.CHANNELS))
        p[:,ac.STRENGTH] = 1.
        y = p.copy()
        y[:,ac.STRENGTH] = 0.
        wave = np.sin(np.arange(n*HOP)*.1)
        r = detail.metric(p,y,wave,wave)
        self.assertEqual((r["voiced"],r["detected"],r["hit"]),(n-16,0,0))
        self.assertEqual(r["crest_db"],0.)

    def test_bank_style_replaces_only_eligible_long_notes(self):
        class Performer:
            def plan(self,units,samples,lead):
                c = mu.clock(units,samples,lead)
                raw = np.tile([0.,0.,.75,.1],(len(c.base),1))
                return c,raw
        m = ip.Interpretation(Performer(),None,ip.Amounts())
        u = am.units(self.items)
        x,center,_ = m.curves(u,self.s.samples,0)
        y,_,_ = m.curves(u,self.s.samples,0,bank_sustain=True)
        self.assertGreater(abs(x[50:150]-center[50:150]).max(),40.)
        np.testing.assert_array_equal(y[50:150],center[50:150])
        np.testing.assert_array_equal(y[210:290],x[210:290])
        self.assertGreater(abs(y[210:290]-center[210:290]).max(),20.)

    def test_band_power_and_manual_pitch_are_independent(self):
        p = np.zeros((8,ac.CHANNELS),np.float32)
        p[:,ac.STRENGTH] = [0.,.3,.6,.7,.85,.9,1.,1.]
        p[:,ac.ACTIVE] = 1.
        p[:,ac.LEVEL] = -.4
        p[:,ac.BANDS] = -.4-np.log(12.)/10.
        p[:,ac.ENV] = np.where(np.array(ac.KNOTS)<1000.,0.,-1.)
        original = p.copy()
        for mode in balance.MODES:
            result = balance.match(p,mode)
            np.testing.assert_array_equal(original,p)
            np.testing.assert_array_equal(result[:3],p[:3])
            np.testing.assert_array_equal(result[:,ac.ENV],p[:,ac.ENV])
            np.testing.assert_array_equal(result[:,balance.BANDS.stop:],p[:,balance.BANDS.stop:])
            power = np.exp(10.*result[:,ac.BANDS]).sum(-1)
            np.testing.assert_allclose(power,np.exp(10.*p[:,ac.LEVEL]),rtol=2.e-6)
            shifted = p.copy()
            shifted[:,ac.PITCH] = np.arange(len(p))*100.
            y = balance.match(shifted,mode)
            np.testing.assert_array_equal(result[:,ac.BANDS],y[:,ac.BANDS])
            if mode!="none":
                self.assertLess(result[-1,ac.BANDS.start+2],p[-1,ac.BANDS.start+2]-.2)
