"""Strength and timing around musical accents, measured on a fixed score clock.

These measurements are for evaluation only. Reject uncertain real nuclei but
include every corresponding synthesized window, even a missed onset or tail.
Levels are expressed relative to the same vowel's center. A completely silent
center is counted explicitly and cannot disappear from a paired comparison.
"""
import numpy as np

from utvocal import analysis_v2 as ac
from utvocal.dsp import HOP,SR


DB = 100./np.log(10.)


def landmarks(frames,items):
    """Choose windows using the written notes and real middle voicing only."""
    n = len(items)
    if not n:
        raise ValueError("Expected a complete written song")
    starts = np.array([m.start for m in items])
    ends = np.array([m.end for m in items])
    d = ends-starts
    first = starts>np.r_[-1,ends[:-1]]
    rest = np.r_[starts[1:],ends[-1]+SR]-ends
    after = np.r_[[bool(i.initial) or i.nucleus=="N" for i in items[1:]],True]
    vowel = np.asarray([i.nucleus!="N" for i in items])
    t = (np.arange(len(frames))+.5)*HOP
    radius = np.minimum(.022*SR,d*.075)
    def point(center,width=radius):
        return np.column_stack([t.searchsorted(center-width),t.searchsorted(center+width)])
    middle = point(starts+d*.50)
    ok = vowel&(d>=.180*SR)
    real = ((frames[:,ac.STRENGTH]>.65)&(frames[:,ac.LEVEL]*DB>-45.)).astype(int)
    integral = np.r_[0,np.cumsum(real)]
    ok &= np.diff(integral[middle],axis=1)[:,0]>=np.maximum(3,.6*(middle[:,1]-middle[:,0]))
    long = ok&(d>=.360*SR)
    finish = ok&(rest>=.12*SR)
    joined = ok&(rest==0)
    held = joined&~after
    c = joined&after
    half = .015*SR
    points = dict(center=middle,early=point(starts+.22*d),late=point(starts+.78*d),
                  end=point(ends-.020*SR,half),pre=point(ends-.070*SR,half),
                  post=point(ends+.050*SR,half))
    rows = {}
    def add(key,mask,a,b="center"):
        p,q = points[a],points[b]
        use = mask&(p[:,1]>p[:,0])&(q[:,1]>q[:,0])
        if use.any():
            rows["shape_"+key] = (p[use],q[use])
    add("rise",ok,"early")
    add("attack",ok&first,"early")
    add("swell",long,"late","early")
    add("join_vowel",held,"end")
    add("join_cv",c,"end")
    add("ease",finish,"pre")
    add("release",finish,"end")
    add("last50",finish,"end","pre")
    add("trail",finish,"post")
    add("missing",ok,"center")
    # Compare sequential occurrences of the same vowel in the same register.
    # Require neither a level change nor a voicing decision from the model.
    pairs = []
    for j in np.flatnonzero(ok):
        for i in range(j-1,-1,-1):
            if starts[j]-starts[i]>6.*SR:
                break
            if (ok[i] and items[i].nucleus==items[j].nucleus and
                    abs(items[j].midi-items[i].midi)<=2):
                pairs.append((j,i))
                break
    if pairs:
        right,left = np.asarray(pairs).T
        rows["shape_repeat"] = (middle[right],middle[left])
    return rows


def measure(frames,rows):
    """Average local dB, floor silence, cap relative shifts at 30 dB."""
    level = np.maximum(-90.,frames[:,ac.LEVEL].astype(float)*DB)
    bands = frames[:,ac.BANDS].astype(float)*10.
    brightness = (np.logaddexp.reduce(bands[:,3:6],axis=1)
                  -np.logaddexp.reduce(bands[:,:2],axis=1))*DB/10.
    db,tilt = (np.r_[0.,np.cumsum(x)] for x in (level,brightness))
    def window(p,z=db,pad=-90.):
        a,b = p.T
        # Pad only beyond the available PCM. Never drop the tail of a prediction.
        left,right = np.minimum(p,len(level)).T
        return (z[right]-z[left]+pad*((b-a)-(right-left)))/(b-a)
    results = {}
    for k,(p,q) in rows.items():
        y = window(p)
        if k=="shape_missing":
            changes = (y<=-45.).astype(float)
        else:
            changes = np.clip(y-window(q),-30.,30.)
        results[k] = changes.tolist()
        if k in ("shape_swell","shape_repeat","shape_ease","shape_release"):
            slope = np.clip(window(p,tilt,0.)-window(q,tilt,0.),-30.,30.)
            results[k.replace("shape_","tilt_")] = slope.tolist()
    return results
