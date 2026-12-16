"""Small procedural singing fixture for air-gapped round trips; no claims about quality."""
from pathlib import Path
import hashlib

import numpy as np

from .. import analysis_v2 as ac
from ..dsp import SR,HOP
from . import storage as st


def utterance(speaker,index,*,seed=2709):
    if not 0<=speaker<2 or not 0<=index<8:
        raise ValueError("Unexpected fixture")
    rng = np.random.default_rng([seed,speaker,index])
    n = 8*SR//2
    x = np.zeros(n,np.float32)
    notes,phones = [],[("pau",SR//4,60)]
    formants = ((730,1090),(270,2290),(300,870),(530,1840),(570,840))
    for j in range(7):
        a = SR//4+j*SR//2
        b = a+SR//2
        midi = int((57,60,62,64,67,65,60)[j]+index%3)
        vowel = (j+index)%5
        symbol = "aiueo"[vowel]
        initial = ("","k","s","m")[(j+index)%4]
        attack = SR//20 if initial else 0
        # The consonant precedes the beat. Keep the written events connected
        # while the observed CV begins at the earlier acoustic boundary.
        if notes:
            notes[-1][1] = a+attack
        notes.append([a+attack,b,midi,initial,symbol])
        if initial:
            phones.append((initial,a+attack,midi))
            x[a:a+attack] = .018*rng.standard_normal(attack)
        phones.append((symbol,b,midi))
        t = np.arange(b-a-attack)/SR
        freq = 440.*2**((midi-69)/12.)*(1.+.009*np.sin(t*32)+.0009*index)
        phase = 2*np.pi*np.cumsum(freq)/SR
        env = np.minimum(1,np.minimum(t,t[-1]-t)*80)
        f = np.arange(1,20)[:,None]
        gain = .3/f
        for center in (*formants[vowel],2700+speaker*430):
            d = (f*freq[0]-center*(1.+speaker*.11))/145.
            gain += np.exp(-d*d)*.44
        y = (gain*np.sin(f*phase)).sum(0)
        x[a+attack:b] = .21*env*(y+.018*rng.standard_normal(len(t)))
    phones.append(("pau",n,60))
    key = f"voice{speaker}/{index}"
    row = dict(domain="fixture",voice="voice"+str(speaker),group=key,key=key,
               split="train" if index<6 else "valid",source=hashlib.sha256(key.encode()).hexdigest(),
               style="neutral",vowel=None,phones=phones,notes=notes)
    assert len(x)%(4*HOP)==0
    return row,x,ac.analyze(x,version=ac.REFINED)


def build(path: Path):
    info = {"fixture":"Procedure only. Generated vowels for smoke testing."}
    return st.write(path,(utterance(k,i) for k in range(2) for i in range(8)),info,fixture=True)
