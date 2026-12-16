"""Keep the diffuse voice spectrum consistent with the adapted harmonic envelope.

The score predicts broadband power and harmonics independently. Adaptation
moves the vowel resonances, so a former resonance can end up in a deep trough
of the new voice. Do not let an old noisy band fill that trough. Work on a
continuous frequency grid independent of pitch edits or speaker identity.
"""
import numpy as np

from .. import analysis_v2 as ac
from ..joint import tract


BANDS = slice(ac.BANDS.start,ac.BANDS.start+6)
GRID = np.arange(25.,6500.,50.)
BASIS = tract.weights(tract.FREQ,GRID).T.astype(np.float32)
STARTS = np.searchsorted(GRID,ac.EDGES[:6])
MODES = ("none","limit","shared","partial","tight")


def match(controls,mode):
    if mode not in MODES:
        raise ValueError("Unknown harmonic and noise balance")
    if (controls.ndim!=2 or controls.shape[-1]!=ac.CHANNELS or
            not np.issubdtype(controls.dtype,np.floating) or not np.isfinite(controls).all()):
        raise ValueError("Use finite aligned acoustic predictions")
    if mode=="none":
        return controls
    q = controls[:,ac.STRENGTH]*controls[:,ac.ACTIVE]
    voiced = q>.65
    if not voiced.any():
        return controls
    # Integrate the continuous short-term envelope in each low band. Preserve
    # power below 6.5 kHz and leave upper-band energy and flatness intact.
    env = controls[voiced,ac.ENV]
    profile = np.exp(10.*(env@BASIS))
    power = np.add.reduceat(profile,STARTS,axis=-1)
    observed = controls[voiced,BANDS].astype(float)
    previous = np.exp(10.*observed)
    total = previous.sum(-1,keepdims=True)
    target = power*(total/power.sum(-1,keepdims=True))
    if mode in ("tight","limit"):
        target = np.minimum(previous,target*(4. if mode=="limit" else 1.))
    t = np.clip((q[voiced]-.65)/.30,0.,1.)[:,None]
    if mode=="partial":
        t *= .5
    z = 10.*observed
    z += t*(np.log(target)-z)
    z += np.log(total/np.exp(z).sum(-1,keepdims=True))
    out = controls.copy()
    out[voiced,BANDS] = z/10.
    # Keep the onset channel on the same definition as acoustic.controls.
    out[1:,ac.ONSET] = np.maximum(np.diff(out[:,ac.BANDS],axis=0),0.).mean(-1)
    if not np.isfinite(out).all():
        raise ValueError("Invalid prepared band energies")
    return out
