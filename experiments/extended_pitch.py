"""Independent 50 ms meters with fixed limits for octave-edit diagnostics.

The target never enters either pitch estimator. The historical result is
always retained. Changes due to search range are reported symmetrically,
including previously correct readings broken by the wider search.
"""
import numpy as np

from experiments import check_pitch
from utvocal.dsp import SR,HOP


SIZE = SR//20
MIN_HZ = 45
MAX_HZ = 1800
LOW = int(SR/MAX_HZ)
HIGH = int(np.ceil(SR/MIN_HZ))


def summary(x):
    if x.ndim!=2 or x.shape[1]!=SIZE or not len(x) or not np.isfinite(x).all():
        raise ValueError("Require finite 50 ms windows")
    x = x.astype(float)-x.mean(1,keepdims=True,dtype=float)
    support = SIZE-HIGH-1
    energy = np.pad(np.cumsum(x*x,axis=1),((0,0),(1,0)))
    lags = np.arange(1,HIGH+2)
    spectrum = np.fft.rfft(x,n=2*SIZE)
    # Correlation uses the entire available overlap for each candidate.
    corr = np.fft.irfft(abs(spectrum)**2)[:,lags]
    den = energy[:,SIZE-lags]+energy[:,-1:]-energy[:,lags]
    similarity = 2*corr/np.maximum(den,1.e-12)
    # Difference curve uses the same support for every lag.
    segment = np.fft.rfft(x[:,:support],n=2*SIZE)
    partial = np.fft.irfft(spectrum*segment.conj())[:,lags]
    delta = energy[:,support:support+1]+energy[:,support+lags]-energy[:,lags]-2*partial
    normalized = delta*lags/np.maximum(1.e-12,np.cumsum(delta,axis=1))
    audible = energy[:,-1]>SIZE*.004**2
    return similarity,normalized,audible


def peaks(x):
    """Highest-frequency near-global autocorrelation peak and first difference valley."""
    similarity,cost,audible = summary(x)
    def locate(v,inverted):
        a,b,c = (v[:,LOW-2+j:HIGH-1+j] for j in range(3))
        if inverted:
            local = (b<=a)&(b<c)&(b<.15)
            i = np.where(local.any(1),local.argmax(1),b.argmin(1))
            valid = (b.min(1)<.35)&audible
        else:
            local = np.where((b>a)&(b>=c),b,0.)
            i = (local>=.95*local.max(1,keepdims=True)).argmax(1)
            valid = (local.max(1)>=.75)&audible
        j = np.arange(len(v))
        u,m,w = (y[j,i] for y in (a,b,c))
        d = u+w-2*m
        shift = np.divide(.5*(u-w),d,out=np.zeros_like(d),where=abs(d)>1.e-12)
        return np.where(valid,SR/(i+LOW+shift.clip(-.5,.5)),np.nan)
    return locate(similarity,False),locate(cost,True)


def analyze(windows):
    if len(windows)>128:
        return np.concatenate([analyze(windows[i:i+128]) for i in range(0,len(windows),128)],axis=1)
    wide,alternative = peaks(windows)
    original = check_pitch.track(windows.reshape(-1),max_hz=1200.)[::SIZE//(2*HOP)]
    if len(original)!=len(windows):
        raise ValueError("Pitch analysis clock mismatch")
    return np.stack([original,wide,alternative])


def compare(estimated,nominal):
    if (estimated.shape!=(3,len(nominal)) or nominal.ndim!=1 or not len(nominal)
            or not np.isfinite(nominal).all() or (nominal<=0.).any()):
        raise ValueError("Mismatched pitch estimates")
    errors = abs(1200*np.log2(estimated/nominal))
    hits = errors<=50.
    octave = abs(errors-1200.)<=50.
    outside = (nominal>1200.) | (nominal<80.)
    agreement = abs(1200.*np.log2(estimated[1]/estimated[2]))<=35.
    strong = agreement & hits[1] & hits[2]
    masks = dict(total=np.ones_like(outside),inside=~outside,above=nominal>1200.,below=nominal<80.,
                 original_octave=octave[0],original_miss=~hits[0])
    report = {}
    for name,w in masks.items():
        def n(p):
            return int((w&p).sum())
        report[name] = dict(n=int(w.sum()),hit=[n(t) for t in hits],octave=[n(t) for t in octave],
                            available=[n(np.isfinite(t)) for t in estimated],agree=n(agreement),
                            consensus=n(strong),new=n(strong & ~hits[0]),lost=n(~strong & hits[0]),
                            outside=n(outside))
    return report
