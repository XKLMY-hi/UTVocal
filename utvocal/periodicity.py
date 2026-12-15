"""Short-window candidate selection for strong high partials in singing."""
import numpy as np
from scipy import fft

from .dsp import SR


LO, HI = 40, 686
WINDOW = 2048
NFFT = 4096


def valleys(frames):
    """Cumulative mean normalized difference with overlap-compensated pairs."""
    if frames.ndim!=2 or frames.shape[1]!=WINDOW:
        raise ValueError("Expected a batch of 2,048-sample windows")
    x = frames-frames.mean(1,keepdims=True)
    corr = fft.irfft(np.abs(fft.rfft(x,n=NFFT))**2,axis=1)[:,:HI+2]
    energy = np.pad(np.cumsum(x*x,axis=1,dtype=np.float64),((0,0),(1,0)))
    lag = np.arange(HI+2)
    total = energy[:,WINDOW-lag]+energy[:,-1:]-energy[:,lag]
    diff = np.maximum(0,total-2*corr)/(WINDOW-lag)
    cmnd = diff[:,1:]*lag[1:]/np.maximum(np.cumsum(diff[:,1:],axis=1),1e-12)
    center = cmnd[:,LO-1:HI]
    local = (center<cmnd[:,LO-2:HI-1])&(center<=cmnd[:,LO:HI+1])
    cost = np.where(local,center,np.inf)
    best = cost.min(1,keepdims=True)
    first = np.argmax(cost<=np.minimum(.65,best+.07),1)+LO
    return cmnd,cost,best[:,0],first


def select(cmnd,cost,best,first,*,radius=.125):
    # A high partial can introduce another local minimum less than one
    # semitone before the fundamental. Avoid jumping to a different octave
    # while selecting the strongest nearby match to the original waveform.
    if not 0 <= radius < .5:
        raise ValueError("Expected a relative lag extension in [0, 0.5)")
    pick = first
    if radius:
        nearby = np.arange(LO,HI+1)[None,:] <= first[:,None]*(1.+radius)
        candidate = np.argmin(np.where(nearby,cost,np.inf),1)+LO
        pick = np.where(best<=.65,candidate,first)
    row = np.arange(len(cmnd))
    a,b,c = (cmnd[row,pick+i-1] for i in (-1,0,1))
    dx = (.5*(a-c)/np.maximum(a+c-2*b,1e-12)).clip(-.5,.5)
    hz = SR/(pick+dx)
    confidence = np.where(best<=.65,np.clip(1-b,0,1),0.)
    return hz,confidence


def periodic(frames,*,radius=.125):
    return select(*valleys(frames),radius=radius)
