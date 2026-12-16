"""Run this copied file as the isolated child, from inside the scratch directory."""
import json
from pathlib import Path
import sys


def forbidden(*args,**options):
    raise RuntimeError("Source audio or unit renderer reached during score-only synthesis")


def guarded():
    root = Path.cwd().resolve()
    if Path(__file__).parent.resolve()!=root or not sys.flags.isolated:
        raise ValueError("Use the isolated launcher")
    sys.path.insert(0,str(root))
    import numpy as np
    import soundfile as sf
    import torch
    import scipy.signal
    from utvocal import __main__ as cli, score, phrase, voicebank, inference, runtime_v2, resampling
    # Test sentinels for paths used by the unit renderer. These changes
    # exist only in this short-lived process. This is not an OS sandbox.
    voicebank.scan = phrase.scan = inference.load_audio = phrase.load_audio = forbidden
    score.layout = phrase.layout = forbidden
    phrase.PhraseRenderer.prepare = phrase.PhraseRenderer.render = forbidden
    runtime_v2.V2Codec.encode = runtime_v2.V2Codec.prepare = forbidden
    resampling.to_48k = scipy.signal.resample = scipy.signal.resample_poly = forbidden
    sf.read = sf.blocks = forbidden
    open_sound = sf.SoundFile.__init__
    def only_write(self,file,mode="r",*args,**options):
        if mode not in ("w","x") or not hasattr(file,"write"):
            forbidden()
        return open_sound(self,file,mode,*args,**options)
    sf.SoundFile.__init__ = only_write
    inputs = json.loads(Path("inputs.json").read_text("utf8"))
    observed = set()
    allowed = {root/name for name in inputs.values()}
    allowed.update(root/name for name in ("flat.json","auto.json"))
    targets = {root/name for name in ("flat.wav","auto.wav","expression.wav","without-heads.wav","audit.json")}
    def check(event,args):
        if event in ("subprocess.Popen","os.system","os.startfile","os.exec","os.spawn",
                     "socket.connect","socket.getaddrinfo"):
            raise RuntimeError("No external commands or network in score rendering")
        if event!="open" or not isinstance(args[0],(str,bytes)):
            return
        from os import fsdecode
        f = Path(fsdecode(args[0])).resolve()
        if f in allowed:
            observed.add(f.name)
            return
        mode = args[1] or ""
        if f in targets and ("x" in mode or "w" in mode):
            return
        if f.suffix.lower() in (".pyc",".py",".pyd",".dll"):
            return
        if f.name in ("RECORD","METADATA","entry_points.txt","top_level.txt"):
            return
        raise RuntimeError("Unexpected file access in renderer: "+str(f))
    sys.addaudithook(check)
    def args(names):
        return [v for k in names.split() for v in ("--"+k,inputs[k])]
    cli.main(["score-plan",inputs["score"],"auto.json",*args("timing tuner intonation pitch-profile"),
              "--pitch-detail","both"])
    state = json.loads(Path("auto.json").read_text("utf8"))
    s = score.read_ust(Path(inputs["score"]))
    t = (np.arange(len(state["cents_from_A4"]))+.5)*state["hop"]-state["lead"]
    index = np.maximum(0,np.searchsorted([n.start for n in s.notes],t,side="right")-1)
    straight = np.array([100.*(n.midi-69) for n in s.notes])[index]
    with Path("flat.json").open("x") as f:
        json.dump(dict(state,cents_from_A4=straight.tolist()),f)
    fixed = [*args("timing tuner field joint-model checkpoint profile code-model upper-model"),
             "--texture","flow8","--device","cpu","--bound-energy","--anchor","mean100","--peak-dbfs","-1"]
    for name in ("flat","auto","expression","without-heads"):
        curve = "flat.json" if name=="flat" else "auto.json"
        heads = [] if name=="without-heads" else [*args("onset-profile"),"--onset-strength","0.8"]
        effects = args("techniques expressions rough-model singer-prior effort-model") if name=="expression" else []
        cli.main(["score-render",inputs["score"],name+".wav",*fixed,*heads,*effects,"--pitch",curve])
    if not set(inputs.values())<=observed:
        raise ValueError("Several selected inputs were never opened")
    if any(not Path(m.__file__).resolve().is_relative_to(root) for k,m in tuple(sys.modules.items())
           if k=="utvocal" or k.startswith("utvocal.")):
        raise ValueError("Loaded a different UTVocal source tree")
    with Path("audit.json").open("x") as f:
        json.dump(dict(inputs=sorted(observed),torch=torch.__version__,numpy=np.__version__,device="cpu",
                       isolated=bool(sys.flags.isolated)),f,allow_nan=False)


if __name__=="__main__":
    guarded()
