"""Create a private offline player for the first locked model and, optionally, UTAU.

Only the importer reads the voicebank for the neural conditions. No training
data, measured singing, cached PCM, private pitch profiles or test songs.
"""
import argparse
import base64
import json
from pathlib import Path
import sys

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf
import torch

from experiments import listen_sora as demo
from utvocal import acoustic, analysis_v2 as ac, articulation, expression, score, voicebank
from utvocal.__main__ import export_wave
from utvocal.dsp import HOP,SR
from utvocal.joint import profile
from utvocal.provenance import sha256
from utvocal.svs import accent, artifact, runtime
from utvocal.svs.preview import propose


NEURAL = {
    "auto":("模型 · 自动演唱","使用独立元音提取的静态参数。音高、咬字与强弱从谱面预测。"),
    "light":("模型 · 轻颤音","把额外颤音深度调到四分之一。可以留意最后一个「た」的持续音。"),
    "center":("模型 · 关闭颤音","关闭额外的周期颤动。仍保留音高中心、滑音、起音和力度变化。"),
    "rule-pitch":("模型 · 规则音高","只将音高换成固定滑音与规则颤音。其他控制和自动演唱相同。"),
    "curves":("模型 · 五条表情","在自动演唱上加入手绘的张力、力度、声带紧张度、性别和气声曲线。"),
}
CLASSIC = {
    "utau-rule":("原版 · 规则音高","原版 UTAU 调用声库采样，使用与模型规则组相同的音高指令。"),
    "utau-pitch":("原版 · 自动音高","原版 UTAU 调用声库采样，接收模型预测的完整音高曲线。"),
    "utau-shared":("原版 · 自动音高和强弱","原版 UTAU 接收同一自动音高，再按自己的输出和相同的音节强弱目标调整增益。"),
}
PAIRS = (
    ("同一自动音高和强弱目标","auto","utau-shared"),
    ("自动演唱与原版规则调教","auto","utau-rule"),
    ("同一规则音高，换合成器","rule-pitch","utau-rule"),
    ("原版更换音高","utau-pitch","utau-rule"),
    ("只替换模型的音高","auto","rule-pitch"),
    ("原深度与四分之一颤音","auto","light"),
    ("轻颤音与关闭颤音","light","center"),
    ("手绘表情开关","auto","curves"),
)


def player(path,sheet,tracks):
    """Embed aligned lossless output and input pitch only. No runtime paths."""
    if set(tracks) not in (set(NEURAL),set(NEURAL)|set(CLASSIC)):
        raise ValueError("Incomplete or unexpected listening group")
    labels = NEURAL|CLASSIC
    rows = []
    for name,(pcm,pitch) in tracks.items():
        if (pcm.shape!=(demo.SAMPLES,) or pitch.shape!=(demo.SAMPLES//HOP,) or
                not np.isfinite(pcm).all() or not np.isfinite(pitch).all() or abs(pcm).max()>=1.):
            raise ValueError("Invalid comparison signal or pitch")
        raw = base64.b64encode(pcm.astype("<f4").tobytes()).decode("ascii")
        rows.append(dict(id=name,pcm=raw,pitch=np.round(pitch.astype(float),2).tolist()))
    idx = list(tracks)
    pairs = [(label,idx.index(a),idx.index(b)) for label,a,b in PAIRS if a in idx and b in idx]
    data = dict(rate=SR,encoding="f32le",tracks=rows,pairs=pairs,
                labels={k:labels[k] for k in idx},
                notes=[[n.lyric,n.midi,n.start/SR,n.end/SR] for n in sheet.notes])
    template = Path(__file__).with_name("sora_player.html").read_text("utf8")
    if template.count("__SORA_DATA__")!=1:
        raise ValueError("Expected a single player data slot")
    payload = json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
    with path.open("x",encoding="utf8") as f:
        f.write(template.replace("__SORA_DATA__",payload))


def original(a,inventory,sheet,state,items,marks,amount,rule,pitch):
    from experiments import svs_exchange as shared
    bench = shared.bench
    first,x = bench.classic(a,inventory,sheet,rule)
    second,y = bench.classic(a,inventory,sheet,pitch)
    if x!=y:
        raise ValueError("UTAU conditions selected different samples or timing")
    count = len(x.pop("sources"))
    gain = accent.edits(state,len(items))
    adjusted = shared.adjust(second,shared.analyze(second),items,marks,gain,amount)
    return {"utau-rule":(first,rule),"utau-pitch":(second,pitch),"utau-shared":(adjusted,pitch)},dict(
        tools=[sha256(a.engine),sha256(a.wavtool)],bank_files=count,**x)


@torch.inference_mode()
def run(a):
    if bool(a.engine)!=bool(a.wavtool):
        raise ValueError("Specify both verified UTAU programs or omit both")
    blocked = (a.model,a.tyc,Path("data"),a.engine and a.engine.parent,a.wavtool and a.wavtool.parent)
    if a.out.exists() or any(a.out.resolve().is_relative_to(k.resolve()) for k in blocked if k):
        raise ValueError("Choose a fresh directory outside model, bank, data and UTAU")
    torch.set_num_threads(1)
    lock = json.loads(Path("recipes/svs_first_lock.json").read_bytes())
    if any(sha256(a.model/k)!=h for k,h in lock["sha256"].items()):
        raise ValueError("Use the first locked inference files")
    sheet = score.read_ust(Path("examples/sora.ust"))
    items = articulation.from_score(sheet)
    inventory = voicebank.scan(a.tyc)
    voice,_ = profile.collect(a.tyc,inventory,a.model/artifact.FIELD,
                              layers=("_B3","_D#4","_G4","_B4"))
    if tuple(voice.coverage)!=(4,)*5:
        raise ValueError("Use the four complete TYC reference registers")
    engine = runtime.Engine(a.model,voice,device=a.device)
    state = engine.preview(sheet)
    if state["lead"] or sheet.samples!=demo.SAMPLES or len(sheet.notes)!=8:
        raise ValueError("Use the five-second Sora UST")
    pitch = np.array(state["cents_from_A4"],np.float32)
    rule = score.pitch_plan(acoustic.units(items),sheet.samples,0)
    base = engine.prepare(sheet,state)
    other = engine.prepare(sheet,dict(state,cents_from_A4=rule.tolist()))
    keep = np.arange(ac.CHANNELS)!=ac.PITCH
    if not np.array_equal(base.controls[:,keep],other.controls[:,keep]):
        raise ValueError("Pitch replacement changed the remaining controls")
    fx = expression.Expression.load(Path("examples/sora.expression.json"),sheet,0)
    tracks = dict(auto=(engine.synthesize(base),pitch))
    for name,scale in (("light",.25),("center",0.)):
        plan = propose(engine,sheet,vibrato_scale=scale)
        if plan["syllable_db"]!=state["syllable_db"] or plan["breaths"]!=state["breaths"]:
            raise ValueError("Vibrato scaling changed syllable controls")
        v = engine.prepare(sheet,plan)
        tracks[name] = engine.synthesize(v),v.plan.pitch
    tracks["rule-pitch"] = engine.synthesize(other),rule
    tracks["curves"] = engine.synthesize(base,expression=fx),pitch
    if not np.array_equal(tracks["auto"][0],engine.synthesize(base)):
        raise ValueError("Inconsistent replay")
    metadata = dict(credit=demo.REFERENCE,source=demo.SOURCE,model=sha256(a.model/artifact.MANIFEST),
                    score=score.score_key(sheet),neural_support=20,neural_retrieval=False,
                    device=a.device,seed=421,rate=SR,samples=sheet.samples,tracks={})
    if a.engine:
        refs,metadata["utau"] = original(a,inventory,sheet,state,items,engine.timing.predict(items),
                                          engine.metadata["accent"]["amount"],rule,pitch)
        tracks.update(refs)
    if len({x.tobytes() for x,_ in tracks.values()})!=len(tracks):
        raise ValueError("At least two listening conditions are identical")
    rms = lambda x:float(np.sqrt(np.mean(x.astype(float)**2)))
    if any(not np.isfinite(x).all() or rms(x)<=1.e-6 for x,_ in tracks.values()):
        raise ValueError("Empty or nonfinite rendering")
    target = min(.085,min(.87*rms(x)/float(abs(x).max()) for x,_ in tracks.values()))
    a.out.mkdir(parents=True)
    for name,(x,curve) in tracks.items():
        k = target/rms(x)
        dest = a.out/(name+".wav")
        export_wave(dest,x*k,-1.)
        y,sr = sf.read(dest,dtype="float32")
        if sr!=SR or not np.array_equal(x*k,y) or abs(rms(y)-target)>1.e-6:
            raise ValueError("Export changed the level or waveform")
        tracks[name] = y,curve
        metadata["tracks"][name] = dict(sha256=sha256(dest),gain=k,rms=rms(y),peak=float(abs(y).max()))
    player(a.out/"sora.html",sheet,tracks)
    metadata["player"] = sha256(a.out/"sora.html")
    with (a.out/"comparison.json").open("x",encoding="utf8") as f:
        json.dump(metadata,f,ensure_ascii=False,allow_nan=False,indent=2)
    print(a.out/"sora.html",len(tracks),"tracks, RMS",round(target,5))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out","model","tyc","engine","wavtool"):
        p.add_argument("--"+name,type=Path,required=name in ("out","model","tyc"))
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    run(p.parse_args())
