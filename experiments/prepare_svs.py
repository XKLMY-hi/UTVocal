"""Freeze public train/validation sources. No recursive audio discovery or user banks."""
import argparse
from collections import Counter
from pathlib import Path
import hashlib
import io
import json
import sys
import time
from types import SimpleNamespace

if __package__ in (None,""):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import soundfile as sf

from utvocal import analysis_v2 as ac, resampling
from utvocal.dsp import SR,HOP
from utvocal.joint import nit,pjs,sequence
from utvocal.pretrain import corpus,features,nitech
from utvocal.provenance import sha256
from utvocal.svs import storage as st


RECLIST_SHA = "aa120ae69efc657d92a63564d811911d75eb496e5dbf5facf1e153895a2875f6"
RECLIST_REV = "b0abb62885d662d718af017afff75cea94f4fff8"
RECLIST = dict(title="Lem Singing Corpus",author="wik_wav",license="CC-BY-4.0",
               license_url="https://creativecommons.org/licenses/by/4.0/",
               url="https://huggingface.co/datasets/wik-wav/lem-singing-corpus/tree/"+RECLIST_REV,
               sha256=RECLIST_SHA)
# Exclude all keys of the legacy crossed-pitch panel, including its reference takes.
EXCLUDE = frozenset(("_a_ka_nga_va_cha_za_b", "_i_ki_ngi_vi_chi_zi_b", "_du_hhu_mu_bu_fu_pu_f",
                     "_e_ke_nge_ve_che_ze_f", "_ngo_vo_cho_zo_go_gyo_ch",
                     "_na_nya_da_hha_ma_ba_d", "_gi_si_tsi_ti_shi_ni_ch", "_su_tsu_shu_tu_nu_nyu_d",
                     "_ne_nye_de_hhe_me_be_d", "_so_tso_to_sho_no_nyo_d"))
COLORS = ("Civet","Phascogale","Quoll")
SOURCES = dict(vocalset=dict(corpus.CREDITS["vocalset"],sha256=corpus.VOCALSET_SHA),
               lux=dict(corpus.CREDITS["lux"],sha256=corpus.LUX_INDEX),
               nit=dict(nit.CREDIT,sha256=nitech.SHA),
               pjs=dict(pjs.CREDIT,sha256=pjs.SHA,labels_sha256=pjs.LABELS),reclist=RECLIST,
               changes="Training partitions, mono 48 kHz conversion, peak scaling, 5 ms acoustic labels, "
                       "written mora and phone conversion. English reclists supply waveform targets only.")


def meta(domain,voice,group,key,split,source,*,style="neutral",vowel=None,phones=(),notes=()):
    return dict(domain=domain,voice=voice,group=group,key=key,split=split,source=source,style=style,
                vowel=vowel,phones=list(phones),notes=list(notes))


def analyzed(item):
    info,audio,rate = item
    signal = resampling.to_48k(audio,rate)
    if not np.isfinite(signal).all() or abs(signal).max()<1.e-4:
        raise ValueError("Unusable recording "+info["key"])
    # Keep complete labels to within 10 ms of the audio end.
    n = 4*HOP*round(len(signal)/(4*HOP))
    x = np.pad(signal[:n],(0,max(n-len(signal),0)))
    x = np.asarray(x*min(10.,.8/float(abs(x).max())),np.float32)
    return info,x,ac.analyze(x,version=ac.REFINED)


def score_data(raw):
    from experiments import fit_attacks,joint_scores
    # Only note boundaries and nominal phonetic identities are carried in notes.
    # Observed timings live under phones, never in scores.
    for stem,source,x,labels in nitech.load(raw/nitech.ARCHIVE):
        key = stem[-3:]
        split = nit.SPLIT[key]
        if split=="test":
            continue
        song = SimpleNamespace(key=key,phones=labels)
        moras = fit_attacks.attacks(song).items
        phones = [(p.symbol,p.stop,60 if p.midi is None else int(p.midi)) for p in labels]
        notes = [(m.start,m.end,m.midi,m.initial,m.nucleus) for m in moras]
        yield meta("nit","nit",key,"nit/"+key,split,source,phones=phones,notes=notes),x,SR
    scores = {role:joint_scores.pjs_inputs(raw/"pjs",role)[0] for role in st.ROLES}
    for row in pjs.load(raw/"pjs"):
        if row.split=="test":
            continue
        midi = sequence.registers(row.phones,row.notes)
        phones = [(p.symbol,p.stop,int(m)) for p,m in zip(row.phones,midi,strict=True)]
        moras = scores[row.split].get(row.key,())
        notes = [(m.start,m.end,m.midi,m.initial,m.nucleus) for m in moras]
        yield meta("pjs","pjs",row.key,"pjs/"+row.key,row.split,row.source,
                   phones=phones,notes=notes),row.audio,row.rate


def base_meta(row):
    family = row["family"]
    domain = family.split("/")[0]
    return meta(domain,family,family,row["id"],row["split"],row["source_sha256"],
                style=row["task"]+"/"+row["style"],vowel=row["vowel"])


def cached_base(base,controls):
    store,samples,frames = features.load(base,controls,full=True,version=ac.REFINED)
    if store["resampler"]!=resampling.VERSION:
        raise ValueError("Rebuild public PCM with the antialiasing resampler")
    for row in store["items"]:
        if row["family"].split("/")[0] not in ("vocalset","lux") or row["split"]=="test":
            continue
        if row["split"]=="train" and row["rail_fraction"]>.001:
            continue
        section = slice(row["start"],row["start"]+row["blocks"])
        x = samples[section].reshape(-1)
        if hashlib.sha256(x).hexdigest()!=row["pcm_sha256"]:
            raise ValueError("Public PCM changed")
        yield base_meta(row),x,frames[section].reshape(-1,ac.CHANNELS)


def raw_base(raw,workers):
    # Exactly the public portion of corpus.prepare. No generated material or NIT duplication.
    def items():
        seen = {}
        releases = {}
        for row,data in corpus.recordings(raw,releases,[]):
            x,rate = sf.read(io.BytesIO(data),dtype="float32",always_2d=True)
            if rate<40000 or x.shape[1] not in (1,2):
                raise ValueError("Unsupported source rate or channel count")
            x = x.mean(1)
            record = corpus.convert(x,rate)
            if record is None:
                continue
            pcm = record[0]
            key = hashlib.sha256(pcm).hexdigest()
            role = corpus.source_role(row["family"])
            if key in seen:
                if seen[key]!=role:
                    raise ValueError("Cross-partition duplicate audio")
                continue
            seen[key] = role
            if role=="test" or (role=="train" and np.mean(abs(x)>=.99996)>.001):
                continue
            yield base_meta(dict(row,split=role,source_sha256=hashlib.sha256(data).hexdigest())),pcm
        if releases!={"vocalset":corpus.VOCALSET_SHA,"lux":corpus.LUX_INDEX}:
            raise ValueError("Wrong public releases")
    def analyze(pair):
        info,x = pair
        return info,x,ac.analyze(x,version=ac.REFINED)
    yield from features.ordered_map(analyze,items(),workers)


def reclist_split(lang,key):
    if lang not in ("ja","en") or not key:
        raise ValueError("Unknown reclist")
    if lang=="ja" and key in EXCLUDE:
        return "test"
    value = int(st.digest(["utvocal.svs.v1",lang,key])[:8],16)
    return "valid" if value%10==0 else "train"


def phones(row,real_length):
    symbols = row["ph_seq"].split()
    duration = np.asarray(row["ph_dur"].split(),float)
    notes = set(row["note_seq"].split())-{"rest"}
    if (len(symbols)!=len(duration) or not np.isfinite(duration).all() or (duration<=0).any()
            or abs(duration.sum()-real_length)>.001 or len(notes)!=1):
        raise ValueError("Incomplete reclist labels or non-constant note")
    midi = nitech.note(next(iter(notes)))
    aliases = {"en/hh":"h","xn":"N","mm":"N","nng":"N","nn":"N","q":"cl","asp":"breath"}
    return [(aliases.get(k,k),int(i),midi) for k,i in zip(symbols,np.rint(np.cumsum(duration)*SR),strict=True)]


def reclist(path,excluded):
    import pyarrow.parquet as pq
    if sha256(path)!=RECLIST_SHA:
        raise ValueError("Use the pinned train.parquet")
    archive = pq.ParquetFile(path)
    if archive.metadata.num_rows!=9065:
        raise ValueError("Missing releases")
    for batch in archive.iter_batches(batch_size=16,use_threads=False):
        for row in batch.to_pylist():
            if (row["origin"]!="organic" or row["licence"]!="CC-BY-4.0" or row["synthetic"] is not False
                    or row["review_status"]!="reviewed" or row["split"]!="train"
                    or row["speaker"] not in COLORS or row["synth_source_take"] is not None):
                raise ValueError("Unverified recording or label set")
            lang,group = row["language"],row["recording_key"]
            split = reclist_split(lang,group)
            if split=="test":
                excluded["legacy_panel"] += 1
                continue
            b = row["audio"]["bytes"]
            x,rate = sf.read(io.BytesIO(b),dtype="float32")
            if rate!=44100 or x.ndim!=1 or abs(len(x)/rate-row["duration_s"])>.001:
                raise ValueError("Unexpected format "+row["take"])
            if split=="train" and np.mean(abs(x)>=.999)>.001:
                excluded["rail_fraction"] += 1
                continue
            aligned = phones(row,len(x)/rate) if lang=="ja" else []
            tag = "reclist" if lang=="ja" else "texture"
            info = meta(tag,"wik_wav",group,"reclist/"+row["take"],split,hashlib.sha256(b).hexdigest(),
                        style=row["speaker"],phones=aligned)
            yield info,x,rate


def generate(a,excluded):
    yield from features.ordered_map(analyzed,score_data(a.raw),a.workers)
    if a.base:
        yield from cached_base(a.base,a.features)
    else:
        yield from raw_base(a.raw,a.workers)
    yield from features.ordered_map(analyzed,reclist(a.raw/"lem"/"train.parquet",excluded),a.workers)


def main(a):
    if bool(a.base)!=bool(a.features) or any(a.out.resolve().is_relative_to(p.resolve())
                                          for p in (a.base,a.features,a.raw) if p):
        raise ValueError("Use paired caches or neither, writing outside inputs")
    start = time.perf_counter()
    removed = Counter()
    def log(n,kind,frames):
        print(n,kind,round(frames*HOP/SR/3600,3),"hours",round(time.perf_counter()-start,1),"s",flush=True)
    result = st.write(a.out,generate(a,removed),SOURCES,progress=log)
    print("excluded",dict(removed))
    print(result["identities"],result["stats"])
    print("seconds",time.perf_counter()-start)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,default=Path("data/raw"))
    parser.add_argument("--base",type=Path)
    parser.add_argument("--features",type=Path)
    parser.add_argument("--workers",type=int,choices=range(1,17),default=2)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args())
