"""Real, crossed UTAU reclist probe. One performer, three registers, seven source notes.

Only the original organic, CC BY 4.0 Japanese rows of wik_wav's public corpus are
used here. The entire performer is external to V2 training. No audio is exported.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

from experiments.check_pitch import track
from experiments.numeric_audit import PROFILE, descriptor, pitch_stats
from utvocal import analysis_v2 as ac
from utvocal import resampling
from utvocal.dsp import HOP, SR
from utvocal.inference import LocalCodec
from utvocal.provenance import sha256
from utvocal.runtime_v2 import V2Codec


REV = "b0abb62885d662d718af017afff75cea94f4fff8"
SHA = "aa120ae69efc657d92a63564d811911d75eb496e5dbf5facf1e153895a2875f6"
SOURCE = "https://huggingface.co/datasets/wik-wav/lem-singing-corpus"
COLORS = ("Civet", "Phascogale", "Quoll")
NOTES = ("A2", "C#3", "E3", "F#3", "A3", "E4", "F#4")
MIDI = (45, 49, 52, 54, 57, 64, 66)
VOWELS = "aiueo"
TARGET = "A3"
REFERENCE = ("_a_ka_nga_va_cha_za_b", "_i_ki_ngi_vi_chi_zi_b", "_du_hhu_mu_bu_fu_pu_f",
             "_e_ke_nge_ve_che_ze_f", "_ngo_vo_cho_zo_go_gyo_ch")
QUERY = ("_na_nya_da_hha_ma_ba_d", "_gi_si_tsi_ti_shi_ni_ch", "_su_tsu_shu_tu_nu_nyu_d",
         "_ne_nye_de_hhe_me_be_d", "_so_tso_to_sho_no_nyo_d")
CENTER = 12*4*HOP


def index(row, all_refs=False):
    if row["language"] != "ja" or row["recording_key"] not in QUERY+REFERENCE:
        return None
    if (row["split"] != "train" or row["licence"] != "CC-BY-4.0" or row["synthetic"]
            or row["origin"] != "organic" or row["review_status"] != "reviewed"):
        raise ValueError("Unexpected source type or label status")
    notes = set(row["note_seq"].split())-{"rest"}
    if len(notes) != 1:
        raise ValueError("Expected a sustained pitch")
    note = next(iter(notes))
    ref = row["recording_key"] in REFERENCE
    if note not in NOTES or ref and not all_refs and note != TARGET:
        return None
    key = (REFERENCE if ref else QUERY).index(row["recording_key"])
    return ("ref" if ref else "query", COLORS.index(row["speaker"]), key, NOTES.index(note))


def centers(row, vowel):
    labels = row["ph_seq"].split()
    durations = np.array(row["ph_dur"].split(), float)
    if (len(labels) != len(durations) or not np.isfinite(durations).all() or (durations <= 0).any()
            or abs(durations.sum()-row["duration_s"]) > .001):
        raise ValueError("Inconsistent phone boundaries")
    mask = np.isin(labels, list(VOWELS))
    if list(np.array(labels)[mask]) != [vowel]*6 or np.any(durations[mask] < CENTER/SR):
        raise ValueError("Expected six long instances of the same labeled vowel")
    return np.rint((durations.cumsum()-.5*durations)[mask]*SR).astype(int)


def inputs(path, *, all_refs=False, resampler=None):
    import pyarrow.parquet as pq
    if resampler not in (None, resampling.VERSION):
        raise ValueError("Unexpected resampler")
    if sha256(path) != SHA:
        raise ValueError("Expected pinned organic Parquet release")
    source = pq.ParquetFile(path)
    if source.metadata.num_rows != 9065:
        raise ValueError("Unexpected training split")
    fields = ["language", "recording_key", "split", "licence", "synthetic", "origin", "review_status",
              "note_seq", "ph_seq", "ph_dur", "duration_s", "speaker"]
    plan = {}
    i = 0
    for batch in source.iter_batches(columns=fields, batch_size=128, use_threads=False):
        for row in batch.to_pylist():
            key = index(row, all_refs)
            if key:
                plan[i] = key, centers(row, VOWELS[key[2]])
            i += 1
    expected = 210 if all_refs else 120
    if len(plan) != expected or len({key for key,_ in plan.values()}) != expected:
        raise ValueError("Incomplete crossed panel")
    result = {}
    seen = set()
    i = 0
    bounds = np.cumsum([0]+[source.metadata.row_group(k).num_rows for k in range(source.num_row_groups)])
    groups = sorted({int(np.searchsorted(bounds, k, side="right")-1) for k in plan})
    starts = iter(i for group in groups for i in range(bounds[group], bounds[group+1]))
    for batch in source.iter_batches(columns=["audio"], batch_size=16, row_groups=groups, use_threads=False):
        for k in range(len(batch)):
            i = next(starts)
            if i in plan:
                key, mid = plan[i]
                raw = batch.column(0)[k].as_py()["bytes"]
                wave, rate = sf.read(io.BytesIO(raw), dtype="float32")
                if rate != 44100 or wave.ndim != 1 or not np.isfinite(wave).all():
                    raise ValueError("Expected the original 44.1 kHz mono PCM")
                h = hashlib.sha256(wave.tobytes()).digest()
                if h in seen:
                    raise ValueError("Repeated audio in crossed panel")
                seen.add(h)
                wave = resampling.to_48k(wave, rate) if resampler else resample_poly(wave, SR, rate)
                windows = np.stack([wave[b-CENTER//2:b+CENTER//2] for b in mid])
                if windows.shape != (6, CENTER):
                    raise ValueError("Clipped phone")
                result[key] = windows
    if result.keys() != {key for key,_ in plan.values()}:
        raise ValueError("Missing waveform")
    return result


def classify(values, refs):
    delta = abs(np.asarray(values)[:, None, :]-np.asarray(refs)[None, :, :]).mean(-1)
    choice = delta.argmin(1)
    choice[(delta == delta.min(1, keepdims=True)).sum(1) > 1] = -1
    return choice


@torch.inference_mode()
def v1_render(codec, waves):
    encoded = [codec.encode(w) for w in waves]
    p = torch.tensor(np.stack([p.frames for p in encoded]), device=codec.device)
    z = torch.tensor(np.stack([p.z for p in encoded]), device=codec.device)
    rng = torch.Generator(device=codec.device).manual_seed(421)
    model = codec.model
    # Broadcast the same noise realization, with source-specific oscillator inputs.
    tone, noise = model.sources(p, rng)
    spec = sum(model.components(z, model.controls(p), tone, noise[:1].expand_as(noise)))*model.scale
    return codec.head.render(model, spec, p, -1200-p[..., 23:24], lock_phase=True).cpu().numpy()


@torch.inference_mode()
def v2_render(codec, waves):
    p = torch.tensor(np.stack([ac.analyze(w,version=codec.analysis) for w in waves]), device=codec.device)
    model = codec.model
    x = torch.tensor(waves, device=codec.device)
    z = model.encode(x, p)
    q = model.carrier.quadrature(model.carrier.analyze_phase(x, p))
    noise = torch.randn((1, CENTER), device=codec.device,
                        generator=torch.Generator(device=codec.device).manual_seed(421)).expand(len(p), -1)
    target = torch.full_like(p[..., :1], -1200.)
    fixed = p[NOTES.index(TARGET):NOTES.index(TARGET)+1].expand_as(p)
    fixed_z = z[NOTES.index(TARGET):NOTES.index(TARGET)+1].expand_as(z)
    params = fixed.clone()
    params[..., ac.ENV] = p[..., ac.ENV]
    static_q = q[NOTES.index(TARGET):NOTES.index(TARGET)+1].expand_as(q) if q is not None else None
    modes = [("v2", z, p, q), ("z_swap", z, fixed, static_q),
             ("envelope_swap", fixed_z, params, static_q)]
    if q is not None:
        modes.append(("phase_swap", fixed_z, fixed, q))
    return {k:model.decode(code, controls, noise, target, quadrature=angle).cpu().numpy()
            for k, code, controls, angle in modes}


def score(signals, refs, color, vowel, kind):
    vecs = np.stack([descriptor(x) for x in signals])
    target = refs[color, vowel]
    vowels = classify(vecs, refs[color])
    colors = classify(vecs, refs[:, vowel])
    stats = []
    for j, wave in enumerate(signals):
        hz = 440*2**((MIDI[j]-69)/12) if kind == "raw" else 220.
        pitches = pitch_stats(track(wave, max_hz=1200), hz)
        stats.append(dict(vowel_hit=bool(vowels[j] == vowel), color_hit=bool(colors[j] == color),
                          distance_db=float(abs(vecs[j]-target).mean()), **pitches))
    return dict(pitch_sd_db=float(vecs.std(axis=0).mean()), notes=stats)


def summarize(rows):
    result = {}
    for k in rows[0]["systems"]:
        def pooled(ids):
            items = [r["systems"][k]["notes"][i] for r in rows for i in ids]
            totals = {key:sum(int(d[key]) for d in items)
                      for key in ("vowel_hit", "color_hit", "frames", "within_50", "detected")}
            return dict(units=len(items), **totals, macro=float(np.mean([d["within_50"]/d["frames"]
                        for d in items])), distance_db=float(np.median([d["distance_db"] for d in items])))
        result[k] = dict(all=pooled(range(len(NOTES))), by_source_note={n:pooled([i]) for i,n in enumerate(NOTES)},
                         pitch_sd_db=float(np.mean([r["systems"][k]["pitch_sd_db"] for r in rows])))
    return result


def measure(windows, v2, v1=None):
    refs = np.stack([[np.median([descriptor(x) for x in windows["ref", c, v, NOTES.index(TARGET)]], 0)
                      for v in range(5)] for c in range(3)])
    rows = []
    for c in range(3):
        for v in range(5):
            for i in range(6):
                waves = np.stack([windows["query", c, v, j][i] for j in range(len(NOTES))])
                systems = dict(raw=waves, **v2_render(v2, waves))
                if v1:
                    systems["v1"] = v1_render(v1, waves)
                rows.append(dict(color=COLORS[c], vowel=VOWELS[v], occurrence=i,
                                 systems={k:score(values, refs, c, v, k) for k,values in systems.items()}))
            print(COLORS[c], VOWELS[v], len(rows)*len(NOTES), "vowel windows", flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=Path("data/raw/lem/train.parquet"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--with-v1", action="store_true")
    parser.add_argument("--base", type=Path, default=Path("outputs/foundation/light/checkpoint.pt"))
    parser.add_argument("--head", type=Path, default=Path("outputs/harmonics/v1/paired/head.pt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = parser.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.parquet.parent.resolve()):
        parser.error("Use a new report outside the data directory")
    torch.set_num_threads(2)
    codec = V2Codec(args.checkpoint, args.device)
    base = None
    if args.with_v1:
        profile = json.loads(PROFILE.read_text(encoding="utf8"))
        if (sha256(args.base), sha256(args.head)) != (profile["base_sha256"], profile["head_sha256"]):
            parser.error("Frozen V1 weights changed")
        base = LocalCodec(args.base, args.device, pitch_head=args.head)
    takes = inputs(args.parquet, resampler=codec.resampler)
    rows = measure(takes, codec, base)
    info = dict(credit="wik_wav, CC BY 4.0. Japanese excerpts resampled, crossed and scored.",
                url=SOURCE, revision=REV, parquet_sha256=SHA, source_notes=NOTES, target=TARGET,
                checkpoint=codec.checkpoint, step=codec.step, base=base.checkpoint if base else None,
                common_resampler=codec.resampler,
                device=args.device, torch=str(torch.__version__), numpy=np.__version__,
                summary=summarize(rows), cases=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(info, stream, ensure_ascii=False, indent=2, allow_nan=False)
    for k, values in info["summary"].items():
        print(k, round(values["pitch_sd_db"], 3), values["all"])
