"""Reconcile band power after vowel personalization. Recheck all frozen responses."""
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import carrier_split as split, joint_bank as jb, pitch_gallery as pg
from utvocal.joint import energy, tract as tr
from utvocal.provenance import sha256


def variants(codec):
    result = {}
    for mode in energy.MODES:
        energy.configure(codec, mode)
        result[mode] = codec.model.carrier
    return result


def run(a):
    tic = time.perf_counter()
    prior, proof = split.source(a)
    voice, estimator, codec, texture, upper = split.prepare(a)
    groups = jb.collect(a.tyc, a.cv)
    engines = variants(codec)
    records = []
    for layer in groups.values():
        lib = pg.libraries(layer)
        for vowel, n, pred, ctx in split.requests(voice, estimator, layer):
            v = tr.VOWELS.index(vowel)
            for shift in (1200, 0, -1200):
                edited = jb.edit(pred, shift)
                obs = pg.matrix(edited.plan, ctx)
                paired = {("_B3", 1200):"_B4", ("_B4", -1200):"_B3"}.get((layer.key, shift))
                refs = split.references(lib, obs, pg.libraries(groups[paired]) if paired else None)
                projected = pg.clip_low(jb.controls(edited, ctx)[0], obs)
                outputs = {}
                for mode, oscillator in engines.items():
                    codec.model.carrier = oscillator
                    y = jb.response(codec, edited, ctx, texture, upper)
                    outputs[mode] = split.describe(*y, projected, refs, v)
                for i, role in enumerate(jb.ROLES):
                    row = {k:x[i] for k,x in outputs.items()}
                    split.check_frozen(prior[layer.key, vowel, n, shift, role], row["legacy"])
                    for measurements in row.values():
                        del measurements["difference"]
                    records.append(dict(n=n, shift=shift, role=role, layer=layer.key,
                                        vowel=vowel, paired=paired, variants=row))
        print(layer.key, len(records), round(time.perf_counter()-tic, 1), flush=True)
    return dict(proof=proof, script=sha256(Path(__file__)), ablation=sha256(Path(split.__file__)),
                correction=sha256(Path(energy.__file__)), records=records, seconds=time.perf_counter()-tic)


if __name__ == "__main__":
    parser = split.arguments()
    split.save(parser.parse_args(), run, parser)
