"""Make a reproducible code-only ZIP from a fixed list of tracked Git blobs, or verify a ZIP."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tarfile
from zipfile import ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parents[1]
FORMAT = "utvocal.training-kit.v1"
MANIFEST = "bundle.json"
BASE = (
    "requirements.txt",
    "recipes/smoke.json",
    "utvocal/__init__.py",
    "utvocal/analysis_v2.py",
    "utvocal/bandwidth.py",
    "utvocal/dsp.py",
    "utvocal/harmonics.py",
    "utvocal/periodicity.py",
    "utvocal/provenance.py",
    "utvocal/resampling.py",
    "utvocal/v2.py",
    "utvocal/pretrain/__init__.py",
    "utvocal/pretrain/audit.py",
    "utvocal/pretrain/corpus.py",
    "utvocal/pretrain/features.py",
    "utvocal/pretrain/materials.py",
    "utvocal/pretrain/nitech.py",
    "utvocal/pretrain/objective.py",
    "utvocal/pretrain/review.py",
    "utvocal/pretrain/runner.py",
    "utvocal/pretrain/sampling.py",
    "experiments/audit_corpus.py",
    "experiments/benchmark_train.py",
    "experiments/bundle_pretrain.py",
    "experiments/crop_coverage.py",
    "experiments/fetch_corpus.py",
    "experiments/prepare_corpus.py",
    "experiments/prepare_features.py",
    "experiments/pretrain.py",
    "experiments/review_pretrain.py",
    "tests/test_pretrain.py",
    "tests/test_periodicity.py",
    "tests/test_crop_coverage.py",
    "tests/test_optimization.py",
    "tests/test_resampling.py",
)
EXTRA = ("docs/pretrain.md", "recipes/pretrain.json")
# Public code and notation only. Source archives, model checkpoints and the
# three-file prepared corpus have separate transport and provenance.
SVS = (
    "requirements.txt",
    "docs/svs-pretrain.md",
    "recipes/svs_fixture.json",
    "recipes/svs_rehearsal.json",
    "recipes/svs_pretrain.json",
    "recipes/svs_sources.json",
    "examples/sora.ust",
    "examples/sora.expression.json",
    "experiments/fit_accent.py",
    "tests/test_svs.py",
    "tests/test_svs_accent.py",
    "tests/test_svs_diction.py",
    "tests/test_svs_nuance.py",
    "tests/test_svs_response.py",
    "tests/test_svs_ending.py",
    "tests/test_svs_pipeline.py",
    "tests/test_svs_performance.py",
    "tests/test_bundle.py",
) + tuple("utvocal/svs/"+part+".py" for part in (
    "__init__ __main__ accent adversarial artifact balance cadence checks config diction ending expressive fixture interpretation musicianship nuance precision response runtime score_data score_model "
    "score_task storage syllables training wave wave_task preview").split()
) + tuple("utvocal/"+part+".py" for part in (
    "__init__ __main__ acoustic analysis_v2 articulation bandwidth bank_timbre code_texture codec "
    "completion dsp expression harmonics high_grid inference japanese latent loose material_effects "
    "mixed performance periodicity phrase provenance registers resampling runtime_v2 score "
    "score_commands singer_prior techniques texture timbre tuning unit_modes upper_pitch upper_prior "
    "v2 voicebank vowel_prior vowel_profile bridge resident worker").split()
) + tuple("utvocal/joint/"+part+".py" for part in (
    "__init__ acoustics anchor cv_source deblur effort effort_curve energy intonation modulation "
    "nit nuclei onset_import onsets options phrasing pjs profile recenter recordings recovery "
    "render scaling sequence tract voice_pitch").split()
) + tuple("utvocal/pretrain/"+part+".py" for part in "__init__ corpus features materials nitech".split()
) + tuple("experiments/"+part+".py" for part in (
    "audit_harmonics bundle_pretrain check_pitch compare_codec compare_numeric compare_svs_wave fetch_corpus "
    "fit_attacks fit_diction fit_ending fit_nuance fit_performer fit_response render_motion "
    "joint_scores numeric_audit performance_data prepare_phase0 prepare_pitch prepare_svs verify_extremes").split())
PROFILES = {"smoke":BASE, "pretrain":BASE+EXTRA, "svs":SVS}
MEMBERS = frozenset().union(*PROFILES.values(),(MANIFEST,))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def tracked(profile):
    """Untracked files, local absolute paths and the working-tree bytes are never archived."""
    names = PROFILES[profile]

    def git(*args):
        return subprocess.run(["git",*args],cwd=ROOT,stdout=subprocess.PIPE,check=True).stdout

    rev = git("rev-parse","--verify","HEAD").decode("ascii").strip()
    git("diff","--quiet",rev,"--",*names)
    data = git("archive","--format=tar",rev,"--",*names)
    files = {}
    with tarfile.open(fileobj=io.BytesIO(data),mode="r:") as archive:
        for item in archive:
            if item.isdir():
                continue
            if not item.isfile() or item.name not in names or item.name in files:
                raise ValueError("Unexpected Git entry "+item.name)
            text = archive.extractfile(item).read().decode("utf8")
            files[item.name] = text.replace("\r\n","\n").encode("utf8")
    if set(files) != set(names):
        raise ValueError("Missing tracked kit files: "+str(set(names)-set(files)))
    return rev,files


def metadata(profile,revision,files):
    if set(files)!=set(PROFILES[profile]) or not re.fullmatch("[a-f0-9]{40}|[a-f0-9]{64}",revision):
        raise ValueError("Invalid kit file list or revision")
    return dict(format=FORMAT,profile=profile,revision=revision,
                sha256={name:digest(files[name]) for name in sorted(files)})


def pack(path,profile,revision,files):
    info = metadata(profile,revision,files)
    table = json.dumps(info,sort_keys=True,indent=2).encode("utf8")+b"\n"
    pieces = dict(files,**{MANIFEST:table})
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as stream, ZipFile(stream,mode="w") as archive:
        for name in sorted(pieces):
            item = ZipInfo(name,date_time=(1980,1,1,0,0,0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            archive.writestr(item,pieces[name])


def verify(path,destination=None):
    """Verify an allowlisted ZIP before creating a new directory. Hash authenticity is external."""
    with ZipFile(path) as archive:
        members = archive.infolist()
        names = [item.filename for item in members]
        if (len(names)!=len(set(names)) or MANIFEST not in names or set(names)-MEMBERS
                or any(item.file_size>2**20 or item.external_attr>>16 != 0o100644 for item in members)):
            raise ValueError("Unexpected kit member, size, type or duplicate")
        doc = json.loads(archive.read(MANIFEST).decode("utf8"))
        if doc.get("format")!=FORMAT or doc.get("profile") not in PROFILES:
            raise ValueError("Unknown kit format")
        pieces = {name:archive.read(name) for name in names if name!=MANIFEST}
        if doc!=metadata(doc["profile"],doc["revision"],pieces):
            raise ValueError("Unexpected kit content")
        if destination is not None:
            destination.mkdir(parents=True,exist_ok=False)
            for name,content in {**pieces,MANIFEST:archive.read(MANIFEST)}.items():
                dst = destination/name
                dst.parent.mkdir(parents=True,exist_ok=True)
                with dst.open("xb") as stream:
                    stream.write(content)
    return doc


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    make = sub.add_parser("build")
    make.add_argument("--profile",choices=tuple(PROFILES),default="pretrain")
    make.add_argument("archive",type=Path)
    check = sub.add_parser("verify")
    check.add_argument("archive",type=Path)
    check.add_argument("--extract",type=Path,help="Optional fresh directory to create after verification")
    args = parser.parse_args()
    if args.action=="build":
        if args.archive.exists() or args.archive.suffix!=".zip":
            parser.error("Use a new .zip path")
        rev,files = tracked(args.profile)
        pack(args.archive,args.profile,rev,files)
    manifest = verify(args.archive,getattr(args,"extract",None))
    print(manifest["profile"],manifest["revision"],len(manifest["sha256"]),"code and documentation files")
    print("SHA256",digest(args.archive.read_bytes()))
