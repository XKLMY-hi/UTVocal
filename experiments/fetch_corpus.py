"""Fetch only the pinned public corpus releases. No accounts or uploads."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


LUX = "Lami/Lux-Japanese-Speech-Corpus"
REV = "3f8a7c0922bb078bff2b2b596053acbea74a2e41"
HF = "https://huggingface.co"
VOCALSET = "https://zenodo.org/api/records/1442513/files/VocalSet11.zip/content"
VOLUME = 2077243579
MD5 = "0c09396242f946e7111ad7d8fc649b81"


def get(url, limit, *, start=None):
    headers = {} if start is None else {"Range": f"bytes={start}-{start+limit-1}"}
    for attempt in range(5):
        try:
            with urlopen(Request(url, headers=headers), timeout=90) as response:
                if start is not None:
                    expected = f"bytes {start}-{start+limit-1}/{VOLUME}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError("Expected a byte range for the pinned release")
                data = response.read(limit+1)
                if len(data) > limit:
                    raise ValueError("Response too large")
                if start is not None and len(data) != limit:
                    raise OSError("Incomplete range")
                return data
        except (OSError, URLError) as e:
            if attempt == 4 or isinstance(e, HTTPError) and e.code not in (408, 429, 500, 502, 503, 504):
                raise
            backoff = e.headers.get("Retry-After", "") if isinstance(e, HTTPError) else ""
            time.sleep(int(backoff) if backoff.isdecimal() else 3 * 2**attempt)


def check_zip(path):
    with path.open("rb") as f:
        return path.stat().st_size == VOLUME and hashlib.file_digest(f, "md5").hexdigest() == MD5


def vocalset(root):
    path = root/"VocalSet11.zip"
    if path.exists():
        if not check_zip(path):
            raise ValueError("Existing archive mismatch")
        return
    temp = root/"VocalSet11.zip.download"
    with temp.open("ab") as f:
        while f.tell() < VOLUME:
            size = min(32 << 20, VOLUME-f.tell())
            f.write(get(VOCALSET, size, start=f.tell()))
            print("VocalSet", f.tell(), "/", VOLUME, flush=True)
    if not check_zip(temp):
        raise ValueError("Archive does not match Zenodo's MD5")
    temp.rename(path)


def nitech(root):
    from utvocal.pretrain import nitech as nit
    path = root/nit.ARCHIVE
    if path.exists():
        with path.open("rb") as stream:
            if path.stat().st_size != nit.SIZE or hashlib.file_digest(stream, "sha256").hexdigest() != nit.SHA:
                raise ValueError("Existing NIT SONG070 archive mismatch")
        return
    blob = get(nit.URL, nit.SIZE)
    if len(blob) != nit.SIZE or hashlib.sha256(blob).hexdigest() != nit.SHA:
        raise ValueError("Unexpected NIT SONG070 archive")
    with path.open("xb") as stream:
        stream.write(blob)
    print("NIT SONG070 F001", nit.SHA, flush=True)


def lux_index():
    files = {}
    for group, count in (("emotion", 100), ("recitation", 324)):
        directory = f"data/raw/ita_{group}"
        url = f"{HF}/api/datasets/{LUX}/tree/{REV}/{directory}"
        records = json.loads(get(url, 2 << 20))
        by_path = {row["path"]: row for row in records}
        for i in range(1, count+1):
            name = f"{group.upper()}{count}_{i:03}.wav"
            item = by_path[f"{directory}/{name}"]
            digest = item["lfs"]["oid"]
            if not re.fullmatch("[0-9a-f]{64}", digest) or not 0 < item["size"] <= 16 << 20:
                raise ValueError(f"Unexpected index entry for {name}")
            files[name] = dict(path=item["path"], size=item["size"], sha256=digest)
    return dict(revision=REV, files=files)


def lux(root):
    folder = root/"lux"
    folder.mkdir(exist_ok=True)
    index = lux_index()
    label = folder/"index.json"
    raw = json.dumps(index, sort_keys=True, indent=2).encode()
    if label.exists() and label.read_bytes() != raw:
        raise ValueError("Lux release mismatch")

    def download(name):
        record = index["files"][name]
        path = folder/name
        if path.exists():
            data = path.read_bytes()
        else:
            url = f"{HF}/datasets/{LUX}/resolve/{REV}/{record['path']}"
            data = get(url, record["size"])
        if len(data) != record["size"] or hashlib.sha256(data).hexdigest() != record["sha256"]:
            raise ValueError(f"Content mismatch for {name}")
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, _ in enumerate(pool.map(download, index["files"]), start=1):
            if i % 25 == 0:
                print("Lux", i, "/", len(index["files"]), flush=True)
    if not label.exists():
        with label.open("xb") as f:
            f.write(raw)
    print("Lux index", hashlib.sha256(raw).hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("vocalset", "lux", "nitech", "all"))
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.source in ("vocalset", "all"):
        vocalset(args.out)
    if args.source in ("lux", "all"):
        lux(args.out)
    if args.source in ("nitech", "all"):
        nitech(args.out)
