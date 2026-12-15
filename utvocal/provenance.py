"""Shared fingerprints and split checks for local data and model artifacts."""
import hashlib
from pathlib import Path


def sha256(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_manifest(manifest):
    """Prevent accidental source reuse within the single-singer experiment."""
    if manifest.get("sample_rate") != 48000:
        raise ValueError("Expected 48 kHz audio")
    seen = {}
    stems = set()
    training = 0
    for item in manifest["clips"]:
        file = Path(item["file"])
        if file.name != item["file"] or file.suffix.lower() != ".wav":
            raise ValueError(f"Expected WAV basename: {file}")
        if file.stem.casefold() in stems:
            raise ValueError("Duplicate clip name")
        stems.add(file.stem.casefold())
        role = item["role"]
        if role not in ("train", "extra", "holdout", "blind"):
            raise ValueError(f"Unknown split: {role}")
        group = "train" if role == "extra" else role
        training += role == "train"
        for field in ("source", "sha256"):
            key = field, item[field]
            if seen.setdefault(key, group) != group:
                raise ValueError(f"Cross-split reuse of {field}: {file}")
    if not training:
        raise ValueError("No training reference for monitoring")
