"""Guard against shared Japanese vowel and CV aliases, including を and お."""

from .. import voicebank
from ..provenance import sha256


def isolated_sources(bank,report,layers,*,vowels,note=None):
    # Read only file digests, even when importing CVs without isolated vowels.
    # A shared physical recording is not independent consonant evidence.
    root = bank.resolve()
    found = set()
    for suffix in layers:
        for v in vowels:
            kana = "あいうえお"["aiueo".index(v)]
            for head in ("- ",""):
                try:
                    e = voicebank.resolve_entry(report,head+kana+suffix,note)
                except voicebank.MissingAlias:
                    continue
                path = (bank/e["wav"]).resolve()
                if not path.is_relative_to(root):
                    raise ValueError("Standalone vowel must be inside the voicebank")
                found.add(sha256(path))
    return found
