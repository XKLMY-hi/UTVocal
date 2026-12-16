"""Import optional relative pitch parameters independently of the vowel spectrum."""
from dataclasses import dataclass

import numpy as np

from .. import analysis_v2 as ac, bank_timbre as bt, loose, resampling, voicebank
from ..dsp import HOP, SR
from ..inference import load_audio
from ..provenance import sha256
from . import modulation as mod
from .options import DETAILS


def observe(bank, report, *, suffixes=("",), note=None, vowels="aiueo"):
    if (not vowels or len(set(vowels)) != len(vowels) or not set(vowels).issubset(bt.VOWELS)
            or not suffixes or len(set(suffixes)) != len(suffixes) or (note and any(suffixes))
            or report.get("material")):
        raise ValueError("Expected pitched isolated vowels in distinct layers")
    evidence, hashes = [], set()
    for suffix in suffixes:
        for vowel in vowels:
            label = bt.KANA[bt.VOWELS.index(vowel)]
            for alias in ("- "+label, label):
                try:
                    entry = voicebank.resolve_entry(report, alias+suffix, note)
                    break
                except voicebank.MissingAlias:
                    continue
            else:
                continue
            path = (bank/entry["wav"]).resolve()
            if not path.is_relative_to(bank.resolve()):
                raise ValueError("Source must be inside the voicebank")
            key = sha256(path)
            if key in hashes:
                continue
            hashes.add(key)
            x = load_audio(path, start=entry["start_sample"], stop=entry["end_sample"],
                           resampler=resampling.VERSION)
            first = max(0,round(entry["preutterance_ms"]*SR/1000.))
            if len(x)-first < .24*SR:
                continue
            padded = np.pad(x,(0,-len(x)%(4*HOP)))
            analysis = ac.analyze(padded,version=ac.REFINED)
            evidence.append(mod.extract(analysis,first,len(x)))
    if not hashes:
        raise ValueError("Could not find the requested isolated CV/VCV vowels")
    return mod.Style.from_evidence(evidence),len(hashes)


def run(args):
    if args.destination.suffix.lower() != ".json" or args.destination.resolve().is_relative_to(args.bank.resolve()):
        raise ValueError("Write a private JSON profile outside the bank")
    report = (loose.read(args.bank, args.sample_index) if args.sample_index
              else voicebank.scan(args.bank, args.encoding))
    profile, files = observe(args.bank, report, suffixes=args.suffix or ("",), note=args.note, vowels=args.vowels)
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    profile.save(args.destination)
    print("Isolated recordings",files,"attacks",profile.attack_count,"long vowels",profile.sustain_count,
          "periodic",profile.periodic_count)
    if profile.attack_count < 3:
        print("Insufficient attack evidence. Leaving predicted onsets unchanged.")
    if not profile.depth:
        print("No consistent long-note modulation. Leaving sustained pitch unchanged.")


@dataclass(frozen=True)
class Proposal:
    profile: mod.Style
    fingerprint: str
    detail: str

    @classmethod
    def load(cls,path,detail=None):
        if detail is not None and detail not in DETAILS:
            raise ValueError("Unknown pitch detail")
        return cls(mod.Style.load(path), sha256(path), detail or "attack")

    def preview(self, state, score):
        from .. import acoustic
        from ..articulation import from_score
        from ..score import score_key
        if ("pitch_evidence" in state or state.get("score_sha256") != score_key(score)
                or state.get("rate") != SR or state.get("hop") != HOP
                or state.get("samples") != score.samples):
            raise ValueError("Expected an unmodified prediction on the same score")
        base = state["cents_from_A4"]
        if len(base) != (score.samples+state["lead"]+HOP-1)//HOP:
            raise ValueError("Wrong prediction length")
        curve = self.profile.apply(base, acoustic.units(from_score(score)), state["lead"],
                                   onset=self.detail!="sustain", sustain=self.detail!="attack")
        return dict(state, cents_from_A4=curve.tolist(),
                    pitch_evidence=dict(profile=self.fingerprint, detail=self.detail))
