"""Run independent planning and voice selection with wholly synthetic inputs.

From the repository root run python -m examples.gen2_score.
"""

import numpy as np
import torch

from utvocal.gen2 import (
    bank,
    diction,
    events,
    levels,
    performer,
    review,
    session,
    timbre,
)


def main():
    torch.manual_seed(17)
    notes = (
        diction.Syllable(4800, 28800, 67, "s", "o"),
        diction.Syllable(28800, 76800, 69, "r", "a"),
    )
    neutral = levels.Accents(np.zeros((levels.DIM, len(levels.POSITIONS))))
    expert = session.Expert(performer.Planner().eval(), diction.Diction().eval(), accents=neutral)
    proposal = expert.propose(notes, 81600, vibrato=[0, 1], windows=[(0.0, 1.0), (0.5, 1.0)])
    frames = np.arange(len(proposal.performance.pitch))
    lock = proposal.performance.active & (frames >= 165) & (frames < 180)
    drawing = proposal.edited(np.zeros(len(frames)), lock)
    assert np.all(drawing.performance.pitch[lock] == 0.0)
    print("Pitch frames", len(frames), "locked", int(lock.sum()))
    swelling = drawing.accent(1, gain=1.0, slope=6.0)
    assert np.array_equal(swelling.performance.pitch, drawing.performance.pitch)
    assert np.allclose(swelling.syllable_db[1, [0, 2, 4]], [-2.0, 1.0, 4.0])
    print("Vowel levels in dB", swelling.syllable_db[1].round(2))

    # These are already resolved OTO intervals. A host supplies stable clip IDs.
    ordinary = [
        review.Entry("a", "so_C4", 0, 19200, 110, 0, 65),
        review.Entry("b", "ra_C4", 0, 19200, 80, 0, 40),
        review.Entry("c", "ra_A4", 0, 19200, 80, 0, 40),
    ]
    tail = review.Entry("d", "release", 0, 9600, 0, 0, 0)
    mapping = {
        row.uid: review.Assignment("voice", "main", cv, layer=layer)
        for row, cv, layer in zip(ordinary, ["so", "ra", "ra"], ["C4", "C4", "A4"], strict=True)
    }
    mapping[tail.uid] = review.Assignment("tail_exhale", "main", variant="soft")
    approved = review.Review([*ordinary, tail], mapping)

    # Synthetic formant shapes exercise the API. No recognizable voice is used.
    def analyze(row):
        mid, k = {"a": (60, 7.0), "b": (60, 8.0), "c": (69, 9.0)}[row.clip]
        x = np.linspace(0.0, 1.0, timbre.DIM)
        spectrum = timbre.normalize(0.15 * np.sin(k * x))
        return mid, spectrum

    store, skipped = approved.extract(analyze)
    assert not skipped and tail.uid not in store.takes
    # Merely assigning a breath variant never inserts a breath.
    lane = events.render(81600, [(4800, 76800)], [], None)
    assert not lane.any()
    pin = ordinary[1].uid
    field = session.Voice(store, timbre.ColorField().eval(), "main")
    lane = [
        bank.Request("main", "so", 67),
        bank.Request("main", "ra", 69, bank.EFFORT["Low"], uid=pin),
    ]
    target, evidence = field.predict(lane)
    assert evidence[1].ids == (pin,)
    assert evidence[1].unknown_effort and evidence[1].inferred_effort
    assert notes[1].midi == 69 and store.takes[pin].pitch == 60
    assert target.shape == (2, timbre.DIM)
    print("Source register", store.takes[pin].layer, "target key", notes[1].midi)
    print("Note targets", target.shape, "selection", evidence[1].match)


if __name__ == "__main__":
    main()
