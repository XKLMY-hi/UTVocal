"""Run independent planning and voice selection with wholly synthetic inputs.

From the repository root run python -m examples.gen2_score.
"""

import numpy as np
import torch

from utvocal.gen2 import bank, diction, performer, session, timbre


def main():
    torch.manual_seed(17)
    notes = (
        diction.Syllable(4800, 28800, 67, "s", "o"),
        diction.Syllable(28800, 76800, 69, "r", "a"),
    )
    expert = session.Expert(performer.Planner().eval(), diction.Diction().eval())
    proposal = expert.propose(notes, 81600, vibrato=[0, 1], windows=[(0.0, 1.0), (0.5, 1.0)])
    frames = np.arange(len(proposal.performance.pitch))
    lock = proposal.performance.active & (frames >= 165) & (frames < 180)
    drawing = proposal.edited(np.zeros(len(frames)), lock)
    assert np.all(drawing.performance.pitch[lock] == 0.0)
    print("Pitch frames", len(frames), "locked", int(lock.sum()))

    # Synthetic formant shapes exercise the API. No recognizable voice is used.
    def make(name, cv, mid, layer, k):
        x = np.linspace(0.0, 1.0, timbre.DIM)
        spectrum = timbre.normalize(0.15 * np.sin(k * x))
        return bank.Take(name, name, "main", cv, mid, tuple(spectrum.tolist()), layer=layer)

    store = bank.Bank(
        [
            make("a", "so", 60, "C4", 7.0),
            make("b", "ra", 60, "C4", 8.0),
            make("c", "ra", 69, "A4", 9.0),
        ]
    )
    field = session.Voice(store, timbre.ColorField().eval(), "main")
    lane = [bank.Request("main", "so", 67), bank.Request("main", "ra", 69, -1.0, uid="b")]
    target, evidence = field.predict(lane)
    assert evidence[1].ids == ("b",)
    assert evidence[1].unknown_effort and evidence[1].inferred_effort
    assert notes[1].midi == 69 and store.takes["b"].pitch == 60
    assert target.shape == (2, timbre.DIM)
    print("Source register", store.takes["b"].layer, "target key", notes[1].midi)
    print("Note targets", target.shape, "selection", evidence[1].match)


if __name__ == "__main__":
    main()
