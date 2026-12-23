"""Demonstrate how an editor can switch between two compiled colors, with no recordings.

Run python -m examples.gen21_adapter from the project root. All spectra and
frame features in this example are synthetic. The example emits no audio.
"""

import numpy as np
import torch

from utvocal.gen2 import articulation_color as color
from utvocal.gen2 import bank, singing, timbre, voiceprint


def enroll(encoder):
    contours = np.sin(np.outer([3, 5, 8], np.linspace(0, 1, timbre.DIM))) * 0.2
    # A reviewed bank can supply multiple pitches and connected vowels.
    catalog = bank.Bank(
        [
            bank.Take(
                "one",
                "first",
                "lead",
                "sa",
                57,
                tuple(contours[0].tolist()),
                context="-",
            ),
            bank.Take(
                "two",
                "second",
                "lead",
                "a",
                64,
                tuple(contours[1].tolist()),
                context="i",
            ),
        ]
    )
    noise = np.zeros((color.N, timbre.DIM))
    first = color.compile_color(
        encoder, catalog, "lead", noise, attacks={"one": contours[2]}
    )
    # A separate front end supplies only measured, labeled vowel observations.
    second = encoder.fit([0], [60.5], [0.0], contours[2:], ["third"])
    return first.dumps(), color.Color.plain(second).dumps()


def predict(model, encoder, parameters, shares):
    # This function receives the compiled parameters, with no source identifiers.
    colors = [color.Color.loads(p) for p in parameters]
    z = encoder.stack(c.voice for c in colors)
    accents = np.stack([c.articulation for c in colors])
    # Two toy notes. A host supplies features and a performance clock in production.
    note = np.repeat([0, 1], 48)
    age = (np.arange(len(note)) % 48 - 6) * 0.005
    active = np.ones(len(note), bool)
    consonant = (note == 0) & (age < 0)
    level = np.zeros_like(age)
    grid = np.column_stack((active, note, age, level, consonant, ~consonant))
    articulation = color.factors(["s", ""], ["-", "a"], note, consonant, active, age)
    coords = voiceprint.basis([0, 1], [64, 67], [0, 0])[note]

    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32)[None]

    return model(
        tensor(grid),
        tensor(coords),
        tensor(z),
        tensor(np.array(shares)[note]),
        articulation=(tensor(articulation), tensor(accents)),
    )


@torch.inference_mode()
def main():
    torch.manual_seed(3)
    encoder = voiceprint.Encoder(np.zeros(voiceprint.SHAPE))
    params = enroll(encoder)
    model = singing.SingingModel(6, encoder.prior, width=8).eval()
    whole = predict(model, encoder, params, [[1, 0], [1, 0]])
    switch = predict(model, encoder, params, [[1, 0], [0, 1]])
    torch.testing.assert_close(whole[:, :48], switch[:, :48])
    torch.testing.assert_close(whole[:, :, :2], switch[:, :, :2])
    assert not torch.equal(whole[:, 48:, 2:], switch[:, 48:, 2:])
    print("Bytes per color", len(params[0]), "frames", switch.shape[1])
    print("Only the second note changed color")


if __name__ == "__main__":
    main()
