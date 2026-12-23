"""Regression for the miniature acoustic training example."""

import unittest

import torch

from examples.gen21_train import acoustic_loss, run


class Training(unittest.TestCase):
    def test_updates(self):
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            before, after = run(torch.device("cpu"))
            self.assertLess(after, before)
        finally:
            torch.set_num_threads(threads)

    def test_inactive_frames(self):
        target = torch.zeros(1, 3, 2)
        pred = torch.tensor([[[1.0, 1.0], [9.0, 9.0], [3.0, 3.0]]], requires_grad=True)
        mask = torch.tensor([[1.0, 0.0, 1.0]])
        loss = acoustic_loss(pred, target, mask)
        self.assertAlmostEqual(loss.item(), 5.0)
        loss.backward()
        self.assertEqual(pred.grad[0, 1].abs().sum().item(), 0.0)
        with self.assertRaises(ValueError):
            acoustic_loss(pred, target, torch.zeros_like(mask))
        with self.assertRaises(ValueError):
            acoustic_loss(pred, target, mask[:, :2])
