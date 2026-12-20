import unittest

import torch

from utvocal.gen2.excitation import Excitation, color


class ExcitationTests(unittest.TestCase):
    def setUp(self):
        self.net = Excitation(width=8, bins=97)
        self.x = torch.zeros(2, 4, 48)
        self.c = torch.tensor([-1200.0, 0.0, 1200.0, 2400.0]).view(1, 4, 1).expand(2, -1, -1)
        self.h = torch.linspace(0.1, 1.0, 97).expand(2, 4, -1)
        self.n = self.h.flip(-1) * 0.3

    def test_neutral_initialization_and_grid(self):
        for matrix in self.net.periodic, self.net.diffuse:
            self.assertTrue((matrix >= 0.0).all())
            torch.testing.assert_close(matrix.sum(0), torch.ones(97))
        shift = self.net(self.x, self.c)
        self.assertEqual(shift[0].shape, self.h.shape)
        for z in shift:
            self.assertTrue(torch.equal(z, torch.zeros_like(z)))
        for a, b in zip(color(self.h, self.n, shift), (self.h, self.n), strict=True):
            self.assertTrue(torch.equal(a, b))

    def test_masks_and_filter_power(self):
        w = torch.tensor([0.0, 0.2, 0.7, 1.0]).view(1, 4, 1).expand(2, -1, -1)
        u, v = color(self.h, self.n, (3.0 * self.h, -5.0 * self.n), w)
        self.assertTrue(torch.equal(u[:, 0], self.h[:, 0]))
        self.assertTrue(torch.equal(v[:, 0], self.n[:, 0]))
        self.assertGreater(float((v[:, -1] - self.n[:, -1]).abs().max()), 0.01)
        power = lambda a, b: (a.square() + b.square()).sum(-1)
        torch.testing.assert_close(power(u, v), power(self.h, self.n))
        z = torch.zeros_like(self.h)
        self.assertFalse(color(z, z, (self.h, self.n))[0].any())

    def test_bounded_response_and_single_branch(self):
        for net in (self.net, Excitation(width=5, bins=97, noise_only=True)):
            with torch.no_grad():
                net.mapping[-1].bias.fill_(30.0)
            p, n = net(self.x, self.c)
            self.assertLessEqual(float(p.detach().abs().max()), 6.0)
            self.assertLessEqual(float(n.detach().abs().max()), 9.0)
            self.assertGreater(float(n.detach().mean()), 8.0)
            if net.noise_only:
                self.assertFalse(p.any())
            else:
                self.assertFalse(torch.equal(p[:, 0], p[:, -1]))

    def test_upper_only_keeps_low_harmonics_and_controls_noise(self):
        with torch.no_grad():
            self.net.mapping[-1].bias.fill_(3.0)
        c = self.c.clone()
        c[:, 0] = -2400.0
        c[:, 1] = -1200.0
        h, n = self.net(self.x, c)
        a, b = self.net.upper(self.x, c)
        low = self.net.hz <= 640.0
        high = self.net.hz >= 1120.0
        self.assertFalse(a[..., low].any())
        self.assertFalse(b[:, 0, low].any())
        self.assertTrue((b[:, 1, low] > -6.0).all() and (b[:, 1, low] < 0.0).all())
        self.assertTrue((b[:, 2:, low] == -6.0).all())
        torch.testing.assert_close(a[..., high], h[..., high] * 0.5)
        torch.testing.assert_close(b[..., high], n[..., high])
        self.assertTrue((a.abs() <= 3.0).all() and (b.abs() <= 9.0).all())

    def test_upper_shelf_is_explicit_and_bypassable(self):
        shift = self.net.upper(self.x, self.c)
        self.assertFalse(shift[0].any())
        self.assertTrue((shift[1] < 0.0).any())
        out = color(self.h, self.n, shift, amount=0.0)
        self.assertTrue(torch.equal(out[0], self.h) and torch.equal(out[1], self.n))
        with self.assertRaises(ValueError):
            self.net.upper(self.x, self.c[:, 1:])

    def test_gradient(self):
        u, v = color(self.h, self.n, self.net(self.x, self.c))
        (u.mean() - v.mean()).backward()
        g = self.net.mapping[-1].bias.grad
        self.assertTrue(torch.isfinite(g).all())
        self.assertGreater(float(g.abs().max()), 0.0)

    def test_bad_calls(self):
        for key, value in [("width", 0), ("noise_only", 1), ("bins", 1)]:
            with self.assertRaises(ValueError):
                Excitation(**{"width": 8, key: value})
        for a, b in [
            (self.x, self.c[:, 1:]),
            (self.x[..., :47], self.c),
            (self.x, self.c * float("nan")),
        ]:
            with self.assertRaises(ValueError):
                self.net(a, b)
        for gate in [-0.1, 1.01, True, torch.ones(2, 1), torch.full_like(self.c, float("nan"))]:
            with self.assertRaises(ValueError):
                color(self.h, self.n, (self.h, self.n), gate)
        for z in (-self.h, self.h[:1], self.h.double(), self.h * float("inf")):
            with self.assertRaises(ValueError):
                color(z, self.n, (self.h, self.n))
        with self.assertRaises(ValueError):
            color(self.h, self.n, (self.h * 25, self.n))


if __name__ == "__main__":
    unittest.main()
