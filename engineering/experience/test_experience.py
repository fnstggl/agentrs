"""Run from this directory with python -m unittest -v test_experience."""

import unittest
import numpy as np
import torch
from worlds import tensors, practice
from learner import Investigator, bayes
from train import step
from plant import plant, rollout, oracle
from evaluate import episode
from memory import Memory
from skills import grid, SYMBOLS
from concepts import explore
from continual import complete
from hybrid import information
from codec import _measure, _chunk
from transfer import transfer
from repair import controller


class TestLearning(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(92)
        torch.set_num_threads(1)
        self.net = Investigator()
        self.ep = practice(18, 10)
        self.o, self.v, self.x, self.y, self.q, self.t = tensors(self.ep)

    def test_live_path(self):
        loss, _ = step(self.net, tensors(self.ep), 2, "full")
        loss.backward()
        for name, p in self.net.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm() > 0, name)
        for p in (self.net.risk[-1].weight,):
            self.assertTrue((p.grad.norm(dim=1) > 0).all())

    def test_gradient(self):
        net = Investigator(width=16, loops=2).double()
        z = [a.double() for a in [self.o, self.v, self.x[:, :2], self.y[:, :2], self.q]]

        def f():
            return net(*z)["mu"].square().mean()

        f().backward()
        with torch.no_grad():
            for p in [net.phi[0].weight, net.slots, net.out[-1].weight]:
                key = p.grad.abs().argmax()
                p.view(-1)[key] += 1e-5
                high = f()
                p.view(-1)[key] -= 2e-5
                low = f()
                p.view(-1)[key] += 1e-5
                self.assertAlmostEqual(
                    float((high - low) / 2e-5), float(p.grad.flatten()[key]), places=7
                )

    def test_no_peeking(self):
        for policy in ("design", "gain", "random"):
            first = episode(self.ep, self.net, policy, shots=tuple(range(9)))
            censored = np.full_like(self.ep[3], np.nan)
            for k in range(8):
                a = first[k]["choice"]
                censored[np.arange(10), a] = self.ep[3][np.arange(10), a]
            hidden = (
                *self.ep[:3],
                censored,
                self.ep[4],
                np.full_like(self.ep[5], np.nan),
                self.ep[6],
            )
            second = episode(hidden, self.net, policy, shots=tuple(range(9)))
            for k in first:
                for variable in ["choice", "reuse", "rho", "switch"]:
                    np.testing.assert_array_equal(first[k][variable], second[k][variable])
            self.assertTrue(np.isnan(second[0]["mse"]).all())

    def test_contextual_representation(self):
        u = self.net(self.o, self.v, self.x[:, :3], self.y[:, :3], self.q)
        v = self.net(self.o, self.v, self.x[:, :3], -self.y[:, :3], self.q)
        self.assertGreater((u["params"][:, :, 8:] - v["params"][:, :, 8:]).abs().max(), 1e-5)
        self.assertGreater((u["weights"] - v["weights"]).abs().max(), 1e-4)
        self.assertGreater(torch.linalg.eigvalsh(u["cov"]).min(), -1e-4)

    def test_reset(self):
        for n in [0, 1, 2, 8]:
            a = [self.x[:, :n], self.y[:, :n], self.q, "reset"]
            r = bayes(self.o, self.v, *a)
            s = bayes(self.o * float("nan"), self.v * float("nan"), *a)
            for u, v in zip(r, s):
                torch.testing.assert_close(u, v)

    def test_conditional_covariance(self):
        gen = np.random.default_rng(8)
        history = gen.normal(size=(30, 5, 2))
        m = Memory(5, 2)
        for w in history:
            m.consolidate(w)
        np.testing.assert_allclose(m.mean, history.mean(0), atol=1.0e-10)
        d = history - m.mean
        np.testing.assert_allclose(m.scatter, np.einsum("bik,bjk->ij", d, d) / 2.0)
        x, y = gen.normal(size=(4, 5)), gen.normal(size=(4, 2))
        s = m.start(1, 0.1)
        mu, C = m.prior()
        ref = mu + C @ x.T @ np.linalg.solve(x @ C @ x.T + 0.1 * np.eye(4), y - x @ mu)
        for a, b in zip(x, y):
            s.update(a[None], b[None])
        np.testing.assert_allclose(s.m[0], ref, atol=1.0e-10)

    def test_probe_discriminates(self):
        action = np.array([[[0.0, 0.0], [-1.0, 1.0]]])
        score = information(action, np.full((1, 2), 0.5), action, 0.035)
        self.assertTrue(score[0, 0] < 1.0e-9 and score[0, 1] > 0.4)

    def test_symbols(self):
        hist = grid(5, 2)
        ids = grid(6, 48, True)
        self.assertFalse((hist[:, None] == ids[None]).all(2).any())
        a = complete(SYMBOLS[hist])
        y = SYMBOLS[ids]
        first = explore(a, SYMBOLS, y, 41, policy="diagnose")
        revealed = first[8][1]
        corrupt = y.copy()
        corrupt[~revealed] = np.nan
        second = explore(a, SYMBOLS, corrupt, 41, policy="diagnose")
        for k in first:
            for v, w in zip(first[k], second[k]):
                np.testing.assert_array_equal(v, w)
        self.assertTrue((np.take_along_axis(ids, first[8][0], axis=1) == np.arange(36)).all())

    def test_real_codec(self):
        for s in range(8):
            scores = _measure(_chunk(s, 17, 4096))
            self.assertTrue(len(scores) == 16 and np.isfinite(scores).all())

    def test_plant(self):
        *_, world = plant(752, 16)
        logs = []
        first = rollout(world, lambda q: q[:, :, 0], record=logs.append)
        np.testing.assert_array_equal(first, rollout(world, lambda q: q[:, :, 0]))
        self.assertEqual(len(logs), 18)
        self.assertLess(oracle(world).mean(), first.mean())

    def test_retrieval(self):
        a = controller(94)
        b = controller(94, mode="last")
        np.testing.assert_allclose(a[:, 0], b[:, 0])
        self.assertLess(a[:, 1].sum(), b[:, 1].sum())


if __name__ == "__main__":
    unittest.main()
