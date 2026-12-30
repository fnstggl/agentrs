"""Adversarial and independent small checks for predictive-pair training."""
from itertools import permutations
import unittest

import numpy as np
import torch
from torch.nn.functional import softplus
from lab import future_pairs as fp
from splice import course

if __package__:
    from . import check_course as reader
    from . import check_overlap
else:
    import check_course as reader
    import check_overlap


def features(tokens, known):
    """Build the features with explicit pairwise comparisons of signed slots."""
    v = known.numpy()
    tokens = tokens.numpy()
    onehot = (tokens[..., None] == np.arange(1, 4)).reshape(len(v), len(v[0]), -1)
    nodes = np.concatenate((onehot, v, v != 0), axis=-1)
    both = (v[:, :, None] != 0) & (v[:, None, :] != 0)
    opposite = (v[:, :, None] == -v[:, None, :]) & both
    matched = ((tokens[:, :, None] == tokens[:, None, :]) & (tokens[:, :, None] > 0))[..., :3]
    n, k = both.sum(-1, keepdims=True), opposite.sum(-1, keepdims=True)
    rel = np.concatenate((matched, n / 4., (n - 2*k) / 4., k > 0), axis=-1)
    mask = (k[..., 0] == 0) & ~np.eye(v.shape[1], dtype=bool)
    return torch.tensor(nodes).float(), torch.tensor(rel).float(), torch.tensor(mask)


def direct(theta, x, v):
    """Evaluate the pair recurrence by matrix arithmetic and explicit GRU gates."""
    node, edge, mask = features(x, v)
    def linear(z, key):
        return z @ theta[key+'.weight'].T + theta[key+'.bias']
    def swish(z):
        return z * torch.sigmoid(z)
    h = swish(linear(node, 'embed.0'))
    for t in range(3):
        u = linear(h, 'src')
        r = swish(u[:, :, None] + u[:, None, :] + linear(edge, 'rel'))
        p = swish(linear(r, 'shared.0'))
        if t < 2:
            msg = torch.cat([p.sum(2)/p.shape[2], p.amax(2)], dim=-1)
            def gates(y, key):
                return (y @ theta['recur.weight_'+key].T + theta['recur.bias_'+key]).chunk(3, -1)
            r0, z0, n0 = gates(msg, 'ih')
            r1, z1, n1 = gates(h, 'hh')
            r = torch.sigmoid(r0 + r1)
            z = torch.sigmoid(z0 + z1)
            h = z*h + (1-z)*torch.tanh(n0+r*n1)
    return linear(h, 'future'), linear(p, 'split').squeeze(-1), mask


def direct_loss(scores, v, future, shift):
    a, b, mask = scores
    y = future[[(i - shift) % len(future) for i in range(len(future))]]
    split = (y.unsqueeze(1) != y.unsqueeze(2)).any(-1)
    def logloss(z, target, selected):
        return softplus(torch.where(target.bool(), -z, z)[selected]).mean()
    return logloss(a, y, v[:, :, 1:] == 0) + logloss(b, split, mask)


class TestTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)

    def test_call_boundary(self):
        # The response stream uses a callable with no device method or state attributes.
        words = reader.sample(17, 3)[-1]
        desired = set(words) | {w+s for w in words for s in reader.SUFFIXES}
        def run(bit):
            used = set()
            def ask(w):
                self.assertIn(w, desired)
                self.assertNotIn(w, used)
                used.add(w)
                return (sum(w) % 2) ^ (0 if w in words else bit)
            data, bill = course.lesson(ask, words)
            self.assertEqual(used, desired)
            self.assertEqual(bill, [len(words), sum(map(len, words)), len(desired), sum(map(len, desired))])
            return data
        a, b, y = run(0)
        p, q, z = run(1)
        np.testing.assert_array_equal(a, p)
        np.testing.assert_array_equal(b, q)
        np.testing.assert_array_equal(y != z, b[:, 1:] == 0)

    def test_kernel_and_gradient(self):
        torch.manual_seed(48183)
        model = fp.PairNet()
        for batch, shift in [(0, 0), (1, 1), (0, 2)]:
            rows = [reader.episode(batch, i)[0] for i in range(6)]
            x, v, y = [torch.tensor(np.stack(items)) for items in zip(*rows)]
            theta = dict(model.named_parameters())
            expected = direct(theta, x, v)
            actual = model(x, v)
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(actual[1], actual[1].transpose(1, 2))
            for a, b in zip(fp.visible(x,v,3), features(x,v), strict=True):
                self.assertTrue(torch.equal(a, b))
            eligible, targets = reader.masks(v.numpy(), y.numpy())
            self.assertTrue(np.array_equal(eligible, actual[2].numpy()))
            self.assertTrue(np.array_equal(targets, fp.targets(y).numpy()))
            captured = []
            def record(module, args):
                captured.append(args)
            hook = model.register_forward_pre_hook(record)
            loss = fp.cost(model, (x, v, y.roll(2, 0) if shift == 2 else y), shift == 1)
            hook.remove()
            self.assertEqual(len(captured), 1)
            self.assertEqual(len(captured[0]), 2)
            self.assertIs(captured[0][0], x)
            self.assertIs(captured[0][1], v)
            ref = direct_loss(expected, v, y, shift)
            torch.testing.assert_close(ref, loss, atol=1e-6, rtol=1e-5)
            grad = torch.autograd.grad(loss, tuple(theta.values()))
            compare = torch.autograd.grad(ref, tuple(theta.values()))
            for g, target in zip(grad, compare, strict=True):
                self.assertTrue(torch.isfinite(g).all() and g.abs().max() > 0)
                torch.testing.assert_close(g, target, atol=3e-6, rtol=1e-4)

    def test_permutation_and_sign(self):
        torch.manual_seed(226)
        net = fp.PairNet()
        words = reader.sample(5, 0)[-1]
        rows = [(w, int(sum(w) % 3 == 0)) for w in words]
        y, p, mask = fp.forecast(net, rows)
        suffixes = reader.SUFFIXES
        for perm in permutations(range(3)):
            rename = lambda w: tuple(perm[t] for t in w)
            col = [suffixes.index(rename(w)) for w in suffixes]
            for flip in (0, 1):
                new_rows = [(rename(w), bit ^ flip) for w, bit in rows]
                yy, pp, mm = fp.forecast(net, new_rows)
                np.testing.assert_allclose(yy[:, col], 1-y if flip else y, atol=1e-7)
                np.testing.assert_array_equal(p, pp)
                np.testing.assert_array_equal(mask, mm)

    def test_local_window(self):
        rows = [((0,), 0), ((1,), 0), ((2,), 0), ((0,)*4, 0), ((1,0,0,0), 1)]
        tok, v, _, _ = fp.encode(rows)
        _, _, eligible = fp.visible(torch.tensor(tok)[None], torch.tensor(v)[None], 3)
        self.assertTrue(eligible[0, 0, 1])
        self.assertEqual(reader.longer_conflicts(list(dict(rows)), dict(rows)), 2)

    def test_behavior_equivalence(self):
        # A never revisited reset bit is unobservable. A loop to it is observable.
        small = [[(0, 0, 0)], [0], 0]
        large = [[(1, 1, 1), (2, 2, 2), (1, 1, 1)], [1, 0, 0], 0]
        self.assertTrue(check_overlap.agree(small, large))
        self.assertEqual(check_overlap.canonical(small), check_overlap.canonical(large))
        large[0][2] = (1, 0, 1)
        self.assertFalse(check_overlap.agree(small, large))
        self.assertNotEqual(check_overlap.canonical(small), check_overlap.canonical(large))


if __name__ == '__main__':
    unittest.main()
