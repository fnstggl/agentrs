import unittest
import numpy as np
from probe import classifier, codes, world, table
from reject import sequence
from transfer import experience, prior, predict, sample


class OrderChecks(unittest.TestCase):
    def test_variant_keeps_same_inputs(self):
        x, _, q, _, *_ = world(1200)
        other, _, ask, _, *_ = world(1200, True)
        np.testing.assert_equal(x, other)
        np.testing.assert_equal(q, ask)

    def test_distinct_addresses_same_content(self):
        x = np.zeros((8, 8, 4), dtype='f')
        x[:, 0, 0] = x[:, 1, 1] = 1.
        d = np.array([[[1.,0,0,0],[0,1.,0,0]]],dtype='f')
        np.testing.assert_equal(codes(x, d, 'content', 8), codes(x[:, ::-1], d, 'content', 8))
        self.assertFalse(np.array_equal(codes(x, d, 'address', 8), codes(x[:, ::-1], d, 'address', 8)))

    def test_counts_and_label_permutation(self):
        x, y, q, _, k, _ = world(321)
        keys = codes(x[:16], sample(x[:16], 102, 12), 'address', 16)
        score, freq = table(keys, y[:16], k)
        s2, f2 = table(keys, k-1-y[:16], k)
        np.testing.assert_allclose(score, s2)
        np.testing.assert_equal(freq, f2[:, :, ::-1])
        np.testing.assert_equal(freq.sum((1,2)), np.full(len(keys),16))

    def test_probe_query_independence(self):
        x, y, q, _, k, _ = world(321)
        for kind in ('address', 'random', 'content', 'offset'):
            run = lambda a: classifier(x[:32], y[:32], a, k, 33, kind, width=32)
            p = run(q)
            np.testing.assert_allclose(p[:1], run(q[:1]))
            np.testing.assert_allclose(p.sum(1), 1.)

    def test_later_answers_cannot_change_early_belief(self):
        x, y, q, _, k, _ = world(321)
        reps = {0:np.eye(64),64:prior(experience(322))}
        early = sequence(x, y, q[:4], k, reps, 897)[8]
        y[8:] = k-1-y[8:]
        alt = sequence(x, y, q[4:8], k, reps, 897)[8]
        self.assertAlmostEqual(early[0], alt[0])
        same = sequence(x, y, q[:4], k, reps, 897)[8]
        np.testing.assert_allclose(early[1], same[1])

    def test_transfer(self):
        x, y, q, _, k, _ = world(321)
        K = prior(experience(322)+experience(326))
        self.assertGreater(np.linalg.eigvalsh(K).min(),0.)
        keys = codes(np.concatenate([x[:8], q]), sample(x[:8], 0, 32), "address", 8)
        p = predict(K, keys, y[:8], k)
        np.testing.assert_allclose(p.sum(1), 1.)
        np.testing.assert_allclose(p[:1], predict(K, keys[:,:9], y[:8], k))
        np.testing.assert_allclose(p[:,::-1], predict(K, keys, k-1-y[:8], k))


if __name__ == '__main__':
    unittest.main()
