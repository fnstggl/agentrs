"""Analytical reference for the relay holdout. Usage: python relay_bound.py"""
from itertools import combinations, permutations
import numpy as np


def one_shot_reference():
    """Exact expected Bayes scores given one uniform probe and a known relay prior.

    This enumeration uses the hidden simulator design and must stay outside
    the learner. It never uses any experimental task or seed. A fixed first
    setting realizes each of 16 activation masks with equal probability. For
    the second setting, exactly the differing bits flip, in a uniform subset
    of stages because the order is random. Each ordered list of four distinct
    channel pairs is equally likely. Thus the chance of repeating the observed
    code depends only on Hamming distance and source equality. For a different
    source, permutation symmetry divides the remaining mass by three. Random
    exit names split non-repeating codes equally in both cases.
    """
    pairs = list(combinations(range(4), 2))

    def route(stages, mask):
        p = list(range(4))
        for j, (a, b) in enumerate(stages):
            if mask & (1 << j):
                p[a], p[b] = p[b], p[a]
        return p

    masks = np.arange(16)
    exits = np.array([[route(stages, m) for m in masks] for stages in permutations(pairs, 4)])
    same = np.array([np.mean([(exits == exits[:, masks ^ m]).mean()
                              for m in range(16) if m.bit_count() == d]) for d in range(5)])
    panels = np.array([z for z in combinations(range(16), 8)
                       if all(len({m >> j & 1 for m in z}) == 2 for j in range(4))])
    distance = np.array([m.bit_count() for m in range(16)])
    p = same[distance[panels[:, :, None] ^ panels[:, None, :]]]

    def mean_unseen(fn):
        # Average over all valid panels and first actions, skipping the query itself.
        return float(((fn(p) + 3 * fn((1-p)/3)).sum(-1) - fn(1.)).mean() / 31)

    def entropy(q):
        return -q*np.log(np.maximum(1e-20, q)) - (1-q)*np.log(np.maximum(1e-20, (1-q)/3))

    return mean_unseen(entropy), mean_unseen(lambda q: np.maximum(q, (1-q)/3))


if __name__ == "__main__":
    nll, acc = one_shot_reference()
    print(f"Zero shots        NLL {np.log(4):.8f} accuracy {0.25:.8f}")
    print(f"One uniform probe NLL {nll:.8f} accuracy {acc:.8f}")
