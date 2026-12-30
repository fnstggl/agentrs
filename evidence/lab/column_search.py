"""Inference from worksheet inputs and aggregate disjunctions over their sources."""
from functools import lru_cache
from itertools import permutations
from random import Random
import numpy as np
from .sheet import check, compile_tree, decode, predict, last

PAIRS = tuple(permutations(range(8), 2))


def simple(col):
    return 'simple', [], [int(col)]


def matching(matrix):
    """Optimal bijection of terminal expressions to distinct columns."""
    scores = matrix.tolist()
    @lru_cache(None)
    def opt(mask):
        i = mask.bit_count()
        if mask == 255:
            return 0, ()
        best = -1
        for j in range(8):
            if mask >> j & 1:
                continue
            val, suffix = opt(mask | 1 << j)
            val += scores[i][j]
            if val > best:
                best, assignment = val, (j,)+suffix
        return best, assignment
    val, choice = opt(0)
    return val, list(choice)


def greedy(x, y, law):
    z = x if law == 'current' else last(x)
    left, right = np.array(PAIRS).T
    test = (x[:, :, left] < z[:, :, right]).reshape(-1, len(left))
    eligible = (x == y[:, :, None]).reshape(-1, 8)
    nodes = [np.arange(y.size)]
    chosen = []
    for i in range(7):
        idx = nodes[i]
        good = eligible[idx].astype(np.int64)
        yes = test[idx].T @ good
        no = good.sum(axis=0)-yes
        merit = yes.max(axis=1)+no.max(axis=1)
        merit[chosen] = -1
        best = int(np.argmax(merit))
        chosen.append(best)
        a = test[idx, best]
        nodes.extend([idx[a], idx[~a]])
    hits, leaves = matching(np.stack([eligible[rows].sum(axis=0) for rows in nodes[7:]]))
    spec = (law, [list(PAIRS[i]) for i in chosen], leaves)
    check(hits == np.sum(predict(spec, x) == y))
    return hits, spec


@lru_cache(maxsize=1)
def probe():
    rng = Random(1552901)
    x = np.array([rng.randrange(4) for _ in range(32*24*8)]).reshape(32, 24, 8)
    return x, last(x)


def consensus(bank):
    q, prior = probe()
    values = np.stack([predict(s, q, prior).reshape(-1) for s in bank])
    count = np.stack([(values == i).sum(axis=0) for i in range(4)])
    hit = count[values, np.arange(values.shape[1])].sum(axis=1)
    return int(hit.argmax()), hit.tolist()


def solve(rows, inverse):
    x, y, _ = decode(rows)
    counts = (x == y[:, :, None]).sum(axis=(0, 1))
    best = int(counts.argmax())
    baseline = simple(best)
    alternatives = [(int(counts[best]), baseline)]+[greedy(x, y, k) for k in ('current', 'history')]
    greedy_best = max(alternatives, key=lambda p: p[0])[1]
    bank, work = inverse(x, y)
    past = last(x)
    check(all(np.array_equal(predict(h, x, past), y) for h in bank))
    check(bank or not work['complete'] or counts[best] == y.size)
    pick, utility = consensus(bank) if bank else (None, [])
    first = winner = greedy_best
    fallback = False
    if counts[best] == y.size:
        first = winner = baseline
    elif bank:
        first, winner = bank[0], bank[pick]
    else:
        fallback = True
    specs = dict(start=simple(0), simple=baseline, greedy=greedy_best, first=first, pooled=winner)
    graphs = {k: (s, compile_tree(s).dump()) for k, s in specs.items()}
    return graphs, dict(greedy=alternatives, sources=counts.tolist(), solver=work,
                        bank=bank, selected=pick, utility=utility, fallback=fallback)
