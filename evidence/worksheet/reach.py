"""A worksheet buyer and a complete equivalence oracle for decoded expressions."""
from itertools import permutations
from random import Random
import numpy as np


STAGES = (8, 12, 14, 16, 22, 26, 30)
ZERO = (0,)*8
HIGH = (3,)*8
OPEN = ((ZERO,)*8, (HIGH,)*8)


def paths(tree):
    """Path constraints use v >= u + cost for an edge (u, v, cost)."""
    law, pairs, leaves = tree
    if law == 'simple':
        return [(leaves[0], ())]
    if law not in ('current', 'history'):
        raise ValueError(law)
    out = []
    for i, leaf in enumerate(leaves):
        node = 0
        edges = []
        for b in (2, 1, 0):
            a, c = pairs[node]
            c += 8 * (law == 'history')
            right = (i >> b) & 1
            edges.append((c, a, 0) if right else (a, c, 1))
            node = node*2 + 1 + right
        out.append((leaf, tuple(edges)))
    return out


def satisfy(edges):
    """Return the least feasible assignment or None for a contradiction."""
    v = [0]*16
    while True:
        stable = True
        for a, b, d in edges:
            lower = v[a]+d
            if lower > v[b]:
                if lower > 3:
                    return None
                stable = False
                v[b] = lower
        if stable:
            return tuple(v)


def separate(left, right, work=None):
    """Return one or two legal rows distinguishing decoded outputs, or None."""
    if work is not None:
        work['oracle_calls'] += 1
    lp, rp = paths(left), paths(right)
    for i, p in lp:
        for j, q in rp:
            if i == j:
                continue
            for a, b in ((i,j), (j,i)):
                if work is not None:
                    work['systems'] += 1
                v = satisfy(p + q + ((a, b, 1),))
                if v is not None:
                    return (v[:8],) if not any(v[8:]) else (v[8:], v[:8])
    return None


def simple(x, y):
    if len(x) < 4:
        return None
    found = np.flatnonzero(np.all(x == y[..., None], axis=(0, 1)))
    return int(found[0]) if len(found) == 1 else None


def force(i):
    cols = iter([(1,1,1), *permutations(range(3))])
    code = [(3,)*3 if j == i else next(cols) for j in range(8)]
    return [tuple(int(j != i) for j in range(8)), *zip(*code)]


def references(x):
    old = np.zeros_like(x)
    for k in range(1, x.shape[1]):
        old[:, k] = np.where(x[:, k-1], x[:, k-1], old[:, k-1])
    return old


def tables(bank):
    return (np.array([tree[0] == 'history' for tree in bank]),
            np.array([tree[1] for tree in bank], dtype=np.int64),
            np.array([tree[2] for tree in bank], dtype=np.int64))


def predictions(model, current, before):
    history, pairs, leaves = model
    n, m = len(current), len(history)
    t, col = np.arange(n)[:, None], np.arange(m)
    node = np.zeros((n,m), dtype=np.int64)
    for _ in range(3):
        a, b = pairs[col, node].transpose(2, 0, 1)
        rhs = np.where(history, before[t, b], current[t, b])
        node = 2*node + 1 + (current[t, a] >= rhs)
    return current[t, leaves[col, node-7]]


def scripts(bank, work):
    probes = []
    for other in bank[1:]:
        sep = separate(bank[0], other, work)
        if sep is not None and sep not in probes:
            probes.append(sep)
            if len(probes) == 16:
                break
    return probes


def greedy(bank, probes, fallback, rng, work):
    model = tables(bank)
    history = model[0].any()
    m = len(bank)
    i, j = np.triu_indices(m, 1)
    book = []
    z = np.zeros(8, np.int64)

    def score(values, before):
        work['proposed_predictions'] += len(values)*m
        return predictions(model, values, before)

    def split(p):
        work['pair_tests'] += len(p)*len(i)
        return np.count_nonzero(p[:, i] != p[:, j], axis=1)

    while len(book) < 8 and len(i):
        # Keep probes first for deterministic ties. Score actual carried state.
        rows = [row for script in probes for row in script]
        rows.extend(tuple(rng.randrange(4) for _ in range(8)) for _ in range(128))
        x = np.asarray(rows)
        p = score(x, np.broadcast_to(z, x.shape))
        values = 2 * split(p)
        a = int(values.argmax())
        best, option, response = int(values[a]), [rows[a]], p[a]
        if history and len(book) <= 6:
            pairs = [v for v in probes if len(v) == 2]
            pairs.extend((tuple(rng.randint(1, 3) for _ in range(8)),
                          tuple(rng.randrange(4) for _ in range(8))) for _ in range(128))
            prep, test = np.asarray(pairs).transpose(1, 0, 2)
            pp = 4*score(prep, np.broadcast_to(z, prep.shape))
            pp += score(test, np.where(prep, prep, z))
            gains = split(pp)
            b = int(gains.argmax())
            if gains[b] > best:
                option, response, best = pairs[b], pp[b], int(gains[b])
        if best == 0:
            option = [fallback[len(book)]]
            response = score(np.asarray(option), z[None, :])[0]
        keep = response[i] == response[j]
        work['splits'].append([len(option), int(np.count_nonzero(~keep))])
        i, j = i[keep], j[keep]
        for row in option:
            book.append(row)
            z = np.where(row, row, z)
    return tuple(book + fallback[len(book):])


def next_sheet(x, y, bank=()):
    """x shape (n,8,8), y decoded shape (n,8), bank of compatible or earlier trees."""
    n = len(x)
    if not 0 <= n < 32 or n != len(y):
        raise ValueError('worksheet budget or mismatched transcript')
    if n < 2:
        return OPEN[n], dict(rule='opening')
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != (n,8,8) or y.shape != (n,8):
        raise ValueError('worksheet shape')
    rng = Random(8310210+n)
    base = [tuple(rng.randrange(4) for _ in range(8)) if t % 2 else
            tuple(rng.sample([0,0,1,1,2,2,3,3], 8)) for t in range(8)]
    if n in (2,3):
        x0 = tuple((i // (3**(n-2))) % 3 for i in range(8))
        base[:3] = [x0, HIGH, x0]
        return tuple(base), dict(rule='digits', place=n-2)
    match = simple(x, y)
    if n == 4 and match is not None:
        base[:4] = force(match)
        return tuple(base), dict(rule='force', index=match)
    if n < 8 or match is not None or len(bank) < 2:
        return tuple(base), dict(rule='fallback', size=len(bank), simple=match)
    pred = predictions(tables(bank), x.reshape(-1,8), references(x).reshape(-1,8))
    valid = np.all(pred == y.reshape(-1,1), axis=0)
    survivors = [t for k,t in enumerate(bank) if valid[k]]
    w = dict(rule='bank', size=len(bank), remaining=len(survivors),
             paid_predictions=int(pred.size), proposed_predictions=0,
             pair_tests=0, oracle_calls=0, systems=0, splits=[])
    probes = scripts(survivors, w)
    w['separators'] = len(probes)
    if not probes:
        return tuple(base), w
    sheet = greedy(survivors, probes, base, Random(8311210+n), w)
    if w['splits'][0][1] == 0:
        raise RuntimeError('failed to distinguish a known feasible pair')
    return sheet, w


def stream(submit, sampler, n=32, lock=None):
    """Optional driver. Record the original coded replies. Invoke lock after sheet 16."""
    if not 1 <= n <= 32:
        raise ValueError('worksheet cap')
    rows, events, bank = [], [], []
    for t in range(n):
        x = np.array([book for book, _ in rows], dtype=np.int64)
        y = np.array([r for _, r in rows], dtype=np.int64)
        if t and y[0,0]:
            y = 3-y
        solve = None
        if t in STAGES and simple(x,y) is None:
            bank, solve = sampler(x,y,limit=128)
        book, event = next_sheet(x,y,bank)
        events.append(dict(query=event, inverse=solve))
        reply = tuple(submit(book))
        rows.append((book, reply))
        if t == 15 and lock is not None:
            lock(tuple(rows))
    return rows, events
