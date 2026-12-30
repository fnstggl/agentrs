"""Development competitor. Learn a prior on responses to interventions on
up to three signals. Extrapolate to a fourth signal by reversible face splits.

Practice samples *behaviors*, never programs or structure labels. Search is
engineered and exhaustive on the declared support bound, so the claim concerns
learned completion inside this bound. The author also designed the event host.
No cross-domain, independent confirmation or recursive-improvement claim.
"""
from functools import lru_cache
from itertools import combinations, permutations
import numpy as np
from .program import factor, rebind


def _cube(d):
    return (np.arange(1 << d)[:, None] >> np.arange(d)) & 1


def practice(n=8192, seed=27813):
    """Each random device gets eight interventions. Public replies only."""
    rng = np.random.default_rng(seed)
    raw = _cube(3).astype(np.uint8)
    states = np.empty((n, 11, 8), np.uint8)
    states[:, :3, :] = raw.T
    r = np.arange(n)
    for j in range(3, 11):
        a = states[r, rng.integers(j, size=n)] ^ rng.integers(2, size=(n, 1))
        b = states[r, rng.integers(j, size=n)] ^ rng.integers(2, size=(n, 1))
        op = rng.integers(3, size=(n, 1))
        states[:, j, :] = np.where(op == 0, a & b, np.where(op == 1, a | b, a ^ b))
    return states[r, rng.integers(3, 11, size=n)] ^ rng.integers(2, size=(n, 1))


def _compress(rows):
    return rows @ (1 << np.arange(rows.shape[1]))


def fit(replies):
    """Exchangeable counts on canonical slices, with pseudocount smoothing.
    The conditional of a fourth signal composes two independently drawn
    three-signal behaviors, marginalizing over which signal performs the split.
    The composition assumes no special gate for either tested domain.
    """
    R = np.asarray(replies)
    if R.ndim != 2 or R.shape[1] != 8 or not np.isin(R, [0, 1]).all():
        raise ValueError("expected binary intervention replies in 3-bit order")
    R = R.astype(np.int64)
    priors = {}
    for k in (1, 2, 3):
        counts = np.zeros(1 << (1 << k))
        views = 0
        for cols in permutations(range(3), k):
            order = _cube(k) @ (1 << np.array(cols))
            other = sorted(set(range(3)) - set(cols))
            for bg in _cube(len(other)) @ (1 << np.array(other, dtype=int)):
                v = _compress(R[:, order + bg])
                counts += np.bincount(v, minlength=len(counts))
                views += 1
        counts = (counts + counts[::-1]) * (0.5 / views) + 0.5
        priors[k] = counts / counts.sum()
    # Unknown context. Sum over the four possible split directions.
    vals = _cube(16)
    ids = np.arange(16)
    mass = np.zeros(len(vals))
    for bit in [1, 2, 4, 8]:
        lower = ids[(ids & bit) == 0]
        mass += priors[3][_compress(vals[:, lower])] * priors[3][_compress(vals[:, lower + bit])]
    priors[4] = mass / mass.sum()
    return priors


@lru_cache(maxsize=1)
def _prior():
    return fit(practice())


@lru_cache(maxsize=4)
def _domain(k):
    # A behavior must really depend on all its proposed inputs. This keeps
    # each function in exactly one support and prevents counting aliases.
    patterns = _cube(1 << k)
    active = np.ones(len(patterns), dtype=bool)
    for b in range(k):
        active &= np.any(patterns != patterns[:, np.arange(1 << k) ^ (1 << b)], axis=1)
    codes = np.flatnonzero(active)
    return codes.astype(np.uint16), patterns[codes].astype(np.float64)


@lru_cache(maxsize=40)
def _projections(d, k):
    groups = tuple(combinations(range(d), k))
    index = np.asarray(groups)
    keys = np.asarray(1 << np.arange(k))
    return groups, index, keys, (_cube(d)[:, index] @ keys).T


def solve(X, y, stats=None, *, prior=None, learned=True):
    """One executable public-data fit. Model selection minimizes expected
    disagreement on *unobserved* goals, with no access to hidden responses.
    Set learned=False for a uniform prior on each exact-support stratum.
    """
    X, y = np.asarray(X), np.asarray(y)
    if (X.ndim != 2 or not 1 <= X.shape[1] <= 10 or y.shape != (len(X),) or not len(X)
            or not np.isin(X, [0, 1]).all() or not np.isin(y, [0, 1]).all()):
        raise ValueError("binary examples required")
    X = X.astype(np.int64)
    d = X.shape[1]
    if stats is None:
        stats = {}
    if learned and prior is None:
        prior = _prior()
    stats.update(rows=len(y), projections=0, tested=0, compatible=0)
    # Exact constant observations admit a zero-dependency export.
    if np.all(y == y[0]):
        stats.update(compatible=1, selected=[], errors=0)
        return factor([int(y[0])], 0)
    y = y.astype(bool)
    all_predictions = np.zeros(1 << d)
    choices = []
    mass = 0.
    for k in range(1, min(d, 4)+1):
        patterns, bits = _domain(k)
        weights = prior[k][patterns] if learned else np.ones(len(patterns))
        groups, index, keys, full = _projections(d, k)
        weights = weights / (weights.sum() * len(groups))
        code = (X[:, index] @ keys).T
        packed = np.left_shift(np.uint16(1), code.astype(np.uint16))
        pos = np.bitwise_or.reduce(packed[:, y], axis=1)
        neg = np.bitwise_or.reduce(packed[:, ~y], axis=1)
        stats["projections"] += len(groups)
        for g in np.flatnonzero((pos & neg) == 0):
            match = np.flatnonzero((patterns & (pos[g] | neg[g])) == pos[g])
            stats["tested"] += len(patterns)
            if not len(match):
                continue
            stats["compatible"] += len(match)
            w = weights[match]
            mass += w.sum()
            scores = bits[match]
            signed = 2 * np.einsum('i,ij->j', w, scores) - w.sum()
            labels = full[g]
            all_predictions += signed[labels]
            choices.append((groups[g], labels, match))
    if not choices:
        # Outside the exact model. Use the generic minimum-error solver.
        from .cold import solve as fallback
        stats["fallback"] = {}
        return fallback(X, y, stats["fallback"])
    all_predictions[_compress(X)] = 0
    # Resolve numerical ties by generation order at 1e-11 expected utility.
    all_predictions /= mass * len(all_predictions)
    best = None
    for cols, labels, match in choices:
        scores = _domain(len(cols))[1][match]
        cell = np.bincount(labels, weights=all_predictions, minlength=scores.shape[1])
        utility = np.einsum('ij,j->i', scores, cell)
        i = int(np.argmax(utility >= utility.max() - 1e-11))
        val = float(utility[i])
        if best is None or val > best[0] + 1e-11:
            best = (val, cols, scores[i])
    _, cols, bits = best
    stats.update(selected=list(cols), errors=0)
    return rebind(factor(bits.astype(int), len(cols)), cols)
