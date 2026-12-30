"""Pooled bounded Boolean synthesis, independent of host and acquisition state.

The grammar has variables, &, |, ^ and !. Negation is free for the purpose of
counting leaves. Non-constant expressions of up to five leaves are exhaustive,
including repeated variables. Ties use fewer leaves, then smaller support,
then deterministic enumeration order. No persisted data-dependent cache.
"""
from functools import lru_cache
from itertools import combinations
import numpy as np


def _complement(ast):
    return ast[1] if isinstance(ast, tuple) and ast[0] == "!" else ("!", ast)


def _bind(ast, indices):
    if type(ast) is int:
        return indices[ast]
    return (ast[0], *(_bind(child, indices) for child in ast[1:]))


@lru_cache(maxsize=5)
def _catalogue(cap):
    # Canonical polarity is 0 on the all-zero assignment. Up to complement,
    # every nonconstant binary gate on two child values is one of five cases.
    # A function and its complement have the same minimum leaf count.
    levels = [[], []]
    bank = {}
    work = 0
    for j in range(cap):
        v = sum(((x >> j) & 1) << x for x in range(1 << cap))
        levels[1].append(v)
        bank[v] = j
    for n in range(2, cap + 1):
        generated = []
        for left in range(1, n // 2 + 1):
            for a in levels[left]:
                for b in levels[n - left]:
                    if 2 * left == n and a >= b:
                        continue
                    work += 5
                    for mode, v in enumerate((a & b, a | b, a ^ b, a & ~b, b & ~a)):
                        if not v or v in bank:
                            continue
                        i, j = bank[a], bank[b]
                        if mode == 3:
                            j = _complement(j)
                        elif mode == 4:
                            i = _complement(i)
                        bank[v] = ("&|^&&"[mode], i, j)
                        generated.append(v)
        levels.append(generated)

    # Representative of the functions with support exactly 0..k-1.
    # Use semantic support, since syntactic dependence can cancel.
    groups = {}
    low = [(shift, sum(1 << x for x in range(1 << cap) if not x & shift))
           for shift in (1 << j for j in range(cap))]
    for size, level in enumerate(levels):
        for v in level:
            dep = sum(shift for shift, mask in low if (v ^ (v >> shift)) & mask)
            k = dep.bit_length()
            if dep == (1 << k) - 1:
                code = v & ((1 << (1 << k)) - 1)
                tree = bank[v]
                # No unused variables may escape through a cancelled subterm.
                # Set any such extra variable equal to the first live one.
                if k < cap:
                    tree = _bind(tree, tuple(range(k)) + (0,) * (cap - k))
                groups.setdefault((size, k), []).append((code, tree))
    data = {}
    for key in sorted(groups):
        codes, exprs = zip(*groups[key])
        masks = np.array(codes, dtype=np.uint32)
        masks.flags.writeable = False
        data[key] = (masks, exprs)
    return data, work


def _project(X, y, width):
    # Project every support of the given size at once. The two masks' overlap
    # proves that no formula on those columns alone can fit the observations.
    cols = list(combinations(range(X.shape[1]), width))
    code = (X[:, cols] @ (1 << np.arange(width))).T
    bits = np.left_shift(np.uint32(1), code.astype(np.uint32))
    positive = np.bitwise_or.reduce(bits[:, y], axis=1)
    negative = np.bitwise_or.reduce(bits[:, ~y], axis=1)
    return cols, code, positive, negative


def _error_planes(codes, y, k):
    # Contradictory projected rows impose an unavoidable loss. Extra votes
    # for the majority label are integer weights, encoded one bit plane at
    # a time so even repeated observations retain their exact weight.
    count, width = len(codes), 1 << k
    offset = codes + (np.arange(count) * width)[:, None]

    def counts(labels):
        return np.bincount(offset[:, labels].ravel(),
                           minlength=count * width).reshape(count, width)

    pos, neg = counts(y), counts(~y)
    base = np.minimum(pos, neg).sum(axis=1)
    weights = np.abs(pos - neg)
    bits = np.uint32(1) << np.arange(width, dtype=np.uint32)
    planes = [((weights >> j) & 1).astype(np.uint32) @ bits
              for j in range(int(weights.max()).bit_length())]
    return base, (pos > neg).astype(np.uint32) @ bits, planes


def _popcount(x):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    # Compatibility with NumPy 1.x.
    return np.unpackbits(x.view(np.uint8).reshape(-1, 4), axis=1).sum(axis=1)


def solve(X, y, stats=None, *, max_leaves=5):
    """Return one fitted executable AST. stats is an optional empty dictionary.

    'catalogue_build_ops' counts candidate operations on a cache miss, not a
    comparable estimate of wall time. 'tested' counts function classes checked
    after projection in the fit and fallback search, not physical CPU ops.
    """
    X, y = np.asarray(X), np.asarray(y)
    if (X.ndim != 2 or not X.shape[0] or not 1 <= X.shape[1] <= 10
            or y.shape != (len(X),) or not ((X == 0) | (X == 1)).all()
            or not ((y == 0) | (y == 1)).all()
            or type(max_leaves) is not int or not 1 <= max_leaves <= 5):
        raise ValueError("require aligned binary examples, 1..10 inputs, 1..5 leaves")
    X, y = X.astype(np.int64), y.astype(bool)
    d = X.shape[1]
    if stats is None:
        stats = {}
    stats.update(tested=0, projections=0, catalogue_build_ops=0,
                 catalogue_ops=0, fallback=0, rows=len(y))
    # Constants need two occurrences of a variable in this AST.
    best = (len(y) + 1, max_leaves + 1, d + 1)
    answer = None
    if max_leaves >= 2:
        n = int(y.sum())
        best = (min(n, len(y) - n), 2, 0)
        answer = ("^", 0, 0)
        if n * 2 > len(y):
            answer = _complement(answer)
        if not best[0]:
            stats.update(errors=0, leaves=2, support=0)
            return answer

    misses = _catalogue.cache_info().misses
    bank, work = _catalogue(max_leaves)
    stats["catalogue_ops"] = work
    if _catalogue.cache_info().misses != misses:
        stats["catalogue_build_ops"] = work

    projections = {}
    for (size, k), (masks, trees) in bank.items():
        if k > d:
            continue
        if k not in projections:
            projections[k] = _project(X, y, k)
            stats["projections"] += len(projections[k][0])
        cols, _, pos, neg = projections[k]
        for j in np.flatnonzero((pos & neg) == 0):
            observed = masks & (pos[j] | neg[j])
            hits = (observed == pos[j]) | (observed == neg[j])
            stats["tested"] += len(masks)
            if hits.any():
                i = int(hits.argmax())
                ast = _bind(trees[i], cols[j])
                stats.update(errors=0, leaves=size, support=k)
                return ast if observed[i] == pos[j] else _complement(ast)

    # No exact solution. Score by the number of errors on the original rows,
    # preserving conflicting labels and multiplicities rather than censoring.
    stats["fallback"] = 1
    weighted = {}
    for (size, k), (masks, trees) in bank.items():
        if k > d:
            continue
        cols, codes, _, _ = projections[k]
        if k not in weighted:
            weighted[k] = _error_planes(codes, y, k)
        base, majority, planes = weighted[k]
        for j in np.flatnonzero(base <= best[0]):
            if (int(base[j]), size, k) >= best:
                continue
            differing = masks ^ majority[j]
            scores = np.full(len(masks), int(base[j]), dtype=np.int64)
            for level, plane in enumerate(planes):
                if plane[j]:
                    scores += _popcount(differing & plane[j]).astype(np.int64) << level
            stats["tested"] += len(masks)
            costs = np.minimum(scores, len(y) - scores)
            i = int(costs.argmin())
            key = (int(costs[i]), size, k)
            if key < best:
                best = key
                answer = _bind(trees[i], cols[j])
                if scores[i] * 2 > len(y):
                    answer = _complement(answer)
    stats.update(errors=best[0], leaves=best[1], support=best[2])
    return answer
