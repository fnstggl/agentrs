"""Communication metrics (INTERFACE_CONTRACTS_v3 section 8.2): numpy ports of EGG's language analysis.

Provenance: facebookresearch/EGG v0.1.0 ``egg/core/language_analysis.py`` (MIT): ``entropy_dict``, ``calc_entropy``,
``mutual_info``, ``TopographicSimilarity.compute_topsim``, ``gap_mi_first_second`` (``PosDisent.posdis``,
``BosDisent.bosdis``), via the M3 prototype ``docs/research/M3_PROTOTYPES/commetrics.py``. Golden tests
(tests/test_evalx_comm_metrics.py) reproduce EGG's doctest values (topsim 1.0 with Hamming and edit distances; posdis
0.978656 on EGG's torch-seeded sample, also zero-padded; bosdis 1.0 on the Chaabouni et al. example; entropy 1.0).
No scipy dependency: Spearman (average ranks) and Hamming distances are implemented here and checked against scipy
in the tests.

Conventions: entropies in bits, plug-in estimates. A *message* is a tuple of symbols (silence = 0 included); a
*meaning* is a tuple of discrete attributes produced by a registered evaluator-side meaning function (meanings.py).
Every metric that can be inflated by chance comes with a seeded permutation null over the meanings. Messages from
the same world are correlated: pass their world / episode labels (``groups``) so the null permutes at the cluster
level (defect C6-COMM-1(b); ``null_indices``).
"""
from __future__ import annotations

import itertools
import math
from collections import Counter

import numpy as np


# ---------------------------------------------------------------------------------------------- coding helpers
def _key(x):
    return tuple(np.asarray(x).reshape(-1).tolist()) if np.ndim(x) else x


def codes(items) -> np.ndarray:
    """Integer code per item (equal items -> equal codes), for fast counting."""
    keys = [_key(x) for x in items]
    index: dict = {}
    return np.fromiter((index.setdefault(k, len(index)) for k in keys), dtype=np.int64, count=len(keys))


def _h_from_counts(c: np.ndarray) -> float:
    c = c[c > 0].astype(np.float64)
    if c.size == 0:
        return 0.0
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def entropy_codes(c: np.ndarray) -> float:
    return _h_from_counts(np.bincount(np.asarray(c, np.int64)))


def entropy(items) -> float:
    """Plug-in entropy (bits) of the empirical distribution of hashable items (EGG calc_entropy / entropy_dict)."""
    return _h_from_counts(np.array(list(Counter(_key(x) for x in items).values())))


def entropy_dict(freq: dict) -> float:
    """EGG entropy_dict: entropy (bits) of a frequency table."""
    return _h_from_counts(np.array([v for v in freq.values()], dtype=np.float64))


def _mi_codes(a: np.ndarray, b: np.ndarray) -> float:
    nb = int(b.max()) + 1 if b.size else 1
    joint = a * nb + b
    return entropy_codes(a) + entropy_codes(b) - entropy_codes(np.unique(joint, return_inverse=True)[1])


def mutual_info(xs, ys) -> float:
    """I[X; Y] = H[X] + H[Y] - H[X, Y] (bits; EGG mutual_info)."""
    return _mi_codes(codes(xs), codes(ys))


# ---------------------------------------------------------------------------------------------- permutation nulls
NULLS = ("message", "cluster", "shift")


def null_indices(n: int, n_perm: int, seed: int, groups=None, null: str | None = None) -> tuple[list, dict]:
    """Index arrays ``idx`` for a permutation null (the permuted meanings are ``z[idx]``) and a description.

    * ``message``: every item permuted independently. Valid only if (message, meaning) pairs are exchangeable, i.e.
      NOT for messages from the same world / episode, which are correlated (defect C6-COMM-1(b): anti-conservative).
    * ``cluster`` (default when ``groups`` is given): the meaning SEQUENCES are permuted between clusters (worlds):
      cluster c receives the meanings of cluster pi(c), in their order, cycled or truncated to c's length. Within-world
      dependence of both variables is kept, so the null holds its level when worlds are exchangeable. Exact
      enumeration when the number of permutations of the clusters is at most n_perm (the identity is included: the
      smallest attainable p is 1 / C!); otherwise n_perm random cluster permutations.
    * ``shift``: within each cluster the meanings are circularly shifted by a uniform random offset (keeps each
      cluster's marginals and, for stationary series, its autocorrelation; more resolution with few clusters)."""
    null = null or ("message" if groups is None else "cluster")
    if null not in NULLS:
        raise ValueError(f"null must be one of {NULLS}")
    g = np.random.default_rng(seed)
    if null == "message":
        return [g.permutation(n) for _ in range(int(n_perm))], {"null": "message", "exact": False}
    gc = codes(list(groups))
    if len(gc) != n:
        raise ValueError("groups must label every item")
    members = [np.flatnonzero(gc == c) for c in range(int(gc.max()) + 1)]
    C = len(members)
    if null == "shift":
        out = []
        for _ in range(int(n_perm)):
            idx = np.empty(n, np.int64)
            for mem in members:
                idx[mem] = np.roll(mem, int(g.integers(0, len(mem))))
            out.append(idx)
        return out, {"null": "shift", "clusters": C, "exact": False}

    def assemble(perm):
        idx = np.empty(n, np.int64)
        for c, mem in enumerate(members):
            idx[mem] = np.resize(members[perm[c]], len(mem))
        return idx
    total = math.factorial(C)
    if total <= n_perm:
        return ([assemble(p) for p in itertools.permutations(range(C))],
                {"null": "cluster", "clusters": C, "exact": True, "p_min": 1.0 / total})
    return ([assemble(g.permutation(C)) for _ in range(int(n_perm))],
            {"null": "cluster", "clusters": C, "exact": False})


def _p_value(null: np.ndarray, obs: float, info: dict) -> float:
    k = int(np.sum(null >= obs - 1e-12))
    if info.get("exact"):
        return float(k / len(null))                       # the identity permutation is among them
    return float((1 + k) / (1 + len(null)))


def mi_test(messages, meanings, n_perm: int = 1000, seed: int = 0, groups=None, null: str | None = None) -> dict:
    """I(M; Z) with a seeded permutation null: p = (1 + #{null >= observed}) / (1 + n_perm) (exact enumeration: the
    fraction of cluster permutations, identity included); also H(M), H(Z) and I / H(Z) (contract v3 8.2).
    ``groups``: the world / episode of every message. With messages from the same world, pass ``groups`` (the null is
    then cluster-level, C6-COMM-1(b)); without it the null assumes independent messages and says so."""
    m, z = codes(messages), codes(meanings)
    if len(m) != len(z):
        raise ValueError("messages and meanings must pair up")
    obs = _mi_codes(m, z)
    perms, info = null_indices(len(z), n_perm, seed, groups, null)
    nulls = np.array([_mi_codes(m, z[idx]) for idx in perms])
    hz = entropy_codes(z)
    return {"n": int(len(m)), "H_M": entropy_codes(m), "H_Z": hz, "I": obs, "I_over_HZ": obs / hz if hz > 0 else None,
            "null_mean": float(nulls.mean()) if len(nulls) else None,
            "null_p99": float(np.percentile(nulls, 99)) if len(nulls) else None,
            "p": _p_value(nulls, obs, info) if len(nulls) else None, "n_perm": int(len(nulls)), "seed": int(seed),
            **info}


# ---------------------------------------------------------------------------------------------- distances
def levenshtein(a, b) -> int:
    a, b = list(a), list(b)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def pairwise_hamming(X) -> np.ndarray:
    """Condensed pairwise Hamming distances (fraction of differing positions), scipy ``pdist(X, 'hamming')``."""
    X = np.asarray(X)
    n = len(X)
    iu = np.triu_indices(n, 1)
    return (X[:, None, :] != X[None, :, :]).mean(axis=2)[iu]


def message_distances(messages, kind: str = "edit") -> np.ndarray:
    """Condensed pairwise message distances: "edit" = Levenshtein / mean length of the pair (EGG's topsim distance),
    "hamming" = fraction of differing positions (equal lengths)."""
    if kind == "hamming":
        return pairwise_hamming(np.asarray([list(m) for m in messages]))
    if kind != "edit":
        raise ValueError(kind)
    msgs = [tuple(np.asarray(m).reshape(-1).tolist()) for m in messages]
    cache: dict = {}
    n = len(msgs)
    out = np.empty(n * (n - 1) // 2)
    k = 0
    for i in range(n):
        for j in range(i + 1, n):
            key = (msgs[i], msgs[j]) if msgs[i] <= msgs[j] else (msgs[j], msgs[i])
            d = cache.get(key)
            if d is None:
                la, lb = len(key[0]), len(key[1])
                d = levenshtein(*key) / ((la + lb) / 2) if la + lb else 0.0
                cache[key] = d
            out[k] = d
            k += 1
    return out


def _rank_average(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ranks = np.empty(len(x), np.float64)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def spearman(a, b) -> float:
    """Spearman rank correlation with average ranks for ties (scipy.stats.spearmanr); nan if a side is constant."""
    ra, rb = _rank_average(np.asarray(a, float)), _rank_average(np.asarray(b, float))
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra * ra).sum() * (rb * rb).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def topsim(meanings, messages, meaning_dist: str = "hamming", message_dist: str = "edit",
           message_d: np.ndarray | None = None) -> float:
    """EGG TopographicSimilarity.compute_topsim: Spearman rho between pairwise meaning distances and message
    distances (precomputed message distances may be passed as ``message_d``)."""
    Z = np.asarray([list(np.asarray(z).reshape(-1)) for z in meanings])
    if meaning_dist == "hamming":
        md = pairwise_hamming(Z)
    else:
        raise ValueError("meaning_dist must be 'hamming'")
    sd = message_distances(messages, message_dist) if message_d is None else message_d
    return spearman(md, sd)


def topsim_test(meanings, messages, n_max: int = 600, n_perm: int = 200, seed: int = 0, groups=None,
                null: str | None = None) -> dict:
    """topsim on a seeded subsample of at most n_max emissions (kept in their original order) with a null from
    permuted meanings; ``groups`` / ``null`` as in ``mi_test`` (cluster-level when groups are given)."""
    Z = [np.asarray(z).reshape(-1) for z in meanings]
    M = [tuple(np.asarray(m).reshape(-1).tolist()) for m in messages]
    g = np.random.default_rng(seed)
    idx = np.sort(g.choice(len(Z), n_max, replace=False)) if len(Z) > n_max else np.arange(len(Z))
    Zs = np.asarray([Z[i] for i in idx])
    Ms = [M[i] for i in idx]
    if len({tuple(z) for z in Zs.tolist()}) < 2 or len(set(Ms)) < 2:
        return {"n": int(len(idx)), "topsim": None, "reason": "constant meanings or messages"}
    sd = message_distances(Ms)
    obs = topsim(Zs, Ms, message_d=sd)
    gs = None if groups is None else [list(groups)[i] for i in idx]
    perms, info = null_indices(len(Zs), n_perm, seed + 1, gs, null)
    nulls = np.array([topsim(Zs[p], Ms, message_d=sd) for p in perms])
    return {"n": int(len(idx)), "topsim": obs, "null_mean": float(np.nanmean(nulls)),
            "null_max": float(np.nanmax(nulls)), "p": _p_value(nulls, obs, info), "n_perm": int(len(nulls)),
            "seed": int(seed), **info}


# ---------------------------------------------------------------------------------------------- disentanglement
def gap_mi_first_second(attributes, representations) -> float:
    """EGG gap_mi_first_second: mean over non-constant representation positions j of (MI_1 - MI_2) / H(r_j), where
    MI_1 >= MI_2 are the two largest MI(attribute_i; r_j). Needs >= 2 attributes."""
    A = np.asarray(attributes)
    R = np.asarray(representations)
    if A.ndim != 2 or A.shape[1] < 2:
        raise ValueError("gap_mi_first_second needs >= 2 attributes")
    acodes = [codes(A[:, i]) for i in range(A.shape[1])]
    gaps = []
    for j in range(R.shape[1]):
        rj = codes(R[:, j])
        h = entropy_codes(rj)
        if h > 0:
            mis = sorted((_mi_codes(a, rj) for a in acodes), reverse=True)
            gaps.append((mis[0] - mis[1]) / h)
    return float(np.mean(gaps)) if gaps else float("nan")


def posdis(attributes, messages) -> float:
    """Positional disentanglement (EGG PosDisent.posdis)."""
    return gap_mi_first_second(attributes, messages)


def bosdis(attributes, messages, vocab_size: int) -> float:
    """Bag-of-symbols disentanglement (EGG BosDisent.bosdis): symbol-count histograms, symbol 0 ignored."""
    M = np.asarray(messages)
    hist = np.stack([(M == v).sum(-1) for v in range(int(vocab_size))], axis=1)[:, 1:]
    return gap_mi_first_second(attributes, hist)


def disentanglement_test(attributes, messages, vocab_size: int, seed: int = 0) -> dict:
    """posdis and bosdis with the always-reported permuted-meaning control (contract v3 8.2)."""
    A = np.asarray(attributes)
    M = np.asarray(messages)
    if A.ndim != 2 or A.shape[1] < 2:
        return {"posdis": None, "bosdis": None, "reason": "fewer than 2 attributes"}
    Ap = A[np.random.default_rng(seed).permutation(len(A))]
    return {"posdis": posdis(A, M), "bosdis": bosdis(A, M, vocab_size), "posdis_permuted": posdis(Ap, M),
            "bosdis_permuted": bosdis(Ap, M, vocab_size), "seed": int(seed)}


# ---------------------------------------------------------------------------------------------- message units
def message_units(utter_log, window: int = 1, senders=None):
    """Emissions from a log ``utter_log[T, A, B]`` (0 = silence): at every tick t where sender i sent any non-silent
    symbol, the unit is ``flatten(utter_log[t - window + 1 .. t, i])`` (ticks before 0 count as silence).
    Returns (units: list of tuples, index: list of (t, i))."""
    U = np.asarray(utter_log)
    T, A = U.shape[0], U.shape[1]
    units, index = [], []
    for t in range(T):
        for i in (range(A) if senders is None else senders):
            if np.any(U[t, i] > 0):
                lo = t - window + 1
                frames = [U[s, i] if s >= 0 else np.zeros_like(U[t, i]) for s in range(lo, t + 1)]
                units.append(tuple(np.concatenate(frames).tolist()))
                index.append((t, i))
    return units, index


def comm_report(messages, meanings, vocab_size: int, n_perm_mi: int = 1000, n_perm_topsim: int = 200,
                n_max: int = 600, seed: int = 0, groups=None, null: str | None = None) -> dict:
    """All 8.2 code metrics for one (messages, meanings) pairing (speaker-side or listener-side); ``groups`` (world /
    episode of each message) makes the nulls cluster-level (C6-COMM-1(b))."""
    Z = [tuple(np.asarray(z).reshape(-1).tolist()) for z in meanings]
    M = [tuple(np.asarray(m).reshape(-1).tolist()) for m in messages]
    out = {"mi": mi_test(M, Z, n_perm_mi, seed, groups, null),
           "topsim": topsim_test(Z, M, n_max, n_perm_topsim, seed + 1, groups, null)}
    if Z and len(Z[0]) >= 2 and len({len(m) for m in M}) == 1:
        out["disentanglement"] = disentanglement_test(np.asarray(Z), np.asarray(M), vocab_size, seed + 2)
    return out


__all__ = ["entropy", "entropy_dict", "entropy_codes", "codes", "mutual_info", "mi_test", "null_indices", "NULLS",
           "levenshtein", "pairwise_hamming", "message_distances", "spearman", "topsim", "topsim_test",
           "gap_mi_first_second", "posdis", "bosdis", "disentanglement_test", "message_units", "comm_report"]
