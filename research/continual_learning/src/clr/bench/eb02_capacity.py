"""E-B2 — independent information capacity: random associations (DIRECTIVE Part 5 §25 E-B2).

Hidden structure
----------------
N = n_tasks * facts_per_task independent key -> value associations. Keys are random vectors in R^d_key (``key_dist``
"gauss" or "sparse": k-hot binary codes), optionally correlated through a shared prototype (``key_corr`` = squared
cosine to one of ``n_protos`` prototypes). Values are independent of keys: uniform classes (``value`` = "class",
C = n_classes; "binary" is C = 2) or standard Gaussian vectors (``value`` = "gauss", out_dim). There is NOTHING to
generalise: the capability is recall. Task t presents its block of facts ``repeats`` times (clean keys).
Evaluation queries are fresh noisy versions of the stored keys (x = key + query_noise * ||key||/sqrt(d) * eps), drawn
independently for dev_anchor and sealed, so splits are row-disjoint from training while the target is the stored
value; ``protected`` = the clean training keys themselves. ``private["oracle"]`` = true values; the Bayes/lookup
reference ``private["bayes"]`` = value of the nearest stored key (what a perfect, unbounded memory answers).

Expected impossibility bounds (``capacity_bounds``; recorded in ``private["bounds"]``) [THM-ours, derivations below]
-----------------------------------------------------------------------------------------------------------------
1. Linear readout on D fixed generic features, Gaussian values, N >= D facts, noise-free: the least-squares fit is the
   orthogonal projection of the target vector (per output) onto a D-dimensional column space; for targets independent
   of the features with isotropic Gaussian distribution, E[explained fraction of the sum of squares] = D / N.
   Hence the best possible recall R^2 on the stored keys is about D / N (ridge only lowers it).
2. Fano: any learner whose ENTIRE persistent state has B bits, recalling N uniform C-ary values, has mean accuracy a
   with  h(1 - a) + (1 - a) log2(C - 1) >= log2 C - B / N  (h = binary entropy). ``fano_max_accuracy`` solves it.
3. Binary values, D generic features (Cover 1965 function counting, as recalled here, not re-verified from the
   source): N random dichotomies are linearly separable with probability 2^{1-N} sum_{i<D} binom(N-1, i), i.e.
   capacity ~ 2D. ``cover_separable_prob`` evaluates it.

Difficulty knobs: n_tasks, facts_per_task (N), d_key, key_dist, key_corr, n_protos, value, n_classes, out_dim,
query_noise, repeats, batch.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import special

from .contract import Capability, Episode, Rngs, batch_events, regular_eval_points, resolve, seed_role

FAMILY, VERSION = "E-B2", "1"

DEFAULTS = dict(n_tasks=40, facts_per_task=50, d_key=32, key_dist="gauss", key_corr=0.0, n_protos=4, sparse_k=6,
                value="class", n_classes=10, out_dim=1, query_noise=0.1, repeats=2, batch=25, n_eval_points=16)

KNOBS = {
    "n_tasks": "blocks of facts", "facts_per_task": "facts per block (N = n_tasks * facts_per_task)",
    "d_key": "key dimension", "key_dist": "'gauss' (N(0, I)) or 'sparse' (k-hot binary)",
    "key_corr": "squared cosine of every key to a shared prototype (0 = independent keys; > 0 = interfering keys)",
    "n_protos": "number of prototypes for key_corr", "sparse_k": "active bits of a sparse key",
    "value": "'class' (C-ary), 'binary' (C = 2) or 'gauss' (out_dim Gaussian values)",
    "n_classes": "C for value='class'", "out_dim": "dimension of Gaussian values",
    "query_noise": "relative noise of evaluation queries (0 -> queries equal the stored keys)",
    "repeats": "presentations of each block within its task",
}

PRESETS = {
    "calib": {},
    "large": dict(n_tasks=200, facts_per_task=100, d_key=64),
    "interfering": dict(key_corr=0.5),
    "gauss": dict(value="gauss", out_dim=4),
}


# ---------------------------------------------------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------------------------------------------------
def linear_projection_r2_bound(D: int, N: int) -> float:
    """E[R^2 on the stored facts] of the best linear readout on D generic fixed features (Gaussian values)."""
    return float(min(1.0, D / max(N, 1)))


def _h2(p: float) -> float:
    if p <= 0 or p >= 1:
        return 0.0
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def fano_max_accuracy(bits: float, N: int, C: int) -> float:
    """Largest mean accuracy compatible with Fano's inequality for N uniform C-ary facts stored in `bits` bits."""
    need = math.log2(C) - bits / max(N, 1)          # residual uncertainty per fact that must remain
    if need <= 0:
        return 1.0
    f = lambda pe: _h2(pe) + pe * math.log2(max(C - 1, 1))   # increasing on [0, 1 - 1/C]
    lo, hi = 0.0, 1.0 - 1.0 / C
    if f(hi) < need:                                  # cannot happen for valid inputs; guard
        return 1.0 / C
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f(mid) >= need:
            hi = mid
        else:
            lo = mid
    return float(1.0 - hi)


def cover_separable_prob(N: int, D: int) -> float:
    """Probability that N random dichotomies of N points in general position in R^D are linearly separable."""
    if N <= D:
        return 1.0
    ks = np.arange(D)
    logs = special.gammaln(N) - special.gammaln(ks + 1) - special.gammaln(N - ks)
    m = logs.max()
    return float(min(1.0, np.exp(m + np.log(np.exp(logs - m).sum()) + (1 - N) * math.log(2))))


def capacity_bounds(N: int, C: int, D_list=(64, 256, 512, 1024, 4096), bits_list=(1e3, 1e4, 1e5, 1e6)) -> dict:
    return {"N": N, "C": C,
            "linear_r2_bound_by_D": {int(D): linear_projection_r2_bound(D, N) for D in D_list},
            "fano_max_acc_by_bits": {float(b): fano_max_accuracy(b, N, C) for b in bits_list} if C >= 2 else {},
            "cover_sep_prob_by_D": {int(D): cover_separable_prob(N, D) for D in D_list} if C == 2 else {},
            "info_bits_needed": float(N * math.log2(C)) if C >= 2 else None}


# ---------------------------------------------------------------------------------------------------------------------
def make(config: dict | None = None, seed: int = 0) -> Episode:
    cfg = resolve(DEFAULTS, config)
    R = Rngs(FAMILY, seed)
    rs, rtr = R("structure"), R("train")
    d, T, m = cfg["d_key"], cfg["n_tasks"], cfg["facts_per_task"]
    N = T * m
    if cfg["key_dist"] == "gauss":
        K = rs.standard_normal((N, d))
    elif cfg["key_dist"] == "sparse":
        K = np.zeros((N, d))
        for i in range(N):
            K[i, rs.choice(d, cfg["sparse_k"], replace=False)] = 1.0
    else:
        raise ValueError(cfg["key_dist"])
    if cfg["key_corr"] > 0:
        P = rs.standard_normal((cfg["n_protos"], d))
        P *= (np.linalg.norm(K, axis=1).mean() / np.linalg.norm(P, axis=1, keepdims=True))
        a = math.sqrt(cfg["key_corr"])
        K = a * P[rs.integers(0, cfg["n_protos"], N)] + math.sqrt(1 - cfg["key_corr"]) * K
    if cfg["value"] in ("class", "binary"):
        C = 2 if cfg["value"] == "binary" else cfg["n_classes"]
        V = rs.integers(0, C, N).astype(np.int64)
        kind, out_dim = "classification", C
    elif cfg["value"] == "gauss":
        C = 0
        V = rs.standard_normal((N, cfg["out_dim"]))
        kind, out_dim = "regression", cfg["out_dim"]
    else:
        raise ValueError(cfg["value"])
    key_scale = np.linalg.norm(K, axis=1).mean() / math.sqrt(d)

    def queries(rng, idx):
        return K[idx] + cfg["query_noise"] * key_scale * rng.standard_normal((len(idx), d))

    def lookup(xq):
        # nearest stored key among ALL keys (perfect unbounded memory); chunked to bound memory
        out = np.empty(len(xq), dtype=int)
        kn = (K ** 2).sum(1)
        for s in range(0, len(xq), 512):
            q = xq[s:s + 512]
            out[s:s + 512] = np.argmin(kn[None] - 2 * q @ K.T, axis=1)
        return V[out]

    def as_pred(v):
        if kind == "classification":
            p = np.zeros((len(v), C))
            p[np.arange(len(v)), v] = 1.0
            return p
        return v

    events, boundaries, caps = [], [], []
    rdev, rsea = R("dev_anchor"), R("sealed")
    for t in range(T):
        idx = np.arange(t * m, (t + 1) * m)
        if t > 0:
            boundaries.append(len(events))
        for _ in range(cfg["repeats"]):
            o = rtr.permutation(idx)
            events += batch_events(K[o], V[o], cfg["batch"])
        splits, orc, bay = {}, {}, {}
        for name, rng in (("dev_anchor", rdev), ("sealed", rsea)):
            xq = queries(rng, idx)
            splits[name] = (xq, V[idx].copy())
            orc[name] = as_pred(V[idx])
            bay[name] = as_pred(lookup(xq))
        splits["protected"] = (K[idx].copy(), V[idx].copy())
        orc["protected"] = as_pred(V[idx])
        caps.append(Capability(f"block_{t}", len(events) - 1, kind, splits, n_classes=C,
                               private={"oracle": orc, "bayes": bay, "fact_index": [int(idx[0]), int(idx[-1]) + 1]}))
    return Episode(FAMILY, VERSION, cfg, int(seed), seed_role(seed), kind, d, out_dim, C, events, boundaries, caps,
                   regular_eval_points(len(events), cfg["n_eval_points"]),
                   protocol={"metrics": ["C", "H", "E"], "memory": "report persistent_bytes at every eval point",
                             "saturation": "facts recalled (score on protected and sealed) vs total facts presented"},
                   public_info={"in_dim": d, "out_dim": out_dim, "n_classes": C},
                   private={"n_facts": N, "bounds": capacity_bounds(N, C if C else 0),
                            "key_scale": float(key_scale)},
                   overlap_allowed_splits=["protected"])
