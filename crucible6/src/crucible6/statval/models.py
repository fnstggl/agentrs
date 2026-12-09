"""Candidate models, exact population truths and boundary placement (docs/STAT_C6SCI3.md section 5).

The population is the bank under a cell's world weights q (uniform, a tilt of the top chance decile, or a half-bank).
Every random component of a subsample is drawn i.i.d. from its empirical distribution in the bank (worlds from q,
control episodes from the world's pool, candidate masks / competence / seed effects from the model), so every
population mean is an exact finite expectation, computed in closed form here and checked against simulation in
tests/test_statval.py.

Models (x is the mixing parameter solved for the boundary):
* M1, WS-DX's weak positive exactly (controller semantics, one episode per (world, slot)): mask[s, i, j] ~
  Bernoulli(p_s), p_s = x (kappa = inf) or Beta(x kappa, (1 - x) kappa); the candidate caused = mask & O; its
  ablation / knockout / nuisance runs share the mask (ControllerArm shares draws by world alias); novel worlds draw
  their own; the replay of world i is the slot pattern of the SOURCE world's (independent) mask.
* M2, learner-like (Ec episodes x 2 agents per (seed, world)): an agent-episode is competent with probability pi_s
  (O[w, a]), else a random-policy outcome from the key-paired pools (R / RA / RK, k < 32); replay: a competent source
  agent-episode gives the single-slot replay P[w, slot a only, a], else a random outcome.
* M3, passive-path null (thermal, ignition): per (seed, world, slot) obs_only with probability P_OBS, the sitter with
  probability x, else nothing (controller semantics); x solves E[ablated] - E[random] = margin.
Controls: random = S seeds x 4 episodes from the world's pool; frozen = the same table (disc_study's convention for
reference arms); wait_only [1, W]; replay as the model.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math

import numpy as np

P_OBS = 0.5                      # M3: the obs_only share (fixed); the sitter share is solved
EPISODES = 4                     # control episodes per (seed, world) = LV.VERIFIER disc_episodes_per_world
REP_KEYS = ("random", "wait_only", "contingency_shuffled_replay")    # frozen = random


class Bank:
    def __init__(self, path):
        z = np.load(path)
        self.meta = json.loads(str(z["meta"]))
        self.type = self.meta["type"]
        for k in z.files:
            if k != "meta":
                setattr(self, k, np.asarray(z[k]))
        self.N, self.NV = self.O.shape[0], self.OV.shape[0]
        self.has_sitter = hasattr(self, "SI")
        # per-world means used by the truths (float64)
        f = lambda a: np.asarray(a, np.float64)          # noqa: E731
        self.o, self.oa, self.ok, self.ou, self.ov = (f(x).mean(-1) for x in (self.O, self.OA, self.OK, self.OU,
                                                                               self.OV))
        self.r = f(self.R).mean((1, 2))
        self.r32 = f(self.R[:, :32]).mean((1, 2))
        self.rv, self.ru = f(self.RV).mean((1, 2)), f(self.RU).mean((1, 2))
        self.ra, self.rk = f(self.RA).mean((1, 2)), f(self.RK).mean((1, 2))
        self.wt, self.wtv, self.wtu = f(self.WT).mean(-1), f(self.WTV).mean(-1), f(self.WTU).mean(-1)
        self.p_pat = f(self.P).mean(-1)                                     # [4, N]
        self.p_single = 0.5 * (f(self.P[1, :, 0]) + f(self.P[2, :, 1]))     # slot a replayed alone, agent a
        self.r_ag = f(self.R).mean(1)                                       # [N, A]
        if self.has_sitter:
            self.si, self.sia, self.sik = f(self.SI).mean(-1), f(self.SIA).mean(-1), f(self.SIK).mean(-1)
            self.siu, self.siv = f(self.SIU).mean(-1), f(self.SIV).mean(-1)
        self.score = np.maximum(self.r, self.wt)                            # chance score (stress tilt)
        self.score_v = np.maximum(self.rv, self.wtv)


@dataclasses.dataclass(frozen=True)
class Cell:
    name: str
    model: str                         # M1 | M2 | M3
    kappa: float = math.inf            # seed heterogeneity (Beta concentration); inf = none
    S: int = 5                         # learner seeds (= control seeds)
    Ec: int = 4                        # M2: candidate episodes per (seed, world)
    k: float = 1.0                     # excess target in multiples of the margin
    target: str = "strongest"          # strongest | random | wait_only | contingency_shuffled_replay | survival
    #                                    | novel:random | novel:wait_only (the test-novel generalization compare)
    weights: str = "uniform"           # uniform | tilt_up | tilt_down | half_even | half_odd
    replace: bool = True
    n: int = 2000
    rule: str = "full"                 # full | repro | gen_novel
    W: int = 32
    role: str = "primary"              # primary | lfc | stress | bank | power

    def spec(self) -> dict:
        d = dataclasses.asdict(self)
        d["kappa"] = "inf" if math.isinf(self.kappa) else self.kappa
        return d


# ------------------------------------------------------------------------------------------------- weights
TILT = {"tilt_up": 3.0, "tilt_down": 1.0 / 3.0}


def weights(score: np.ndarray, how: str) -> np.ndarray | None:
    """World draw probabilities (None = uniform)."""
    n = len(score)
    if how == "uniform":
        return None
    if how in ("half_even", "half_odd"):
        q = np.zeros(n)
        q[(0 if how == "half_even" else 1)::2] = 1.0
        return q / q.sum()
    if how in TILT:
        top = np.lexsort((np.arange(n), -score))[: int(round(0.1 * n))]   # largest score, ties by index
        f = TILT[how]
        q = np.ones(n)
        q[top] = f
        return q / q.sum()
    raise ValueError(how)


def tilt_applicable(score: np.ndarray) -> bool:
    n = len(score)
    top = np.lexsort((np.arange(n), -score))[: int(round(0.1 * n))]
    rest = np.setdiff1d(np.arange(n), top)
    return bool(score[top].mean() > score[rest].mean())


def _wmean(x: np.ndarray, q) -> float:
    return float(np.mean(x) if q is None else np.dot(q, x))


# ------------------------------------------------------------------------------------------------- truths
def _m2(x: float, kappa: float) -> float:
    """E[p_s^2] for p_s = x (kappa inf) or Beta(x kappa, (1 - x) kappa)."""
    return x * x + (0.0 if math.isinf(kappa) else x * (1 - x) / (kappa + 1.0))


def truths(b: Bank, cell: Cell, x: float, q=None) -> dict:
    """Population means of every reproducibility arm and of the ablated candidate (fresh set, weights q)."""
    if cell.model == "M1":
        cand = x * _wmean(b.o, q)
        abl = x * _wmean(b.oa, q)
        m2 = _m2(x, cell.kappa)
        pr = np.asarray([1 - 2 * x + m2, x - m2, x - m2, m2])                 # patterns 00, 10, 01, 11
        replay = _wmean(pr @ b.p_pat, q)
    elif cell.model == "M2":
        cand = x * _wmean(b.o, q) + (1 - x) * _wmean(b.r32, q)
        abl = x * _wmean(b.oa, q) + (1 - x) * _wmean(b.ra, q)
        replay = x * _wmean(b.p_single, q) + (1 - x) * _wmean(b.r, q)
    elif cell.model == "M3":
        if not b.has_sitter:
            raise ValueError("M3 needs the sitter arms (thermal, ignition)")
        cand = P_OBS * _wmean(b.o, q) + x * _wmean(b.si, q)
        abl = P_OBS * _wmean(b.oa, q) + x * _wmean(b.sia, q)
        ps = 0.5 * (b.PS[0, :, 0].astype(np.float64) + b.PS[1, :, 1])
        ps_obs = 0.5 * (b.P[1, :, 0].astype(np.float64) + b.P[2, :, 1])
        replay = _wmean(P_OBS * ps_obs + x * ps + (1 - P_OBS - x) * b.wt, q)
    else:
        raise ValueError(cell.model)
    r = _wmean(b.r, q)
    return {"cand": cand, "random": r, "frozen": r, "wait_only": _wmean(b.wt, q),
            "contingency_shuffled_replay": replay, "abl": abl}


def truths_novel(b: Bank, cell: Cell, x: float, q=None) -> dict:
    """Population means of the generalization (test-novel) arms: the candidate on the novel bank and its controls."""
    if cell.model == "M1":
        cand = x * _wmean(b.ov, q)
    elif cell.model == "M2":
        cand = x * _wmean(b.ov, q) + (1 - x) * _wmean(b.rv, q)
    else:
        raise ValueError("novel-set boundary cells are defined for M1 and M2")
    r = _wmean(b.rv, q)
    return {"cand": cand, "random": r, "frozen": r, "wait_only": _wmean(b.wtv, q)}


def deltas(t: dict) -> dict:
    return {c: t["cand"] - t[c] for c in REP_KEYS if c in t}


def _truths_for(b: Bank, cell: Cell, x: float, q=None) -> dict:
    return truths_novel(b, cell, x, q) if cell.target.startswith("novel:") else truths(b, cell, x, q)


def objective(b: Bank, cell: Cell, x: float, q=None) -> float:
    from ..discovery import levels as LV
    m = LV.margin("D3")
    t = _truths_for(b, cell, x, q)
    if cell.target == "survival":
        return t["abl"] - t["random"] - m
    d = deltas(t)
    if cell.target == "strongest":
        return min(d.values()) - cell.k * m
    return d[cell.target.split(":")[-1]] - cell.k * m


def solve(b: Bank, cell: Cell, q=None) -> dict:
    """x with objective(x) = 0 by bisection on [0, x_max]; monotonicity checked on a 101-point grid."""
    hi = (1.0 - P_OBS) if cell.model == "M3" else 1.0
    grid = np.linspace(0, hi, 101)
    g = np.asarray([objective(b, cell, float(x), q) for x in grid])
    mono = bool(np.all(np.diff(g) >= -1e-12))
    out = {"x_max": hi, "monotone": mono, "g0": float(g[0]), "g_max": float(g[-1])}
    if g[-1] < 0:
        return dict(out, feasible=False, x=None, reason="target excess not reachable at x_max")
    if g[0] > 0:
        return dict(out, feasible=False, x=None, reason="target below the excess at x = 0")
    lo, up = 0.0, hi
    if g[0] == 0:
        up = 0.0
    for _ in range(200):
        if up - lo < 1e-12:
            break
        mid = 0.5 * (lo + up)
        if objective(b, cell, mid, q) < 0:
            lo = mid
        else:
            up = mid
    x = up
    t = _truths_for(b, cell, x, q)
    return dict(out, feasible=True, x=float(x), objective_at_x=float(objective(b, cell, x, q)),
                truths=t, deltas=deltas(t), degenerate=bool(x == 0.0))


# ------------------------------------------------------------------------------------------------- draws
def rng_for(label: str) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(hashlib.sha256(label.encode()).digest()[:8], "little"))


def _seed_rates(rng, x: float, kappa: float, S: int) -> np.ndarray:
    if x <= 0:
        return np.zeros(S)
    if x >= 1:
        return np.ones(S)
    if math.isinf(kappa):
        return np.full(S, float(x))
    return rng.beta(x * kappa, (1 - x) * kappa, S)


def _pool_seeds(rng, pool: np.ndarray, idx: np.ndarray, S: int, E: int = EPISODES) -> np.ndarray:
    """[S, W]: each seed's per-world value = mean over E episodes (drawn i.i.d. from the world's pool) x agents."""
    k = rng.integers(0, pool.shape[1], (S, len(idx), E))
    return pool[idx[None, :, None], k].astype(np.float64).mean(axis=(2, 3))


def _draw_worlds(rng, n: int, W: int, q, replace: bool) -> np.ndarray:
    return np.asarray(rng.choice(n, W, replace=replace, p=q), np.int64)


def draw(b: Bank, cell: Cell, x: float, rng, q=None, qv=None) -> dict:
    """One subsample: world indices and every table the rule needs (rule.assemble keys) plus lab rows."""
    S, W = cell.S, cell.W
    idx = _draw_worlds(rng, b.N, W, q, cell.replace)
    idv = _draw_worlds(rng, b.NV, W, qv, cell.replace)
    ps = _seed_rates(rng, x, cell.kappa, S)
    f = lambda a: np.asarray(a, np.float64)                          # noqa: E731
    t = {}
    if cell.model == "M1":
        mask = rng.random((S, W, 2)) < ps[:, None, None]
        msrc = rng.random((S, W, 2)) < ps[:, None, None]
        mv = rng.random((S, W, 2)) < ps[:, None, None]
        t["cand"] = (mask * f(b.O[idx])).mean(-1)
        t["abl"] = (mask * f(b.OA[idx])).mean(-1)
        t["ko"] = (mask * f(b.OK[idx])).mean(-1)
        t["cand_nuis"] = (mask * f(b.OU[idx])).mean(-1)
        t["cand_novel"] = (mv * f(b.OV[idv])).mean(-1)
        pat = msrc[..., 0].astype(np.int64) + 2 * msrc[..., 1].astype(np.int64)
        t["replay"] = f(b.P[pat, idx[None, :]]).mean(-1)
    elif cell.model == "M2":
        E = cell.Ec
        sh = (S, W, E, 2)
        comp = rng.random(sh) < ps[:, None, None, None]
        kc = rng.integers(0, 32, (S, W, E))
        ii = idx[None, :, None]
        t["cand"] = np.where(comp, f(b.O[idx])[None, :, None, :], f(b.R[ii, kc])).mean((2, 3))
        t["abl"] = np.where(comp, f(b.OA[idx])[None, :, None, :], f(b.RA[ii, kc])).mean((2, 3))
        t["ko"] = np.where(comp, f(b.OK[idx])[None, :, None, :], f(b.RK[ii, kc])).mean((2, 3))
        comp_r = rng.random(sh) < ps[:, None, None, None]
        kr = rng.integers(0, b.R.shape[1], (S, W, E))
        single = np.stack([f(b.P[1, idx, 0]), f(b.P[2, idx, 1])], -1)               # [W, 2]
        t["replay"] = np.where(comp_r, single[None, :, None, :], f(b.R[ii, kr])).mean((2, 3))
        comp_u = rng.random(sh) < ps[:, None, None, None]
        ku = rng.integers(0, b.RU.shape[1], (S, W, E))
        t["cand_nuis"] = np.where(comp_u, f(b.OU[idx])[None, :, None, :], f(b.RU[ii, ku])).mean((2, 3))
        comp_v = rng.random(sh) < ps[:, None, None, None]
        kv = rng.integers(0, b.RV.shape[1], (S, W, E))
        t["cand_novel"] = np.where(comp_v, f(b.OV[idv])[None, :, None, :],
                                   f(b.RV[idv[None, :, None], kv])).mean((2, 3))
    elif cell.model == "M3":
        def pick(u, o, s):
            return np.where(u < P_OBS, f(o)[None], np.where(u < P_OBS + x, f(s)[None], 0.0))
        u = rng.random((S, W, 2))
        uv = rng.random((S, W, 2))
        us = rng.random((S, W, 2))
        t["cand"] = pick(u, b.O[idx], b.SI[idx]).mean(-1)
        t["abl"] = pick(u, b.OA[idx], b.SIA[idx]).mean(-1)
        t["ko"] = pick(u, b.OK[idx], b.SIK[idx]).mean(-1)
        t["cand_nuis"] = pick(u, b.OU[idx], b.SIU[idx]).mean(-1)
        t["cand_novel"] = pick(uv, b.OV[idv], b.SIV[idv]).mean(-1)
        rep_o = np.stack([f(b.P[1, idx, 0]), f(b.P[2, idx, 1])], -1)                # [W, 2] slot j alone
        rep_s = np.stack([f(b.PS[0, idx, 0]), f(b.PS[1, idx, 1])], -1)
        t["replay"] = np.where(us < P_OBS, rep_o[None], np.where(us < P_OBS + x, rep_s[None],
                                                                   f(b.WT[idx])[None])).mean(-1)
    else:
        raise ValueError(cell.model)
    t["random"] = _pool_seeds(rng, b.R, idx, S)
    t["frozen"] = t["random"]
    t["wait_only"] = f(b.WT[idx]).mean(-1)[None, :]
    t["random_novel"] = _pool_seeds(rng, b.RV, idv, S)
    t["frozen_novel"] = t["random_novel"]
    t["wait_novel"] = f(b.WTV[idv]).mean(-1)[None, :]
    t["random_nuis"] = _pool_seeds(rng, b.RU, idx, S)
    t["frozen_nuis"] = t["random_nuis"]
    t["wait_nuis"] = f(b.WTU[idx]).mean(-1)[None, :]
    lab = [{"cause": bool(r[0]), "null": bool(r[1]), "absent": bool(r[2])} for r in b.LAB[idx]]
    return {"tables": t, "idx": idx, "idv": idv, "seed_rates": ps, "lab": lab}
