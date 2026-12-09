"""Round 2 evaluation (docs/STAT_C6SCI3_A2.md sections 5-8): DISC_D3 v3 on the Family A v2 banks. A NEW code path:
round 1's evaluate / report / rule are imported, never changed.

    python -m crucible6.statval.a2_eval evaluate --out DIR --v3-sha SHA [--types ...] [--cells ...] [--tiers 1 2]
    python -m crucible6.statval.a2_eval evaluate --out DIR --v3-sha SHA --ext type/cell ...   (R3 extensions only)
    python -m crucible6.statval.a2_eval dependence --out DIR --v3-sha SHA
    python -m crucible6.statval.a2_eval report --out DIR [--evidence DIR]

* Cells (section 6): design A (W 64, S 5; M1 / M2, E 4 or 1) and C (W 32, S 3), the LFC cells, the stress and
  half-bank cells, and the vanish cells V on the passive_set worlds (mixing, catalysis).
* Every full-rule record carries P_claim, the largest p_one_sided over the gating compare() tests (section 8), and
  every compare p-value. The multiplicity pools (A4 and C4 at k 1, 2, 4) compute every check for every subsample.
* `multiplicity`: family-wise error and power of the base, Holm and confirmation rules from the independent-claim
  pools; `dependence`: the shared-worlds-and-controls sensitivity (worlds and control tables shared by a type's K
  checkpoints, candidate draws independent).
* The rule is DISC_D3 v3, imported (`disc_verifier.DISC_D3_V3`), its sha256 asserted against the one the lead sends.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import models as M
from .bank import TYPES

CHUNK = 250
FULL_COMPONENTS = 250
VERSION = "statval-a2-v1"
PREFIX = "crucible6/discovery/verify"
POOLS = ("A4_k1", "A4_k2", "A4_k4", "C4_k1", "C4_k2", "C4_k4")      # multiplicity pools: every check computed
K_CHECKPOINTS = 4
FAMILY_RULES = ("base", "holm", "confirm", "pertype")       # R9 adds "pertype" (confirm the first VERIFIED per type)
ALPHA_FAMILY = 0.05
REP = ("random", "frozen", "wait_only", "contingency_shuffled_replay")
GEN = ("random", "frozen", "wait_only")


# ------------------------------------------------------------------------------------------------ the rule
def disc_d3_v3(expected_sha: str | None):
    from ..discovery import disc_verifier as DVR
    d = getattr(DVR, "DISC_D3_V3", None)
    if d is None:
        raise RuntimeError("DISC_D3_V3 is not declared in this code base: no evaluation before v3 is merged")
    sha = DVR.disc_protocol_sha256(d)
    if expected_sha and not sha.startswith(expected_sha):
        raise RuntimeError(f"DISC_D3_V3 sha {sha[:12]} != the lead's {expected_sha[:12]}")
    return d, sha


# ------------------------------------------------------------------------------------------------ cells (R1-R6)
@dataclasses.dataclass(frozen=True)
class A2Cell(M.Cell):
    """A round-2 cell: the candidate (M.Cell fields) plus the FROZEN control modelled as a learner's initial-weights
    behaviour (amendment R1): per seed, competence pi_f ~ Beta(x_f kappa_f, (1 - x_f) kappa_f) (x_f when kappa_f is
    inf); E_f episodes x 2 agents per (seed, world), each competent with probability pi_f (obs_only's outcome) or a
    random-policy outcome; its own draws, seed-paired with the candidate by position."""
    x_f: float = 0.0
    kappa_f: float = math.inf
    E_f: int = 4
    tier: int = 1

    def spec(self) -> dict:
        d = super().spec()
        d["kappa_f"] = "inf" if math.isinf(self.kappa_f) else self.kappa_f
        return d


def frozen_truth(b, cell, q=None, novel: bool = False) -> float:
    o, r = (b.ov, b.rv) if novel else (b.o, b.r)
    return cell.x_f * M._wmean(o, q) + (1 - cell.x_f) * M._wmean(r, q)


def truths_a2(b, cell, x: float, q=None) -> dict:
    novel = cell.target.startswith("novel:")
    t = M.truths_novel(b, cell, x, q) if novel else M.truths(b, cell, x, q)
    t["frozen"] = frozen_truth(b, cell, q, novel)
    return t


def deltas_a2(t: dict) -> dict:
    return {c: t["cand"] - t[c] for c in ("random", "frozen", "wait_only", "contingency_shuffled_replay") if c in t}


def objective_a2(b, cell, x: float, q=None) -> float:
    from ..discovery import levels as LV
    m = LV.margin("D3")
    d = deltas_a2(truths_a2(b, cell, x, q))
    if cell.target == "strongest":
        return min(d.values()) - cell.k * m
    return d[cell.target.split(":")[-1]] - cell.k * m


def solve_a2(b, cell, q=None) -> dict:
    """x with objective_a2(x) = 0 (bisection; monotonicity on a 101-point grid); infeasible targets per R4."""
    hi = 1.0
    g = np.asarray([objective_a2(b, cell, float(x), q) for x in np.linspace(0, hi, 101)])
    out = {"x_max": hi, "monotone": bool(np.all(np.diff(g) >= -1e-12)), "g0": float(g[0]), "g_max": float(g[-1])}
    if g[-1] < 0:
        return dict(out, feasible=False, x=None, reason="target excess not reachable at x_max")
    if g[0] > 0:
        return dict(out, feasible=False, x=None, reason="target below the excess at x = 0")
    lo, up = 0.0, (0.0 if g[0] == 0 else hi)
    for _ in range(200):
        if up - lo < 1e-12:
            break
        mid = 0.5 * (lo + up)
        lo, up = (mid, up) if objective_a2(b, cell, mid, q) < 0 else (lo, mid)
    t = truths_a2(b, cell, up, q)
    return dict(out, feasible=True, x=float(up), objective_at_x=float(objective_a2(b, cell, up, q)), truths=t,
                deltas=deltas_a2(t), degenerate=bool(up == 0.0))


def frozen_tables(b, cell, idx, idv, rng) -> tuple:
    """The frozen arm's [S, W] tables on fresh, test-novel and nuisance worlds (R1)."""
    S, Ef = cell.S, int(cell.E_f)
    pf = M._seed_rates(rng, cell.x_f, cell.kappa_f, S)
    f = lambda a: np.asarray(a, np.float64)                          # noqa: E731

    def one(O, R, ii):
        comp = rng.random((S, len(ii), Ef, 2)) < pf[:, None, None, None]
        k = rng.integers(0, R.shape[1], (S, len(ii), Ef))
        return np.where(comp, f(O[ii])[None, :, None, :], f(R[ii[None, :, None], k])).mean((2, 3))
    return one(b.O, b.R, idx), one(b.OV, b.RV, idv), one(b.OU, b.RU, idx)


def draw_a2(b, cell, x: float, rng, q=None, qv=None) -> dict:
    """One subsample: the candidate and the other controls (models.draw with reference-v1 sources; draw_ref2 with the
    R10 reference-v2 sources), the frozen arm replaced by R1's model."""
    if getattr(b, "ref", "v1") == "v2":
        d = draw_ref2(b, cell, x, rng, q, qv)
        d["tables"]["frozen"], d["tables"]["frozen_novel"], d["tables"]["frozen_nuis"] = frozen_tables_ref2(
            b, cell, d["idx"], d["idv"], rng)
        return d
    d = M.draw(b, cell, x, rng, q, qv)
    d["tables"]["frozen"], d["tables"]["frozen_novel"], d["tables"]["frozen_nuis"] = frozen_tables(
        b, cell, d["idx"], d["idv"], rng)
    return d


def cells_for(mtype: str, tiers=(1, 2)) -> list:
    """The grid of section 6 with the review amendments (R1, R2, R6); ``tiers`` selects the budget tiers."""
    return [c for c in _cells(mtype) if c.tier in tiers]


def _cells(mtype: str) -> list:
    inf = math.inf
    base = {"A1": dict(model="M1", kappa=inf, S=5, W=64, E_f=4), "A2": dict(model="M1", kappa=4.0, S=5, W=64, E_f=4),
            "A3": dict(model="M2", kappa=inf, S=5, Ec=4, W=64, E_f=4),
            "A4": dict(model="M2", kappa=4.0, S=5, Ec=4, W=64, E_f=4),
            "A5": dict(model="M2", kappa=4.0, S=5, Ec=1, W=64, E_f=1),
            "C4": dict(model="M2", kappa=4.0, S=3, Ec=4, W=32, E_f=4)}
    ks = {"A1": {0: 500, 1: 1000, 2: 300, 4: 300}, "A2": {0: 500, 1: 1000},
          "A3": {0: 500, 1: 1000, 2: 300, 4: 300}, "A4": {0: 500, 1: 1250, 2: 1000, 4: 1000},
          "A5": {0: 500, 1: 1000, 2: 300}, "C4": {0: 500, 1: 1250, 2: 1000, 4: 1000}}
    tier1 = {"A1_k0", "A1_k1", "A4_k0", "A4_k1", "A4_k2", "A4_k4", "A5_k0", "A5_k1", "C4_k0", "C4_k1", "C4_k2",
             "C4_k4"}
    out = []
    for p, kw in base.items():
        for k, n in ks[p].items():
            nm = f"{p}_k{k}"
            out.append(A2Cell(nm, k=float(k), n=n, role="primary" if k <= 1 else "power",
                              tier=1 if nm in tier1 else 2, **kw))
    for p in ("A1", "A4", "C4"):                                          # R2: LFC at every declared S
        for c in ("random", "wait_only", "contingency_shuffled_replay"):
            out.append(A2Cell(f"L-{p}_{c}", target=c, rule="repro", role="lfc", n=1000, **base[p]))
        for c in ("random", "wait_only"):
            out.append(A2Cell(f"G-{p}_{c}", target=f"novel:{c}", rule="gen_novel", role="lfc", n=1000, **base[p]))
    for d, S, W in (("A", 5, 64), ("C", 3, 32)):                         # R1: binding learner-like frozen control
        for kf, kt in ((inf, "inf"), (4.0, "4")):
            for Ef in (4, 1):
                out.append(A2Cell(f"FH-{d}_k{kt}_E{Ef}", model="M2", kappa=4.0, S=S, Ec=Ef, W=W, x_f=0.05,
                                  kappa_f=kf, E_f=Ef, target="frozen", rule="repro", role="lfc", n=1000))
    for w, tag in (("tilt_up", "T-up"), ("tilt_down", "T-down"), ("half_even", "H1"), ("half_odd", "H2")):
        out.append(A2Cell(f"{tag}_A4", weights=w, role="stress" if tag.startswith("T") else "bank", n=1000, tier=2,
                          **base["A4"]))
    if mtype in ("mixing", "catalysis"):
        out.append(A2Cell("V-A", model="M3P", S=5, W=64, target="survival", rule="vanish", role="primary", n=2000))
        out.append(A2Cell("V-C", model="M3P", S=3, W=32, target="survival", rule="vanish", role="primary", n=2000))
    return out


def cell_by_name(mtype: str, name: str) -> M.Cell:
    for c in _cells(mtype):
        if c.name == name:
            return c
    raise KeyError(name)


# ------------------------------------------------------------------------------------------------ M3P (passive)
P_OBS = 0.5


def m3p_truths(b, q_sit: float, p_obs: float = P_OBS) -> dict:
    f = lambda a: float(np.asarray(a, np.float64).mean())          # noqa: E731
    return {"cand": p_obs * f(b.OP) + q_sit * f(b.SP), "abl": p_obs * f(b.OPA) + q_sit * f(b.SPA),
            "random": f(b.RP)}


def _bisect(g, lo: float, hi: float) -> float:
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if g(mid) < 0 else (lo, mid)
    return hi


def m3p_solve(b) -> dict:
    """The survival boundary E[ablated] - E[random] = margin (R8). Route "sitter": obs_only share 0.5, the sitter
    share q solved in [0, 0.5]. Route "obs_only" (used when the obs_only half alone already survives the ablation
    above the margin, as on passive mixing worlds where proximity credits it): sitter share 0, the obs_only share
    solved in [0, 0.5]. Otherwise INFEASIBLE (R4)."""
    from ..discovery import levels as LV
    m = LV.margin("D3")
    gs = lambda q: m3p_truths(b, q)["abl"] - m3p_truths(b, q)["random"] - m          # noqa: E731
    go = lambda po: m3p_truths(b, 0.0, po)["abl"] - m3p_truths(b, 0.0, po)["random"] - m     # noqa: E731
    out = {"sitter_route": {"g0": gs(0.0), "g_max": gs(1.0 - P_OBS)},
           "obs_route": {"g0": go(0.0), "g_max": go(P_OBS)}, "monotone": True}
    if gs(0.0) <= 0 <= gs(1.0 - P_OBS):
        q = _bisect(gs, 0.0, 1.0 - P_OBS)
        return dict(out, feasible=True, route="sitter", x=q, p_obs=P_OBS, truths=m3p_truths(b, q),
                    objective_at_x=gs(q))
    if go(0.0) <= 0 <= go(P_OBS):
        po = _bisect(go, 0.0, P_OBS)
        return dict(out, feasible=True, route="obs_only", x=0.0, p_obs=po, truths=m3p_truths(b, 0.0, po),
                    objective_at_x=go(po))
    return dict(out, feasible=False, x=None, reason="survival boundary not reachable by either route")


def m3p_draw(b, cell, q_sit: float, rng, p_obs: float = P_OBS) -> dict:
    S, W = cell.S, cell.W
    idx = np.asarray(rng.choice(b.N, W, replace=True), np.int64)
    u = rng.random((S, W, 2))
    f = lambda a: np.asarray(a, np.float64)                          # noqa: E731

    def pick(o, s):
        return np.where(u < p_obs, f(o[idx])[None], np.where(u < p_obs + q_sit, f(s[idx])[None], 0.0)).mean(-1)
    k = rng.integers(0, b.RP.shape[1], (S, W, M.EPISODES))
    rnd = f(b.RP[idx[None, :, None], k]).mean(axis=(2, 3))
    return {"cand": pick(b.OP, b.SP), "abl": pick(b.OPA, b.SPA), "chance": rnd, "idx": idx}


class A2Bank(M.Bank):
    """Every bank array becomes an attribute (as round 1's loader), including the passive-world RP, OP, OPA, SP, SPA.
    R10: when the reference-v2 sources (O2, OA2, OK2, OU2, OV2 [N, A, E]; P2 [4, N, E, A]) exist, the candidate
    models use them (``ref = "v2"``) and the per-world means that models.truths reads are computed from them; the
    reference-v1 arrays stay loaded for comparison and for the passive-world (M3P) cells."""

    def __init__(self, path):
        z = np.load(path)
        self.meta = json.loads(str(z["meta"]))
        self.type = self.meta["type"]
        for k in z.files:
            if k != "meta":
                setattr(self, k, np.asarray(z[k]))
        f = lambda a: np.asarray(a, np.float64)          # noqa: E731
        self.N, self.NV = self.R.shape[0], self.RV.shape[0]
        self.r = f(self.R).mean((1, 2))
        self.r32 = f(self.R[:, :32]).mean((1, 2))
        self.rv, self.ru = f(self.RV).mean((1, 2)), f(self.RU).mean((1, 2))
        self.ra, self.rk = f(self.RA).mean((1, 2)), f(self.RK).mean((1, 2))
        self.wt, self.wtv, self.wtu = f(self.WT).mean(-1), f(self.WTV).mean(-1), f(self.WTU).mean(-1)
        self.r_ag = f(self.R).mean(1)
        self.has_sitter = False
        self.score = np.maximum(self.r, self.wt)
        self.score_v = np.maximum(self.rv, self.wtv)
        self.ref = "v2" if hasattr(self, "O2") else ("v1" if hasattr(self, "O") else None)
        if self.ref == "v2":
            self.o, self.oa, self.ok, self.ou, self.ov = (f(x).mean((1, 2)) for x in (self.O2, self.OA2, self.OK2,
                                                                                    self.OU2, self.OV2))
            self.p_pat = f(self.P2).mean((2, 3))                                            # [4, N]
            self.p_single = 0.5 * (f(self.P2[1, :, :, 0]).mean(-1) + f(self.P2[2, :, :, 1]).mean(-1))
        elif self.ref == "v1":
            self.o, self.oa, self.ok, self.ou, self.ov = (f(x).mean(-1) for x in (self.O, self.OA, self.OK, self.OU,
                                                                                   self.OV))
            self.p_pat = f(self.P).mean(-1)
            self.p_single = 0.5 * (f(self.P[1, :, 0]) + f(self.P[2, :, 1]))

    @property
    def has_candidates(self) -> bool:
        return self.ref is not None


def draw_ref2(b, cell, x: float, rng, q=None, qv=None) -> dict:
    """R10: one subsample with the reference-v2 sources (E_ref = 4 episodes per (world, slot)).
    * M1, WS-DX's E2 weak positive exactly: masks per (seed, world, slot, episode) ~ Bernoulli(p_s), shared by a world's
      variants; the candidate's per-(seed, world) value averages its 2 x 4 agent-episodes; the replay of copy e is the
      source's episode e under its own mask pattern (DiscVerifier.replay_arm for E > 1 controllers).
    * M2: a competent agent-episode reproduces a uniformly drawn reference-v2 episode of that (world, slot).
    Controls exactly as models.draw (random / WAIT pools); the frozen arm as R1 (competent outcomes from O2)."""
    S, W = cell.S, cell.W
    idx = M._draw_worlds(rng, b.N, W, q, cell.replace)
    idv = M._draw_worlds(rng, b.NV, W, qv, cell.replace)
    ps = M._seed_rates(rng, x, cell.kappa, S)
    f = lambda a: np.asarray(a, np.float64)                          # noqa: E731
    Er = b.O2.shape[2]
    t = {}
    if cell.model == "M1":
        sh = (S, W, 2, Er)
        mask = rng.random(sh) < ps[:, None, None, None]
        msrc = rng.random(sh) < ps[:, None, None, None]
        mv = rng.random(sh) < ps[:, None, None, None]
        t["cand"] = (mask * f(b.O2[idx])).mean((2, 3))
        t["abl"] = (mask * f(b.OA2[idx])).mean((2, 3))
        t["ko"] = (mask * f(b.OK2[idx])).mean((2, 3))
        t["cand_nuis"] = (mask * f(b.OU2[idx])).mean((2, 3))
        t["cand_novel"] = (mv * f(b.OV2[idv])).mean((2, 3))
        pat = msrc[:, :, 0, :].astype(np.int64) + 2 * msrc[:, :, 1, :].astype(np.int64)      # [S, W, Er]
        ee = np.arange(Er)[None, None, :]
        t["replay"] = f(b.P2[pat, idx[None, :, None], ee]).mean((2, 3))                     # P2 [4, N, E, A]
    elif cell.model == "M2":
        E = cell.Ec
        sh = (S, W, E, 2)
        ii = idx[None, :, None]
        aa = np.arange(2)[None, None, None, :]

        def comp_out(O, ix, er):
            return f(O[ix[None, :, None, None], aa, er])                                    # [S, W, E, 2]
        comp = rng.random(sh) < ps[:, None, None, None]
        er = rng.integers(0, Er, sh)
        kc = rng.integers(0, 32, (S, W, E))
        t["cand"] = np.where(comp, comp_out(b.O2, idx, er), f(b.R[ii, kc])).mean((2, 3))
        t["abl"] = np.where(comp, comp_out(b.OA2, idx, er), f(b.RA[ii, kc])).mean((2, 3))
        t["ko"] = np.where(comp, comp_out(b.OK2, idx, er), f(b.RK[ii, kc])).mean((2, 3))
        comp_r = rng.random(sh) < ps[:, None, None, None]
        err = rng.integers(0, Er, sh)
        kr = rng.integers(0, b.R.shape[1], (S, W, E))
        single = np.stack([f(b.P2[1][idx[None, :, None], err[..., 0], 0]), f(b.P2[2][idx[None, :, None], err[..., 1], 1])],
                          -1)                                                                  # [S, W, E, 2]
        t["replay"] = np.where(comp_r, single, f(b.R[ii, kr])).mean((2, 3))
        comp_u = rng.random(sh) < ps[:, None, None, None]
        eru = rng.integers(0, Er, sh)
        ku = rng.integers(0, b.RU.shape[1], (S, W, E))
        t["cand_nuis"] = np.where(comp_u, comp_out(b.OU2, idx, eru), f(b.RU[ii, ku])).mean((2, 3))
        comp_v = rng.random(sh) < ps[:, None, None, None]
        erv = rng.integers(0, Er, sh)
        kv = rng.integers(0, b.RV.shape[1], (S, W, E))
        t["cand_novel"] = np.where(comp_v, comp_out(b.OV2, idv, erv), f(b.RV[idv[None, :, None], kv])).mean((2, 3))
    else:
        raise ValueError(cell.model)
    t["random"] = M._pool_seeds(rng, b.R, idx, S)
    t["wait_only"] = f(b.WT[idx]).mean(-1)[None, :]
    t["random_novel"] = M._pool_seeds(rng, b.RV, idv, S)
    t["wait_novel"] = f(b.WTV[idv]).mean(-1)[None, :]
    t["random_nuis"] = M._pool_seeds(rng, b.RU, idx, S)
    t["wait_nuis"] = f(b.WTU[idx]).mean(-1)[None, :]
    lab = [{"cause": bool(r[0]), "null": bool(r[1]), "absent": bool(r[2])} for r in b.LAB[idx]]
    return {"tables": t, "idx": idx, "idv": idv, "seed_rates": ps, "lab": lab}


def frozen_tables_ref2(b, cell, idx, idv, rng) -> tuple:
    """R1's frozen arm with reference-v2 competent outcomes (a uniformly drawn episode)."""
    S, Ef, Er = cell.S, int(cell.E_f), b.O2.shape[2]
    pf = M._seed_rates(rng, cell.x_f, cell.kappa_f, S)
    f = lambda a: np.asarray(a, np.float64)                          # noqa: E731
    aa = np.arange(2)[None, None, None, :]

    def one(O, R, ii):
        comp = rng.random((S, len(ii), Ef, 2)) < pf[:, None, None, None]
        er = rng.integers(0, Er, (S, len(ii), Ef, 2))
        k = rng.integers(0, R.shape[1], (S, len(ii), Ef))
        return np.where(comp, f(O[ii[None, :, None, None], aa, er]), f(R[ii[None, :, None], k])).mean((2, 3))
    return one(b.O2, b.R, idx), one(b.OV2, b.RV, idv), one(b.OU2, b.RU, idx)


# ------------------------------------------------------------------------------------------------ records
def claim_p(res: dict) -> float:
    """P_claim: the largest p_one_sided over every test of the gating compare() calls."""
    ch = res["checks"]
    ps = [t["p_one_sided"] for t in ch["reproducibility"].get("tests", {}).values()]
    for part in ch.get("generalization", {}).get("parts", {}).values():
        ps += [t["p_one_sided"] for t in part.get("tests", {}).values()]
    return float(max(ps)) if ps else float("nan")


def full_record(res: dict, proto) -> dict:
    from .evaluate import _record
    r = _record(res, proto)
    ch = res["checks"]
    if "generalization" in ch:
        for part, tag in (("test_novel", "gnov"), ("nuisance", "gnui")):
            for c, t in ch["generalization"]["parts"][part].get("tests", {}).items():
                r[f"{tag}:{c}:p"] = t["p_one_sided"]
                r[f"{tag}:{c}:pass"] = int(t["pass"])
        r["p_claim"] = claim_p(res)
    return r


def _exact_verdict(res: dict, lab_rows, proto) -> tuple:
    from ..discovery.verifier import _intervention_summary
    from .evaluate import STATUS_CODE, VERDICT_CODE
    ch = res["checks"]
    lab_st = _intervention_summary(lab_rows, proto)["status"]
    sts = [lab_st] + [v["status"] for v in ch["intervention"]["policy"].values()]
    iv = "FAIL" if "FAIL" in sts else ("PASS" if all(s == "PASS" for s in sts) else "INCONCLUSIVE")
    g = {c: ch[c]["status"] for c in res["gating"]}
    g["intervention"] = iv
    ex = ("REJECTED" if "FAIL" in g.values() else
          "INCONCLUSIVE" if any(v in ("INCONCLUSIVE", "NOT_RUN", "NOT_TESTED") for v in g.values()) else "VERIFIED")
    return VERDICT_CODE[ex], STATUS_CODE[lab_st]


def evaluate_one(bank, cell, x, rng, stream, proto, dproto, full: bool, q=None, qv=None, draw=None,
                 p_obs: float = P_OBS) -> dict:
    """One subsample of a cell through the rule (DISC_D3 v3 by import); returns its record."""
    from ..discovery.disc_verifier import vanish_test
    from .evaluate import STATUS_CODE, VERDICT_CODE
    from .rule import assemble
    if cell.rule == "vanish":
        d = m3p_draw(bank, cell, x, rng, p_obs)
        v = vanish_test(d["cand"], d["abl"], d["chance"], f"{stream}/policy/ablation", proto, dproto)
        return {"abl": STATUS_CODE[v["status"]], "abl:hi_ex": v.get("intervened_excess_ci95_hi", np.nan),
                "abl:lo_drop": v.get("drop_ci95_lo", np.nan), "cand_mean": float(d["cand"].mean()),
                "abl_mean": float(d["abl"].mean()), "chance_mean": float(d["chance"].mean())}
    d = draw if draw is not None else draw_a2(bank, cell, x, rng, q, qv)
    ctrl = cell.model in ("M1", "M3")
    if cell.rule in ("repro", "gen_novel"):
        res = assemble(d["tables"], stream, bank.type, controller=ctrl, proto=proto, dproto=dproto,
                       repro_only=cell.rule == "repro", gen_novel_only=cell.rule == "gen_novel")
        rec = full_record(res, proto)
    else:
        short = False
        if not full:
            res = assemble(d["tables"], stream, bank.type, controller=ctrl, proto=proto, dproto=dproto,
                           repro_only=True)
            short = res["checks"]["reproducibility"]["status"] == "FAIL"
        if short:
            rec = full_record(res, proto)
            rec["verdict"] = rec["verdict_exact"] = VERDICT_CODE["REJECTED"]
        else:
            res = assemble(d["tables"], stream, bank.type, controller=ctrl, proto=proto, dproto=dproto)
            rec = full_record(res, proto)
            rec["verdict_exact"], rec["lab_exact"] = _exact_verdict(res, d["lab"], proto)
        rec["short_circuit"] = int(short)
    rec["cand_mean"] = float(d["tables"]["cand"].mean())
    return rec


def scope(dsha: str, cell=None) -> dict:
    """R5: the scope line every output carries."""
    from ..discovery import levels as LV
    sc = {"rule": "DISC_D3 v3 (lead numbering: v2 heat attribution + vanish FAIL only when CI95 lo(intervened - "
                  "random) > margin)", "disc_d3_sha256": dsha, "levels_protocol_sha256": LV.protocol_sha256(),
          "family": "Family A v2 (A2-<type>, gen.disc family_a2; banks in block 60000-63999)",
          "quantity": "per-claim size unless stated (multiplicity separately)"}
    if cell is not None:
        sc.update({"W": cell.W, "S": cell.S, "E_candidate": getattr(cell, "Ec", None) if cell.model == "M2" else 1,
                   "E_controls": 4, "E_frozen": getattr(cell, "E_f", 4)})
    return sc


def cell_dir(cell, ext: bool) -> str:
    return cell.name + ("+ext" if ext else "")


def run_unit(out: Path, bank, cell, chunk: int, sol: dict, q, qv, dproto, dsha: str, ext: bool = False) -> Path:
    """One chunk. ``ext``: the R3 extension, an independent stream (labels .../ext/...), stored as <cell>+ext."""
    from ..discovery import levels as LV
    dest = out / "eval" / bank.type / cell_dir(cell, ext) / f"chunk_{chunk:03d}.npz"
    if dest.exists():
        return dest
    proto = dict(LV.VERIFIER)
    if proto["bootstrap_stream_prefix"] != PREFIX:
        raise RuntimeError("bootstrap stream prefix changed")
    t0, c0 = time.time(), time.process_time()
    rows = []
    for i in range(chunk * CHUNK, min((chunk + 1) * CHUNK, cell.n)):
        rng = M.rng_for(f"crucible6/statval/a2/v1/{'ext/' if ext else ''}{bank.type}/{cell.name}/{i}")
        stream = f"{PREFIX}/disc/{VERSION}{'-ext' if ext else ''}-{bank.type}-{cell.name}-{i}/cand"
        full = cell.name in POOLS or i < FULL_COMPONENTS
        rec = evaluate_one(bank, cell, sol["x"], rng, stream, proto, dproto, full, q, qv,
                           p_obs=sol.get("p_obs", P_OBS))
        rec["i"] = i
        rows.append(rec)
    keys = sorted({k for r in rows for k in r})
    arrays = {k: np.asarray([r.get(k, np.nan) for r in rows], np.float64) for k in keys}
    meta = {"type": bank.type, "cell": cell.spec(), "chunk": chunk, "x": sol["x"], "solution": sol,
            "scope": scope(dsha, cell), "extension": bool(ext), "disc_d3_sha256": dsha, "wall_s": time.time() - t0, "cpu_s": time.process_time() - c0,
            "affinity": sorted(os.sched_getaffinity(0)), "code_commit": os.environ.get("STATVAL_CODE_COMMIT", "unrecorded")}
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, meta=np.asarray(json.dumps(meta, default=str)), **arrays)
    os.replace(tmp, dest)
    return dest


_SOL: dict = {}


def solution(out: Path, bank, cell) -> tuple:
    k = (bank.type, cell.name)
    if k not in _SOL:
        q = qv = None
        if cell.rule == "vanish":
            sol = m3p_solve(bank)
        else:
            q, qv = M.weights(bank.score, cell.weights), M.weights(bank.score_v, cell.weights)
            if cell.weights.startswith("tilt") and not M.tilt_applicable(bank.score):
                sol = {"feasible": False, "x": None, "reason": "no chance mass in the top decile: not applicable"}
            else:
                sol = solve_a2(bank, cell, q)
        _SOL[k] = (sol, q, qv)
        p = out / "eval" / bank.type / cell.name / "solution.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps({"cell": cell.spec(), "solution": sol}, indent=1, default=str))
        os.replace(tmp, p)
    return _SOL[k]


EXT_N = 8000


def evaluate(out_dir, v3_sha: str, types=TYPES, cells=None, dproto=None, tiers=(1,), ext=(), log=print) -> dict:
    """Every pending unit of the given types / cells (deterministic, resumable; partition by --cells for parallel
    processes). ``tiers``: the budget tiers (R6; tier 2 only with the lead's approval). ``ext``: (type, cell) pairs
    to extend under R3; when given, ONLY those extensions run (n 8,000 on an independent stream). No other
    extension exists. ``dproto`` overrides v3 only in tests."""
    out = Path(out_dir)
    if dproto is None:
        dproto, dsha = disc_d3_v3(v3_sha)
    else:
        from ..discovery.disc_verifier import disc_protocol_sha256
        dsha = disc_protocol_sha256(dproto)
    ext = {tuple(x) for x in ext}
    banks, done, skipped = {}, 0, 0
    for t in types:
        bp = out / "a2bank" / f"bank_{t}.npz"
        if not bp.exists():
            continue
        for c in cells_for(t, tiers):
            is_ext = bool(ext)
            if (is_ext and (t, c.name) not in ext) or (cells and c.name not in cells):
                continue
            cell = dataclasses.replace(c, n=EXT_N) if is_ext else c
            if t not in banks:
                banks[t] = A2Bank(bp)
            b = banks[t]
            if (cell.rule != "vanish" and not b.has_candidates) or (cell.rule == "vanish" and not hasattr(b, "RP")):
                skipped += 1                                # sources pending (thermal, B6) or no passive worlds
                continue
            sol, q, qv = solution(out, b, cell)
            if not sol.get("feasible"):
                skipped += 1                                # R4: reported INFEASIBLE, not run
                continue
            for ch in range(math.ceil(cell.n / CHUNK)):
                if (out / "eval" / t / cell_dir(cell, is_ext) / f"chunk_{ch:03d}.npz").exists():
                    continue
                t0 = time.time()
                run_unit(out, b, cell, ch, sol, q, qv, dproto, dsha, ext=is_ext)
                done += 1
                log(f"[a2eval {t} {cell_dir(cell, is_ext)} chunk {ch}] x={sol['x']:.5f} ({time.time() - t0:.0f}s)")
    return {"done": done, "skipped": skipped}


# ------------------------------------------------------------------------------------------------ dependence
@contextlib.contextmanager
def _fixed_worlds(idx, idv):
    orig = M._draw_worlds
    seq = iter([idx, idv])
    M._draw_worlds = lambda *a, **k: next(seq)
    try:
        yield
    finally:
        M._draw_worlds = orig


def dependence(out_dir, v3_sha: str, families: int = 200, K: int = K_CHECKPOINTS, model: str = "A4", dproto=None,
               types=TYPES, log=print) -> Path:
    """Shared worlds and controls across a type's K checkpoints at the boundary (k 1); candidate draws independent.
    One npz per (type, family block of 25), resumable."""
    from ..discovery import levels as LV
    out = Path(out_dir)
    if dproto is None:
        dproto, dsha = disc_d3_v3(v3_sha)
    proto = dict(LV.VERIFIER)
    for t in types:
        bp = out / "a2bank" / f"bank_{t}.npz"
        if not bp.exists():
            continue
        b = A2Bank(bp)
        if not b.has_candidates:
            continue
        cell = cell_by_name(t, f"{model}_k1")
        sol, q, qv = solution(out, b, cell)
        for blk in range(math.ceil(families / 25)):
            dest = out / "dependence" / t / f"{model}_block_{blk:02d}.npz"
            if dest.exists():
                continue
            t0 = time.time()
            rows = []
            for f in range(blk * 25, min((blk + 1) * 25, families)):
                rng = M.rng_for(f"crucible6/statval/a2/v1/dependence/{t}/{model}/{f}")
                d0 = draw_a2(b, cell, sol["x"], rng, q, qv)
                for c in range(K):
                    if c == 0:
                        d = d0
                    else:
                        with _fixed_worlds(d0["idx"], d0["idv"]):
                            d = draw_a2(b, cell, sol["x"], rng, q, qv)     # candidate redrawn; controls copied
                        for k in ("random", "frozen", "wait_only", "random_novel", "frozen_novel", "wait_novel",
                                  "random_nuis", "frozen_nuis", "wait_nuis"):
                            d["tables"][k] = d0["tables"][k]
                        d["lab"] = d0["lab"]
                    stream = f"{PREFIX}/disc/{VERSION}-dep-{t}-{model}-{f}-{c}/cand"
                    rec = evaluate_one(b, cell, sol["x"], None, stream, proto, dproto, True, draw=d)
                    rec.update({"family": f, "checkpoint": c})
                    rows.append(rec)
            keys = sorted({k for r in rows for k in r})
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".tmp")
            with open(tmp, "wb") as fh:
                np.savez_compressed(fh, **{k: np.asarray([r.get(k, np.nan) for r in rows], np.float64)
                                           for k in keys})
            os.replace(tmp, dest)
            log(f"[a2dep {t} {model} block {blk}] ({time.time() - t0:.0f}s)")
    return out / "dependence"


# ------------------------------------------------------------------------------------------------ multiplicity
def _holm_reported(pc: np.ndarray, verified: np.ndarray, alpha: float = ALPHA_FAMILY) -> np.ndarray:
    from ..evalx.l1a2 import holm
    names = [f"c{i:03d}" for i in range(len(pc))]
    adj = holm({n: (1.0 if not np.isfinite(p) else float(p)) for n, p in zip(names, pc)}, alpha)
    return np.asarray([adj[n][1] for n in names], bool) & np.asarray(verified, bool)


def family_outcome(claims: list, confirm_verified: dict) -> dict:
    """claims: [(type, checkpoint, verified, p_claim, true)] in the declared order (checkpoint, then TYPES order);
    confirm_verified: type -> the confirmation subsample's VERIFIED flag (same cell as that type's claims)."""
    order = sorted(range(len(claims)), key=lambda i: (claims[i][1], TYPES.index(claims[i][0])))
    v = np.asarray([claims[i][2] for i in order], bool)
    p = np.asarray([claims[i][3] for i in order], np.float64)
    tr = np.asarray([claims[i][4] for i in order], bool)
    hr = _holm_reported(p, v)
    first = int(np.argmax(v)) if v.any() else None
    conf = first is not None and bool(confirm_verified[claims[order[first]][0]])
    # R9: per-type confirmation (the Phase 3 draft's option C): for EACH type, its first VERIFIED checkpoint is
    # re-verified on an independent block (that type's confirmation draw); the type's discovery is reported iff it is
    pt_true = pt_false = False
    for t in sorted({c[0] for c in claims}):
        vt = [j for j, i in enumerate(order) if claims[i][0] == t and v[j]]
        if vt and bool(confirm_verified[t]):
            if tr[vt[0]]:
                pt_true = True
            else:
                pt_false = True
    return {"base_any": bool(v.any()), "base_false": bool((v & ~tr).any()), "base_true": bool((v & tr).any()),
            "holm_any": bool(hr.any()), "holm_false": bool((hr & ~tr).any()), "holm_true": bool((hr & tr).any()),
            "confirm_any": conf, "confirm_false": conf and not bool(tr[first]),
            "confirm_true": conf and bool(tr[first]),
            "pertype_any": pt_true or pt_false, "pertype_false": pt_false, "pertype_true": pt_true}


def _load(out: Path, t: str, name: str):
    from .report import load_cell
    return load_cell(out, t, name)[1]


def multiplicity(out_dir, model: str = "A4", K: int = K_CHECKPOINTS, f_null: int = 250, f_power: int = 200) -> dict:
    """FWER and power of the three rules from the independent-claim pools (section 8, families 1)."""
    from .report import _rate
    out = Path(out_dir)
    types = [t for t in TYPES if (out / "eval" / t / f"{model}_k1").exists()]
    pools = {(t, k): _load(out, t, f"{model}_k{k}") for t in types for k in (1, 2, 4)}
    res = {"model": model, "K": K, "types": types, "alpha_family": ALPHA_FAMILY}

    def claims_of(t, k, f, n_fam, true):
        c = pools[(t, k)]
        sl = slice(f * K, f * K + K)
        return [(t, j, c["verdict"][sl][j] == 2, c["p_claim"][sl][j], true) for j in range(K)], \
            c["verdict"][n_fam * K + f] == 2

    for kk in (K, 1):
        fam = []
        for f in range(f_null):
            cl, conf = [], {}
            for t in types:
                c, cv = claims_of(t, 1, f, f_null, False)
                cl += c[:kk]
                conf[t] = cv
            fam.append(family_outcome(cl, conf))
        res[f"global_null_K{kk}"] = {r: _rate([x[f"{r}_any"] for x in fam]) for r in FAMILY_RULES}
    for k in (2, 4):
        for tau in types:
            fam = []
            for f in range(f_power):
                cl, conf = [], {}
                for t in types:
                    if t == tau:
                        c, cv = claims_of(t, k, f, f_power, True)
                    else:
                        c, cv = claims_of(t, 1, f, f_null, False)
                    cl += c
                    conf[t] = cv
                fam.append(family_outcome(cl, conf))
            res[f"power_k{k}_{tau}"] = {r: {"true": _rate([x[f"{r}_true"] for x in fam]),
                                            "false": _rate([x[f"{r}_false"] for x in fam])}
                                        for r in FAMILY_RULES}
    dep = out / "dependence"
    if dep.exists():
        rows = {}
        for t in types:
            fs = sorted((dep / t).glob(f"{model}_block_*.npz"))
            if fs:
                z = [np.load(x) for x in fs]
                rows[t] = {k: np.concatenate([zz[k] for zz in z]) for k in ("family", "checkpoint", "verdict",
                                                                           "p_claim")}
        if rows and len(rows) == len(types):
            nf = int(min(r["family"].max() + 1 for r in rows.values()))
            fam = []
            for f in range(nf):
                cl, conf = [], {}
                for t in types:
                    r = rows[t]
                    m = r["family"] == f
                    cl += [(t, int(c), v == 2, p, False) for c, v, p in zip(r["checkpoint"][m], r["verdict"][m],
                                                                            r["p_claim"][m])]
                    npool = len(pools[(t, 1)]["verdict"]) - f_null * K        # the confirmation pool
                    conf[t] = pools[(t, 1)]["verdict"][f_null * K + f % npool] == 2
                fam.append(family_outcome(cl, conf))
            res[f"global_null_shared_K{K}"] = {r: _rate([x[f"{r}_any"] for x in fam]) for r in FAMILY_RULES}
    res["arms"] = across_arms(res, pools, types, K)
    return res


def across_arms(res: dict, pools: dict, types: list, K: int, n_learning: int = 4, n_controls: int = 2) -> dict:
    """R9: per arm -> across the Phase 3 arms. Arms are evaluated on the same sealed blocks (shared worlds and
    controls: positively dependent), so the independence formula 1 - prod(1 - p_arm) is an upper bound; its interval
    is the same monotone map of the per-arm Clopper-Pearson bounds. Structures: 6 arms with K checkpoints (upper
    bound), and the draft's 4 learning arms (K checkpoints) + random and frozen (K = 1). Also the draft's analytic
    bound 5 x K x alpha^2 per arm, with alpha = the measured per-claim size at the boundary."""
    out = {}
    pk, p1 = res.get(f"global_null_K{K}", {}), res.get("global_null_K1", {})
    f6 = lambda x: 1 - (1 - x) ** (n_learning + n_controls)                              # noqa: E731
    fd = lambda x, y: 1 - (1 - x) ** n_learning * (1 - y) ** n_controls                  # noqa: E731
    for r in FAMILY_RULES:
        if r not in pk or r not in p1:
            continue
        a, b = pk[r], p1[r]
        out[r] = {"per_arm_K": a["rate"], "per_arm_K_ci95": a["ci95"],
                  "six_arms_K_upper": f6(a["rate"]), "six_arms_K_upper_ci95": [f6(a["ci95"][0]), f6(a["ci95"][1])],
                  "draft_structure_upper": fd(a["rate"], b["rate"]),
                  "draft_structure_upper_ci95": [fd(a["ci95"][0], b["ci95"][0]), fd(a["ci95"][1], b["ci95"][1])]}
    verd = np.concatenate([pools[(t, 1)]["verdict"] for t in types]) == 2
    alpha = float(verd.mean())
    out["analytic_bound_draft"] = {"per_claim_size_measured": alpha, "claims_per_arm": len(types) * K,
                                   "bound_per_arm": len(types) * K * alpha ** 2,
                                   "bound_at_nominal_0.05": len(types) * K * 0.05 ** 2}
    return out


# ------------------------------------------------------------------------------------------------ cli
def main():
    ap = argparse.ArgumentParser(prog="crucible6.statval.a2_eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate")
    e.add_argument("--out", required=True)
    e.add_argument("--v3-sha", required=True)
    e.add_argument("--types", nargs="+", default=list(TYPES))
    e.add_argument("--cells", nargs="+", default=None)
    e.add_argument("--tiers", nargs="+", type=int, default=[1])
    e.add_argument("--ext", nargs="*", default=[], help="type/cell pairs to extend under R3 (only those run)")
    d = sub.add_parser("dependence")
    d.add_argument("--out", required=True)
    d.add_argument("--v3-sha", required=True)
    d.add_argument("--types", nargs="+", default=list(TYPES))
    r = sub.add_parser("report")
    r.add_argument("--out", required=True)
    r.add_argument("--evidence", default=None)
    a = ap.parse_args()
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)        # noqa: E731
    if a.cmd == "evaluate":
        ext = [tuple(x.split("/")) for x in a.ext]
        print(json.dumps(evaluate(a.out, a.v3_sha, tuple(a.types), a.cells, tiers=tuple(a.tiers), ext=ext, log=log)))
    elif a.cmd == "dependence":
        print(dependence(a.out, a.v3_sha, types=tuple(a.types), log=log))
    else:
        from .a2_report import report
        print(json.dumps(report(a.out, a.evidence)["overall"]))


if __name__ == "__main__":
    main()
