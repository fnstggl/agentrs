"""Choosing among demo-consistent programs.

Default: Occam — the highest log prior. Optional learned generalisation ranker: logistic regression on label-free
program features, trained from EXPERIENCE tasks' alternative support sets (a program consistent with support set 1
is a positive if it also reproduces every other support set, a negative otherwise). Features use only the program,
its prior and its behaviour on the test INPUTS (never test outputs).
"""
from __future__ import annotations

import math
import time

import numpy as np

from .program import depth, names, size

GROUPS = ("geom", "color", "region", "sym", "obj", "pred", "action", "color_lit", "int", "dir", "seg", "invented")
FNAMES = ("lp", "lp_rel", "lp_rank", "size", "depth", "n_lits", "n_consts", "n_invented", "n_x", "fail_frac",
          "ident_frac", "shape_as_demos", "pred_const_frac", "n_distinct_preds", "bias") + tuple(
              "g_" + g for g in GROUPS) + ("seg_px", "seg_col", "seg_cc", "seg_mc", "p_and_not", "lit_not_in_test")


def program_features(f, found_all, demo_in, demo_out, test_in, reg) -> np.ndarray:
    """f: a Found; found_all: all Found of the task (for relative features)."""
    e = f.expr
    ns = names(e)
    lps = sorted((g.lp for g in found_all), reverse=True)
    rank = lps.index(f.lp) if f.lp in lps else 0
    v = dict.fromkeys(FNAMES, 0.0)
    v["lp"] = f.lp / 10.0
    v["lp_rel"] = (f.lp - lps[0]) / 5.0
    v["lp_rank"] = math.log1p(rank)
    v["size"] = size(e) / 10.0
    v["depth"] = depth(e) / 5.0
    lits = [n for n in ns if len(n) == 2 and n[0] == "c" and n[1].isdigit()]
    v["n_lits"] = len(set(lits))
    v["n_consts"] = sum(1 for n in ns if n in reg.prims and not reg.prims[n].args) / 5.0
    v["n_invented"] = sum(1 for n in ns if n in reg.prims and reg.prims[n].group == "invented")
    v["n_x"] = ns.count("x")
    preds = f.preds
    v["fail_frac"] = sum(p is None for p in preds) / max(1, len(preds))
    v["ident_frac"] = sum(p is not None and p.shape == x.shape and bool((p == x).all())
                          for p, x in zip(preds, test_in)) / max(1, len(preds))
    demo_same = all(x.shape == y.shape for x, y in zip(demo_in, demo_out))
    v["shape_as_demos"] = float(all(p is None or (p.shape == x.shape) == demo_same for p, x in zip(preds, test_in)))
    ok = [p for p in preds if p is not None]
    v["pred_const_frac"] = float(len(ok) > 1 and all(p.shape == ok[0].shape and bool((p == ok[0]).all())
                                                     for p in ok))
    v["n_distinct_preds"] = len({p.tobytes() + bytes(p.shape) for p in ok}) / max(1, len(ok))
    v["bias"] = 1.0
    for n in ns:
        g = reg.prims[n].group if n in reg.prims else None
        if g in GROUPS:
            v["g_" + g] += 1
    v["seg_px"] = float("s_px" in ns)
    v["seg_col"] = float("s_col" in ns)
    v["seg_cc"] = float("s_cc4" in ns or "s_cc8" in ns)
    v["seg_mc"] = float("s_mc4" in ns or "s_mc8" in ns)
    v["p_and_not"] = float("p_and" in ns or "p_not" in ns)
    test_cols = set()
    for x in test_in:
        test_cols |= set(np.unique(x).tolist())
    demo_cols = set()
    for x, y in zip(demo_in, demo_out):
        demo_cols |= set(np.unique(x).tolist()) | set(np.unique(y).tolist())
    v["lit_not_in_test"] = float(any(int(n[1]) not in test_cols for n in lits))
    return np.array([v[k] for k in FNAMES], dtype=np.float64)


class Ranker:
    def __init__(self):
        self.w = None
        self.info: dict = {}

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray, l2: float = 1e-2, epochs: int = 300,
            lr: float = 0.1) -> dict:
        """Pointwise logistic regression; examples weighted so every task contributes equally."""
        t0 = time.process_time()
        if len(X) == 0 or len(set(y.tolist())) < 2:
            self.w = None
            self.info = {"n": int(len(X)), "trained": False}
            return self.info
        _, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
        sw = 1.0 / cnt[inv]
        sw = sw / sw.sum()
        w = np.zeros(X.shape[1])
        m = np.zeros_like(w); v = np.zeros_like(w)
        for ep in range(1, epochs + 1):
            p = 1 / (1 + np.exp(-(X @ w)))
            g = X.T @ (sw * (p - y)) + l2 * w
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            w -= lr * (m / (1 - 0.9 ** ep)) / (np.sqrt(v / (1 - 0.999 ** ep)) + 1e-8)
        self.w = w
        p = 1 / (1 + np.exp(-(X @ w)))
        self.info = {"n": int(len(X)), "pos": int(y.sum()), "trained": True, "cpu": time.process_time() - t0,
                     "train_acc": float(((p > 0.5) == (y > 0.5)).mean())}
        return self.info

    def score(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            return np.zeros(len(X))
        return X @ self.w

    def to_dict(self) -> dict:
        return {"w": None if self.w is None else self.w.tolist(), "info": self.info, "fnames": list(FNAMES)}

    @staticmethod
    def from_dict(d: dict) -> "Ranker":
        r = Ranker()
        r.w = None if d.get("w") is None else np.array(d["w"])
        r.info = d.get("info", {})
        return r
