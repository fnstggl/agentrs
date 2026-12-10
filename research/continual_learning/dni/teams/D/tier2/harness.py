"""T2-TAPE evaluation harness: runs a learner over an episode's stream and fills the DNI scorecard.

Learner protocol (any object):
    learn(ctx: int, x, y)            one stream task; x = public input block, y = int targets (n, L)
    predict(ctx: int, x) -> (n, L)   int token predictions (or (n, L, V) scores; argmax is taken)
    adapt(ctx: int, x, y)            optional; few-shot learning of a NEW ctx (called on a deepcopy). Default: learn().
    stats() -> dict                  optional architecture numbers (total_params, active_params, n_modules, ...)
    program(ctx) -> tuple | None     optional: the learner's inferred composition (for structure diagnostics only)
Oracle-layout learners additionally receive ``oracle=ep.oracle_program`` at construction. Results of such learners
must be labelled "oracle".

Scores are chance-normalised token accuracies (0 = chance, 1 = exact) on each capability's TEST split.
Held-out capabilities are evaluated once at the end (or at ``heldout_at`` stream indices) on a deepcopy of the
learner after ``adapt`` on the k-shot set; their columns of A are NaN elsewhere.
"""
from __future__ import annotations

import copy
import time
from typing import Callable, Optional

import numpy as np

from dni.lab.scorecard import scorecard
from .t2tape import Episode, nacc

GROUPS_TRAINED = ("d1", "d2", "d3", "late")
GROUPS_HELDOUT = ("h2", "h3", "hmacro", "hlate", "hprim", "h4macro")


def _pred(learner, ctx, x):
    p = np.asarray(learner.predict(ctx, x))
    return p.argmax(-1) if p.ndim == 3 else p


def heldout_scores(ep: Episode, learner, split: str = "test") -> dict:
    out = {}
    for c in ep.heldout():
        L2 = copy.deepcopy(learner)
        (getattr(L2, "adapt", None) or L2.learn)(c.ctx, c.adapt["x"], c.adapt["y"])
        out[c.name] = nacc(_pred(L2, c.ctx, c.test["x"]), c.test["y"], ep.cfg["V"])
        prog = getattr(L2, "program", lambda _c: None)(c.ctx)
        if prog is not None:
            out[c.name + ":prog"] = tuple(int(v) for v in prog)
            if getattr(L2, "program_space", None) == "true":       # oracle learners speak true primitive ids
                out[c.name + ":prog_ok"] = float(tuple(prog) == tuple(c.program))
    return out


def run(ep: Episode, learner, eval_every: int = 1, heldout_at: Optional[list] = None, fresh: Optional[dict] = None,
        verbose: bool = False) -> dict:
    """Return {"A", "caps", "learned_row", "heldout", "heldout_curve", "card", "group_means", "cpu_s"}."""
    t0 = time.process_time()
    V = ep.cfg["V"]
    caps = ep.caps
    col = {c.name: j for j, c in enumerate(caps)}
    n = len(ep.stream)
    rows, row_at = [], []
    learned_row = np.full(len(caps), -1, int)
    hcurve = {}
    for i, task in enumerate(ep.stream):
        learner.learn(task["ctx"], task["x"], task["y"])
        if (i + 1) % eval_every == 0 or i == n - 1:
            r = np.full(len(caps), np.nan)
            for c in caps:
                if 0 <= c.learned_at <= i:
                    r[col[c.name]] = nacc(_pred(learner, c.ctx, c.test["x"]), c.test["y"], V)
                    if learned_row[col[c.name]] < 0:
                        learned_row[col[c.name]] = len(rows)
            rows.append(r)
            row_at.append(i)
            if verbose:
                print(f"  task {i:3d} ctx {task['ctx']:6d}  mean trained {np.nanmean(r):.3f}", flush=True)
        if heldout_at and i in heldout_at and i != n - 1:
            hcurve[i] = heldout_scores(ep, learner)
            hcurve[i]["_stats"] = dict(getattr(learner, "stats", lambda: {})())
    A = np.array(rows)
    hs = heldout_scores(ep, learner)
    hcurve[n - 1] = hs
    for c in ep.heldout():
        A[-1, col[c.name]] = hs[c.name]
    stats = getattr(learner, "stats", lambda: {})()
    fr = None
    if fresh is not None:
        fr = [fresh.get(c.name, np.nan) for c in caps]
    card = scorecard(A, learned_row, fresh=fr, heldout=[col[c.name] for c in ep.heldout()], **stats)
    gm = {}
    for g in GROUPS_TRAINED + GROUPS_HELDOUT:
        js = [col[c.name] for c in caps if c.group == g]
        if js:
            gm[g] = float(np.nanmean(A[-1, js]))
    prog_ok = [v for k, v in hs.items() if k.endswith(":prog_ok")]
    if prog_ok:
        gm["heldout_program_recovery"] = float(np.mean(prog_ok))
    card["intelligence"]["heldout_by_group"] = {k: v for k, v in gm.items() if k in GROUPS_HELDOUT}
    card["retention"]["final_by_group"] = {k: v for k, v in gm.items() if k in GROUPS_TRAINED}
    return {"A": A, "row_at": row_at, "caps": [c.name for c in caps], "learned_row": learned_row, "heldout": hs,
            "heldout_curve": hcurve, "card": card, "group_means": gm, "cpu_s": time.process_time() - t0,
            "stats": stats}
