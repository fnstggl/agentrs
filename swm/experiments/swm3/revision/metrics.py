"""Scoring of one arm on one stream, and aggregation with bootstrap confidence intervals.

Every metric reads the generator's ground truth (``World.truth`` / ``World.p_true``) -- the arms never do.

Diagnosis labels are compared at two levels:
  * cause (fine): the arm's diagnosis = the cause of its FIRST committed revision, else its final label. Benefit of the
    doubt for baselines whose label space is coarser: an uncommitted SWM ``unreliable_observation`` counts as correct
    for H0 AND H4 truths (it keeps the rule and blames the observation); BOCPD has only change / no change.
    Composite truth H2+H4 is scored on its primary cause (H2); ``both`` records whether H4 was also found.
    Truth ``uncertain`` (unidentifiable streams) is correct only for an ``uncertain`` diagnosis.
  * action (coarse): keep (H0, H4, H6) | add_exception (H2) | replace (H1) | new_version (H3) | mark_latent (H5) |
    abstain (uncertain / unknown). An uncommitted arm's action is keep (or abstain for a BMRE ``uncertain``).
"""
from __future__ import annotations

import math
import random
from typing import Any, Iterable, Mapping, Sequence

from swm2.revision.hypotheses import primary_cause
from swm2.wm.calibration import calibration_error
from swm2.wm.scoring import ScoredPrediction

ACTION_CLASS = {"H0": "keep", "H4": "keep", "H6": "keep", "H2": "add_exception", "H1": "replace", "H3": "new_version",
                "H5": "mark_latent", "uncertain": "abstain", "unknown": "abstain"}
EXCEPTION_CONDS = ("exception", "exception_noise", "cat_exception", "hard_conj_exception")
STABLE_MECH = ("stable", "misspecified", "exception", "noise", "source_noise", "input_shift", "hidden",
               "exception_noise", "hard_conj_exception", "hard_context_noise", "cat_stable", "cat_exception",
               "cat_noise")


def action_class(cause: str) -> str:
    return ACTION_CLASS.get(primary_cause(cause), "abstain")


def cause_correct(arm: str, diag: Mapping[str, Any], truth: str,
                  commits: Sequence[Mapping[str, Any]] | None = None) -> bool:
    d = diag["cause"]
    if truth == "uncertain":
        return d == "uncertain"
    if "+" in truth and commits is not None:  # combined causes: the structural (primary) one must be committed
        return any(primary_cause(str(c.get("cause"))) == primary_cause(truth) for c in commits) or \
            primary_cause(d) == primary_cause(truth)
    if arm == "swm_diagnose" and not diag.get("committed") and diag.get("kind") == "unreliable_observation":
        return truth in ("H0", "H4")
    return primary_cause(d) == primary_cause(truth)


def arm_action(diag: Mapping[str, Any]) -> str:
    if diag.get("committed"):
        return action_class(diag["cause"])
    return "abstain" if diag["cause"] in ("uncertain", "unknown") else "keep"


def h3_commits(arm_name: str, commits: Sequence[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [c for c in commits if primary_cause(str(c.get("cause"))) == "H3"]


def component_correct(cond: str, world, arm_name: str, commits: Sequence[Mapping[str, Any]]) -> bool | None:
    tr = world.truth
    struct = [c for c in commits if primary_cause(str(c.get("cause"))) in ("H1", "H2", "H3", "H5")]
    if cond in ("stable", "cat_stable", "input_shift", "unidentifiable"):
        return not struct
    if cond in ("exception", "exception_noise", "cat_exception", "hard_conj_exception"):
        ok = {"flag==1"} if cond != "hard_conj_exception" else {"region==w", "channel==phone"}
        for c in commits:
            if primary_cause(str(c.get("cause"))) != "H2":
                continue
            if c.get("predicate") in ok:
                return True
            f, vals = c.get("feature"), c.get("values") or []
            if f and any(f"{f}=={v}" in ok for v in vals):
                return True
        return False
    if cond == "misspecified":
        for c in commits:
            if primary_cause(str(c.get("cause"))) in ("H1", "H3"):
                if "score" in str(c.get("rule", "")) or "score" in str(c.get("new_rule", "")) \
                        or c.get("new_feature") == "score":
                    return True
        return False
    if cond in ("abrupt", "gradual", "recurring", "hard_slow_drift", "cat_change"):
        h3 = [c for c in h3_commits(arm_name, commits) if (c.get("t") or 0) >= tr["onset"] - 5]
        if not h3:
            return False
        c = h3[0]
        if cond == "cat_change":
            return f"cat[region in {{{','.join(sorted(tr['S_B']))}}}]" == c.get("new_rule") or \
                sorted(tr["S_B"]) == sorted(c.get("new_pos") or [])
        tol = 40 if cond == "hard_slow_drift" else 75
        thr = c.get("new_thr")
        ok = thr is not None and abs(float(thr) - tr["T_B"]) <= tol
        if cond == "recurring" and ok:
            later = [x for x in commits if (x.get("t") or 0) >= tr["t2"] - 5]
            return any(x.get("reactivated") == "v0" or (x.get("new_thr") is not None
                                                         and abs(float(x["new_thr"]) - tr["T_A"]) <= 75)
                       for x in later)
        return ok
    if cond in ("noise", "cat_noise", "source_noise", "hard_context_noise"):
        want = tr.get("source", "all")
        for c in commits:
            if "H4" in str(c.get("cause")).split("+"):
                return cond == "hard_context_noise" or c.get("scope") == want
        return False
    if cond == "hidden":
        return any(primary_cause(str(c.get("cause"))) == "H5" for c in commits)
    return None


def accuracy(pred_fn, cases: Sequence[tuple[Mapping[str, Any], int]], t: int) -> float | None:
    if not cases:
        return None
    return sum(int((pred_fn(x, t) >= 0.5) == (y == 1)) for x, y in cases) / len(cases)


def ece(records: Iterable[Mapping[str, Any]]) -> tuple[float | None, int]:
    sp = [ScoredPrediction(transition_id=str(i), target="cause", predicted_value=r["diag"], confidence=float(r["p"]),
                           abstained=False, timestamp=0.0, correct=bool(r["correct"]))
          for i, r in enumerate(records) if r.get("p") is not None]
    if not sp:
        return None, 0
    return calibration_error(sp), len(sp)


def bootstrap(xs: Sequence[float], n: int = 1000, seed: int = 0) -> tuple[float | None, float | None, float | None]:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return None, None, None
    m = sum(xs) / len(xs)
    r = random.Random(seed)
    k = len(xs)
    means = sorted(sum(xs[r.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return m, means[int(0.025 * n)], means[int(0.975 * n) - 1]


def paired_diff(a: Mapping[Any, float], b: Mapping[Any, float], n: int = 1000, seed: int = 0):
    keys = [k for k in a if k in b and a[k] is not None and b[k] is not None]
    return bootstrap([float(a[k]) - float(b[k]) for k in keys], n, seed)
