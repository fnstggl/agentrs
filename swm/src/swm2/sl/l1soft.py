"""L1 with graded generalisation: before L1's own search, try likely variations of the programs it has verified itself.

The read phase and L1's search share one budget. Everything L1 learns (operation statistics, recognition, library, sleep)
is unchanged and also learns from tasks solved by reading. Verification uses the alternative supports only.
"""
from __future__ import annotations

import time

import numpy as np

from . import generalise as G
from . import templates as T
from .soft import Memory, Spread, proposals
from .store import color_roles
from ..ws.dsl import PRIMS
from ..ws.features import task_features
from ..ws.learner import WakeSleepLearner
from ..ws.program import parse, to_str


class ChargedReader:
    """Programs checked lazily, example by example; charged once per new sub-expression, as in the enumerator."""

    def __init__(self, task, prims=PRIMS):
        alts = [xy for sup in task.alt_demos for xy in sup]
        self.nd, self.verifiable = len(task.demo_in), bool(alts)
        self.xs = list(task.demo_in) + [x for x, _ in alts]
        self.ys = list(task.demo_out) + [y for _, y in alts]
        self.prims, self.memo, self.seen, self.evals = prims, [{("x",): x} for x in self.xs], set(), 0

    def val(self, e, i):
        m = self.memo[i]
        if e not in m:
            p, v = self.prims[e[0]], None
            try:
                kids = [self.val(c, i) for c in e[1:]]
                if not any(k is None for k in kids):
                    v = p.fn(*kids)
                    if p.ret == "G" and (v.ndim != 2 or not (1 <= v.shape[0] <= 30 and 1 <= v.shape[1] <= 30)):
                        v = None
            except (T.EvalError, IndexError, ValueError, KeyError, ZeroDivisionError, TypeError, AttributeError, OverflowError):
                v = None
            m[e] = v
        return m[e]

    def charge(self, e) -> None:
        for s in T.subtrees(e):
            if len(s) > 1 and self.prims[s[0]].ret != "A" and s not in self.seen:
                self.seen.add(s)
                self.evals += 1

    def fits(self, e, lo, hi) -> bool:
        for i in range(lo, hi):
            v = self.val(e, i)
            if v is None or v.shape != self.ys[i].shape or not bool((v == self.ys[i]).all()):
                return False
        return True


class GradedL1(WakeSleepLearner):
    """`read_share`: largest share of the budget for reading. `spread`: None (learned online) or a fixed change rate."""
    read_share = 0.4
    spread: float | None = 0.3

    def _knowledge(self):
        """Programs verified so far, scaling and spread; rebuilt when the memory has grown (between blocks)."""
        n = len(self.memory)
        if getattr(self, "_know", (None,))[0] != n:
            mem, sp = Memory(), Spread(self.spread if self.spread is not None else 0.3, learn_r=self.spread is None, learn_q=self.spread is None)
            for m in self.memory:
                if m.get("corpus"):
                    e = parse(m["corpus"])
                    mem.add(e, m["feats"])
                    sp.observe(e)
            F = np.array([m["feats"] for m in self.memory]) if n else np.zeros((0, 51))
            sd = F.std(0) if n > 1 else np.ones(F.shape[1])
            self._know = (n, mem, sp, np.where(sd > 1e-3, 1 / np.maximum(sd, 1e-3), 0.0))
        return self._know[1:]

    def wake(self, task, learn: bool = True, budget: int | None = None) -> dict:
        budget = budget or self.cfg.budget
        t0 = time.process_time()
        mem, sp, scale = self._knowledge()
        cap = int(budget * self.read_share)
        if not mem.items or not task.alt_demos:                     # nothing known, or nothing to verify with
            return super().wake(task, learn, budget)
        f, R, hit, refuted = task_features(task.demo_in, task.demo_out), ChargedReader(task), None, 0
        for _, e in proposals(mem, sp, f, scale, T.domains(task), color_roles(task), max_n=cap):
            R.charge(e)
            if R.evals > cap:
                break
            if R.fits(e, 0, R.nd):
                if R.fits(e, R.nd, len(R.xs)):
                    hit = e
                    break
                refuted += 1
        used = min(R.evals, cap)
        ph = {"phase": "read", "budget": cap, "evals": used, "first": used if hit is not None else None, "n_found": int(hit is not None),
              "cpu": time.process_time() - t0, "levels": 0, "refuted": refuted}
        if hit is None:
            rec = super().wake(task, learn, budget - used)
            rec["evals"] += used
            rec["cpu"] += ph["cpu"]
            if rec["first_evals"] is not None:
                rec["first_evals"] += used
            rec["phases"] = [ph] + rec["phases"]
            return rec
        txt = to_str(hit)
        L = ChargedReader(type(task)(task.uid, task.test_in, task.test_in, task.test_in, []), PRIMS)
        rec = {"uid": task.uid, "feats": f, "demo_in": task.demo_in, "demo_out": task.demo_out, "test_in": task.test_in,
               "solved": True, "n_found": 1, "found": [{"text": txt, "lp": 0.0, "evals": used, "dup": 0, "verified": True}],
               "order": [0], "selected": txt, "corpus": txt, "evals": used, "first_evals": used, "search_cpu": ph["cpu"],
               "phases": [ph], "levels": 0, "needed_budget": used, "abstractions_used": [], "cpu": time.process_time() - t0,
               "ranker_X": [], "ranker_y": [], "lib_size": len(self.library.items)}
        if learn:
            self.memory.append(rec)
        rec["_preds"] = [[L.val(hit, i) for i in range(len(task.test_in))]]
        rec["_found_order"] = [txt]
        return rec
