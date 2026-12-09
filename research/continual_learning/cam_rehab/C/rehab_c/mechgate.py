"""SYN-MECH §7 Stage C0 gate, measured before building VMWM's `mech` condition (pre-registered in CAM-REHAB-C0).

"Measure whether CAM's typed state fields show sparse in-degree and recurring mechanism versions. If they do not,
VMWM degenerates to a single-version analytic head per field. That is Stage B, and Stage C is not pursued."

Instrument: RES-E's MechLearner (src/clr/mech, label-free mechanism versions with change detection and recurrence;
the module VMWM's implementation plan says to reuse), run on exactly the public transition stream a learner sees:
x = [obs_t (4), executed proposal a_t (2)], y = obs_{t+1} - obs_t, in stream order, produced by REHAB-A's uniform
`frozen` policy on the task's learning schedule (no task ids, no boundaries, no regime labels). Ground truth (true
parents, true regime schedule) is read from the evaluator only for the report.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from camrehab.agents import FrozenAgent


class RecorderAgent(FrozenAgent):
    """REHAB-A's frozen (uniform) agent that also keeps the public transitions it observes."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.rows: List[np.ndarray] = []
        self._last = None

    def decide(self, payload):
        d = super().decide(payload)
        self._last = (self.ep.obs.copy(), np.asarray(payload["cands"], np.float32)[d["index"]].copy())
        return d

    def result(self, payload):
        super().result(payload)
        if self._last is not None:
            o, a = self._last
            self.rows.append(np.concatenate([o, a, np.asarray(payload["obs"], np.float32) - o]))
            self._last = None


class _H:
    def __init__(self, a):
        self.a = a

    def call(self, m, p=None):
        return getattr(self.a, m)(p)


def measure(task: str, seed: int, n_episodes: int = 120, block: int = 30) -> Dict[str, Any]:
    from clr.mech.learner import MechLearner
    from .tasks import learning_schedule, make_evaluator
    ev = make_evaluator(task, 9_100_000 + seed, family_offset=seed)
    ag = RecorderAgent(seed=seed)
    h = _H(ag)
    h.call("begin_run", {"run_id": "run0", "family": ev.labels[0]})
    regimes = []
    for r in learning_schedule(task, n_episodes, block):
        ev.set_regime(r)
        n0 = len(ag.rows)
        ev.run_block(h, 0, block)
        regimes += [r] * (len(ag.rows) - n0)
    R = np.stack(ag.rows)
    X, Y = R[:, :6].astype(float), R[:, 6:].astype(float)
    ml = MechLearner(6, 4, seed=seed)
    for i in range(len(X)):
        ml.observe(X[i:i + 1], Y[i:i + 1])
    summ = ml.library_summary()
    per_var = []
    for j, lib in enumerate(summ):
        conf = [v for v in lib["versions"] if v["status"] == "confirmed"]
        live = [v for v in lib["versions"] if v["status"] != "merged"]
        use = conf or live
        indeg = [len([p for p in v["P"] if p != j]) for v in use]
        per_var.append({"var": j, "n_confirmed": len(conf), "n_versions": len(live),
                        "parent_sets": [v["P"] for v in use], "max_nonself_indegree": max(indeg) if indeg else None,
                        "activations": [v["n_act"] for v in use]})
    diag = ml.diagnostics()
    sparse = all(pv["max_nonself_indegree"] is not None and pv["max_nonself_indegree"] <= 3 for pv in per_var)
    recurring = int(diag["counts"].get("switch", 0)) >= 1 and any(pv["n_confirmed"] >= 2 for pv in per_var)
    truth_par = ev.world.parent_sets() if hasattr(ev, "world") else None
    return {"task": task, "seed": seed, "n_transitions": int(len(X)), "per_var": per_var, "counts": diag["counts"],
            "sparse_indegree": bool(sparse), "recurring_versions": bool(recurring), "pass": bool(sparse and recurring),
            "truth": {"parents_x": truth_par, "true_nonself_indegree": None if truth_par is None else
                      [len([p for p in ps if p != j]) for j, ps in enumerate(truth_par)],
                      "regime_switches": int(sum(1 for a, b in zip(regimes, regimes[1:]) if a != b)),
                      "n_regimes": ev.n_regimes, "delay": getattr(ev, "delay", 0)}}
