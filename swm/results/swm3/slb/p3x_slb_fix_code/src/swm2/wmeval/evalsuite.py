"""Evaluation harness: run a ladder of predictors over test episodes (frozen, or online/prequential) and collect
per-row arrays for ``swm2.wmeval.metrics``.

Order of operations per step, the only place where information flows:
    1. every predictor predicts the step from the context (which holds the preceding steps of the episode only);
    2. (online runs only) every predictor is updated with the step;
    3. the step is observed into the context.
"""
from __future__ import annotations

import json
from typing import Any, Iterable, Sequence

import numpy as np

from .context import EpisodeContext, body_scalars, family_of, method_of, service_of
from .data import Episode, Step, arg_ids
from .metrics import P_FLOOR
from .predictors import ABSTAIN, NEW, Predictor, target_value

SEQ_TARGETS = ("status+1", "status+2", "allok2", "allok3")
BINARY_POS = {"status": "err", "status+1": "err", "status+2": "err", "allok2": "err", "allok3": "err",
              "effect": "y"}


class Table:
    """Per-row results for one target."""

    def __init__(self, target: str) -> None:
        self.target = target
        self.binary = target in BINARY_POS
        self.clusters: list[str] = []
        self.meta: list[dict[str, Any]] = []
        self._cols: dict[str, dict[str, list]] = {}
        self.arr: dict[str, dict[str, np.ndarray]] = {}

    def add_row(self, step: Step, **extra: Any) -> int:
        self.clusters.append(step.task)
        self.meta.append({"uid": step.uid, "episode": step.episode, "task": step.task, "source": step.source,
                          "step": step.step, **extra})
        return len(self.clusters) - 1

    def record(self, name: str, dist: Any, true: Any) -> None:
        col = self._cols.setdefault(name, {k: [] for k in ("p_true", "correct", "conf", "brier", "abst", "p_pos",
                                                           "y")})
        if self.binary:
            pos = BINARY_POS[self.target]
            y = 1.0 if true == pos else 0.0
            abst = dist is ABSTAIN or dist is None
            p = 0.5 if abst else float(dist.get(pos, 0.0))
            col["p_pos"].append(p)
            col["y"].append(y)
            col["p_true"].append(p if y else 1.0 - p)
            col["correct"].append(float((p >= 0.5) == bool(y)) if not abst else float(not y))
            col["conf"].append(max(p, 1.0 - p))
            col["brier"].append((p - y) ** 2)
            col["abst"].append(abst)
            return
        abst = dist is ABSTAIN or dist is None
        if abst:
            p_true, correct, conf, brier = P_FLOOR, 0.0, 0.0, 1.0
        else:
            cands = [k for k in dist if k != NEW]
            top = max(cands, key=lambda k: (dist[k], str(k))) if cands else None
            p_true = float(dist.get(true, dist.get(NEW, 0.0)))
            correct = float(top is not None and top == true)
            conf = float(dist[top]) if top is not None else 0.0
            brier = float(sum(v * v for v in dist.values()) - 2.0 * p_true + 1.0)
        col["p_true"].append(p_true)
        col["correct"].append(correct)
        col["conf"].append(conf)
        col["brier"].append(brier)
        col["abst"].append(abst)
        col["p_pos"].append(0.0)
        col["y"].append(0.0)

    def freeze(self) -> "Table":
        n = len(self.clusters)
        for name, col in self._cols.items():
            assert len(col["abst"]) == n, (self.target, name, len(col["abst"]), n)
            self.arr[name] = {k: (np.array(v, dtype=bool) if k == "abst" else np.array(v, dtype=float))
                              for k, v in col.items()}
        return self

    def mask(self, fn: Any) -> np.ndarray:
        return np.array([bool(fn(m)) for m in self.meta], dtype=bool)

    @classmethod
    def concat(cls, tables: Sequence["Table"]) -> "Table":
        out = cls(tables[0].target)
        for t in tables:
            out.clusters += t.clusters
            out.meta += t.meta
        for name in tables[0].arr:
            out.arr[name] = {k: np.concatenate([t.arr[name][k] for t in tables]) for k in tables[0].arr[name]}
        return out


# ------------------------------------------------------------------------------------------ write effects
def effect_instances(ep: Episode, max_fields: int = 6) -> list[dict[str, Any]]:
    """Write -> read-back pairs of an episode. A write (POST/PATCH/PUT with scalar body fields) is paired with the
    first later successful GET on the same service that addresses the written entity (the write's last path id
    appears in the read's arguments or response) or, for a write without a path id, the same collection. The label
    ``visible`` says whether the read's response shows the written value."""
    out = []
    for i, w in enumerate(ep.steps):
        if "/" not in w.action or method_of(w.action, w.args) not in ("post", "patch", "put"):
            continue
        fields = body_scalars(w.args)[:max_fields]
        if not fields:
            continue
        path = [v for where, v in arg_ids(w.args) if where.startswith("path.")]
        ent = path[-1] if (path and method_of(w.action, w.args) != "post") else None
        svc, fam = service_of(w.action, w.args), family_of(w.action)
        read = None
        for r in ep.steps[i + 1:]:
            if method_of(r.action, r.args) != "get" or r.status != "ok" or service_of(r.action, r.args) != svc:
                continue
            if ent is not None:
                if ent in [v for _, v in arg_ids(r.args)] or f'"{ent}"' in r.obs:
                    read = r
                    break
            elif family_of(r.action).startswith(fam):
                read = r
                break
        if read is None:
            continue
        for f, v in fields:
            needle = json.dumps(v)[1:-1] if not v.lstrip("-").replace(".", "", 1).isdigit() else v
            out.append({"i": i, "field": f, "visible": needle in read.obs, "write_ok": w.status == "ok",
                        "read_step": read.step})
    return out


def fit_all(preds: Sequence[Predictor], train: Sequence[Episode], effects: bool = False) -> None:
    steps = [s for e in train for s in e.steps]
    for p in preds:
        p.fit(steps)
    if effects:
        for e in train:
            for inst in effect_instances(e):
                w = e.steps[inst["i"]]
                for p in preds:
                    p.update_effect(None, w.action, w.args, inst["field"], inst["visible"], inst["write_ok"],
                                    e.episode)
        for p in preds:
            p.finalize_effects()


def _logged_dist(step: Step, target: str) -> Any:
    lg = step.logged
    if not lg or lg.get("p") is None or lg.get("abstained"):
        return ABSTAIN
    v, p = lg.get("value"), float(lg["p"])
    if target == "status":
        return {"ok": p, "err": 1.0 - p} if v == "ok" else {"err": p, "ok": 1.0 - p}
    return {v: p, NEW: 1.0 - p}


def run(preds: Sequence[Predictor], eps: Iterable[Episode], targets: Sequence[str] = ("status",), *,
        online: bool = False, seq: bool = False, effects: bool = False, logged: bool = False,
        score: Any = None) -> dict[str, Table]:
    """Predict every step of ``eps``. ``online`` updates the predictors after each step (prequential); otherwise
    they stay frozen. ``score(episode)`` (optional) says whether an episode's rows are recorded (the predictors are
    still updated on unrecorded episodes in online runs)."""
    tabs = {t: Table(t) for t in targets}
    if seq:
        tabs.update({t: Table(t) for t in SEQ_TARGETS})
    if effects:
        tabs["effect"] = Table("effect")
    for ep in eps:
        ctx = EpisodeContext()
        keep = score is None or score(ep)
        insts = effect_instances(ep) if effects else []
        by_i: dict[int, list[dict[str, Any]]] = {}
        for inst in insts:
            by_i.setdefault(inst["i"], []).append(inst)
        for i, s in enumerate(ep.steps):
            if keep:
                for t in targets:
                    tab = tabs[t]
                    tab.add_row(s, action=s.action)
                    true = target_value(s, t)
                    for p in preds:
                        d = p.predict_proba(ctx, s.action, s.args, t) if t in p.targets else ABSTAIN
                        tab.record(p.name, d, true)
                        if hasattr(p, "raw_proba"):
                            tab.record(p.name + "raw", p.raw_proba(ctx, s.action, s.args, t), true)
                    if logged and t in ("status", "status_detail"):
                        tab.record("W5log", _logged_dist(s, t), true)
                if seq:
                    window = ep.steps[i:i + 3]
                    calls = [(x.action, x.args) for x in window]
                    res = {p.name: p.predict_sequence(ctx, calls) for p in preds}
                    for h in (1, 2):
                        if len(window) > h:
                            tab = tabs[f"status+{h}"]
                            tab.add_row(window[h], action=window[h].action)
                            for p in preds:
                                pe = res[p.name]["p_err"][h]
                                tab.record(p.name, ABSTAIN if pe is None else {"err": pe, "ok": 1.0 - pe},
                                           window[h].status)
                    for ln in (2, 3):
                        if len(window) >= ln:
                            tab = tabs[f"allok{ln}"]
                            tab.add_row(s, action=s.action)
                            true = "ok" if all(x.status == "ok" for x in window[:ln]) else "err"
                            for p in preds:
                                pa = res[p.name]["p_prefix_ok"][ln - 1]
                                tab.record(p.name, ABSTAIN if pa is None else {"ok": pa, "err": 1.0 - pa}, true)
                for inst in by_i.get(i, ()):
                    tab = tabs["effect"]
                    tab.add_row(s, action=s.action, field=inst["field"])
                    for p in preds:
                        tab.record(p.name, p.predict_effect(ctx, s.action, s.args, inst["field"]),
                                   "y" if inst["visible"] else "n")
            if online:
                for p in preds:
                    p.update(s, ctx)
            ctx.observe(s.action, s.args, s.status == "ok", s.obs)
        if online and effects:
            for inst in insts:
                w = ep.steps[inst["i"]]
                for p in preds:
                    p.update_effect(None, w.action, w.args, inst["field"], inst["visible"], inst["write_ok"],
                                    ep.episode)
    return {t: tab.freeze() for t, tab in tabs.items()}
