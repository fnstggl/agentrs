"""Evaluator-side helpers for RES-E experiments (in-process; the learner only ever receives public (x, y) events in
stream order — no task ids, no boundaries, no end_task calls; private ground truth is read ONLY here, after or
between learner calls, to score).

* ``prequential(ep_events, learner)``: predict each event before observing it (E-B6 protocol: prequential error is
  REQUIRED), optional callbacks at chosen event indices.
* ``assignment_metrics``: compares the learner's committed row -> version assignment with the true row -> mechanism
  labels per output: purity, adjusted Rand index, learned vs true mechanism count, incorrect reuse (a version whose
  rows come from >= 2 true mechanisms with >= ``share`` each), duplicates (a true mechanism spread over >= 2 versions
  with >= ``share`` of its rows each), false discoveries (confirmed versions whose majority mechanism already had an
  earlier confirmed version = duplicate allocations).
* ``detection_delays``: rows between a true mechanism change of an output and the learner's first change event
  (switch / spawn / revise) for that output whose estimated change row lies after the true change.
"""
from __future__ import annotations

import time
from typing import Callable, Optional

import numpy as np


def prequential(events: list, learner, callbacks: Optional[dict] = None, time_it: bool = True) -> dict:
    se, rows = [], []
    t0 = time.time()
    r = 0
    for e, ev in enumerate(events):
        x, y = ev["x"], np.asarray(ev["y"], float).reshape(len(ev["x"]), -1)
        p = np.asarray(learner.predict(x), float).reshape(y.shape)
        se.append(((p - y) ** 2))
        learner.observe(x, y)
        rows.append(np.arange(r, r + len(x)))
        r += len(x)
        if callbacks and e in callbacks:
            callbacks[e](e)
    return {"se": np.concatenate(se), "event_rows": rows, "wall_s": time.time() - t0}


def version_rows(learner) -> list:
    """Per library: {vid: [(rows, j, w)]} for non-merged versions of a MechLearner."""
    out = []
    for lib in learner.libs:
        d = {}
        for v in lib.versions.values():
            if v.status == "merged":
                continue
            d[v.vid] = {"status": v.status, "root": v.root, "created": v.created, "prov": v.prov}
        out.append(d)
    return out


def assignment_metrics(learner, truth: Callable[[np.ndarray, int], np.ndarray], share: float = 0.1,
                       min_rows: int = 20) -> dict:
    """truth(rows, j) -> true mechanism labels (hashable ints/strings) for output j at those rows."""
    from sklearn.metrics import adjusted_rand_score
    per_lib = []
    tot = {"purity_num": 0.0, "purity_den": 0.0, "incorrect_reuse": 0, "duplicates": 0, "false_discoveries": 0,
           "n_confirmed": 0, "n_lineages": 0, "n_true": 0, "n_provisional": 0, "unrecovered": 0}
    for li, lib in enumerate(learner.libs):
        rows_all, lab_v, lab_t = [], [], []
        vmeta = {}
        for v in lib.versions.values():
            if v.status == "merged":
                continue
            vmeta[v.vid] = v
            for (r, jj, w) in v.prov:
                t = np.asarray(truth(r, jj))
                rows_all.append(r)
                lab_v.append(np.full(len(r), v.vid))
                lab_t.append(np.array([f"{x}" for x in t], dtype=object))
        if not rows_all:
            continue
        lv = np.concatenate(lab_v)
        lt = np.concatenate(lab_t)
        ari = float(adjusted_rand_score(lt, lv))
        trues = sorted(set(lt.tolist()))
        # contingency
        cont = {}
        for k in vmeta:
            m = lv == k
            if m.sum() == 0:
                continue
            u, c = np.unique(lt[m], return_counts=True)
            cont[k] = dict(zip(u.tolist(), c.tolist()))
        purity_num = sum(max(c.values()) for c in cont.values())
        purity_den = sum(sum(c.values()) for c in cont.values())
        incorrect = 0
        for k, c in cont.items():
            n = sum(c.values())
            if n >= min_rows and sum(1 for x in c.values() if x >= share * n) >= 2:
                incorrect += 1
        dup = 0
        unrec = 0
        for t in trues:
            nt = sum(c.get(t, 0) for c in cont.values())
            holders = [k for k, c in cont.items() if c.get(t, 0) >= share * nt and c.get(t, 0) >= min_rows]
            if len(holders) >= 2:
                dup += 1
            majority_holders = [k for k, c in cont.items() if max(c, key=c.get) == t and sum(c.values()) >= min_rows]
            if not majority_holders:
                unrec += 1
        # false discoveries: confirmed versions (by creation order) whose majority truth already had a confirmed one
        seen, fd = set(), 0
        for k in sorted(vmeta, key=lambda q: vmeta[q].created):
            v = vmeta[k]
            if v.status != "confirmed" or k not in cont or sum(cont[k].values()) < min_rows:
                continue
            maj = max(cont[k], key=cont[k].get)
            if maj in seen:
                fd += 1
            seen.add(maj)
        n_conf = sum(1 for v in vmeta.values() if v.status == "confirmed")
        n_prov = sum(1 for v in vmeta.values() if v.status == "provisional")
        n_lin = len({v.root for v in vmeta.values() if v.status == "confirmed"})
        per_lib.append({"lib": li, "ari": ari, "n_true": len(trues), "n_confirmed": n_conf, "n_provisional": n_prov,
                        "n_lineages": n_lin, "purity": purity_num / max(purity_den, 1), "incorrect_reuse": incorrect,
                        "duplicates": dup, "false_discoveries": fd, "unrecovered": unrec,
                        "contingency": {str(k): c for k, c in cont.items()}})
        tot["purity_num"] += purity_num
        tot["purity_den"] += purity_den
        for k in ("incorrect_reuse", "duplicates", "false_discoveries", "unrecovered"):
            tot[k] += per_lib[-1][k]
        tot["n_confirmed"] += n_conf
        tot["n_provisional"] += n_prov
        tot["n_lineages"] += n_lin
        tot["n_true"] += len(trues)
    tot["purity"] = tot["purity_num"] / max(tot["purity_den"], 1)
    tot["ari_mean"] = float(np.mean([p["ari"] for p in per_lib])) if per_lib else float("nan")
    tot.pop("purity_num")
    tot.pop("purity_den")
    return {"total": tot, "per_lib": per_lib}


def detection_delays(learner, changes: list, horizon: int = 400) -> dict:
    """changes: [(row, j)] true change rows per output. For each, the first learner event for output j with
    at_row >= row - 8 and t >= row, delay = t - row (rows observed after the change until the decision)."""
    ev = [e for e in learner.events if e.get("kind") in ("switch", "spawn", "revise") and "j" in e]
    delays, missed = [], 0
    for (row, j) in changes:
        cand = [e for e in ev if e["j"] == j and e["t"] >= row and e.get("at_row", e["t"]) >= row - 8
                and e["t"] - row <= horizon]
        if cand:
            delays.append(int(min(e["t"] for e in cand) - row))
        else:
            missed += 1
    return {"delays": delays, "missed": missed, "n": len(changes),
            "median": float(np.median(delays)) if delays else float("nan")}


def atomic_json(path: str, obj) -> None:
    import json
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(_plain(obj), f, indent=1, default=str)
    os.replace(tmp, path)


def _plain(o):
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return _plain(o.tolist())
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def mech_counts(L) -> dict:
    """Uniform event counts for MechLearner and the X3 wrapper."""
    if hasattr(L, "counts"):
        d = L.diagnostics()
        return {"spawns": L.counts["spawn"], "revisions": L.counts["revise"], "switches": L.counts["switch"],
                "reliability": L.counts["reliability"], "retracted": L.counts["retract"], "merges": L.counts["merge"],
                "resplits": L.counts["resplit"], "confirmed": d["n_modules_confirmed"], "all_versions":
                d["n_modules_all"], "lineages": d["n_lineages"], "alarms": d["alarms"]}
    if hasattr(L, "lib") and hasattr(L.lib, "events"):
        ev = L.lib.events
        ng = len(L.lib.groups)
        sp = sum(1 for e in ev if e[2] == "spawn") - ng
        return {"spawns": sp, "switches": sum(1 for e in ev if e[2] == "switch"),
                "merges": sum(1 for e in ev if e[2] == "merge"), "all_versions": int(L.lib.n_modules()),
                "confirmed": int(L.lib.n_modules()), "lineages": int(L.lib.n_modules())}
    return {}
