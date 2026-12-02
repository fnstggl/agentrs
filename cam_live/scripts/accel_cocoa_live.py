"""ACCEL-COCOA: what unit-level guard chunks would have changed for every historical COCOA / RUDDER guard entry of the
live runs - from the learner logs and a CPU reconstruction of the guard's held-out sample (docs/ACCELERATION.md
section 8). No model, no GPU; run directories are only read (each run's final store is copied into ``--work`` with
the SQLite backup API and the copy is what gets eligibility flags written).

    PYTHONPATH=cam_live/src python cam_live/scripts/accel_cocoa_live.py --work DIR --out OUT.json RUN_DIR [RUN_DIR ...]

For a slow step at time T the reconstruction takes, from the run's final store: the held-out records (any ``val:``
flag; the split is provider-independent), top-level (COCOA: with recorded propensities), whose credit unit was matured
at T - a segment of the then open objective (``credit.segments``, K = 16) complete at T whose return events were all
observed by T, or a lifetime closed by T. Writing exactly that pool as ``val:<provider>`` into the copy and calling
the store's own ``sample`` reproduces the guard's draw (seed, strata); its record chunks (j::k) give each chunk's
units. Checked against the log: min(8, pool) must equal the logged n_chunks, and a paired SE of exactly 0 must come
with a single distinct chunk-unit set.

The provider's chunk loss is a weighted mean of its units' losses (COCOA: over pairs - pair counts computed here;
RUDDER: over prefix positions, len + 1 per unit), so a chunk's paired change is c_j = sum_u w_ju c_u. With one unit
every c_j is the same (SE 0) and unit chunks give one chunk with the same d: decided. With two units the logged d and SE
fix (c_A, c_B) up to the sign of c_B - c_A; with three they leave an ellipse of per-unit changes (swept). If the
unit-chunk verdict (legacy rule) is the same for every solution, it is decided; otherwise, and for four or more units,
a GPU replay is needed.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import shutil
import sqlite3
import statistics
import sys
from types import SimpleNamespace


def _copy_store(src_learner: str, dst: str) -> str:
    os.makedirs(dst, exist_ok=True)
    q = os.path.join(dst, "experience.sqlite")
    if not os.path.exists(q):
        s = sqlite3.connect(f"file:{os.path.join(src_learner, 'experience.sqlite')}?mode=ro", uri=True)
        d = sqlite3.connect(q)
        try:
            s.backup(d)
        finally:
            d.close()
            s.close()
        b = os.path.join(src_learner, "experience.sqlite.blobs")
        if os.path.isdir(b):
            shutil.copytree(b, os.path.join(dst, "experience.sqlite.blobs"), dirs_exist_ok=True)
    return q


def _ts(t: float) -> str:
    return datetime.datetime.fromtimestamp(t, datetime.UTC).strftime("%m-%d %H:%M")


def _legacy_tol(d_se_n_scale, s):
    se, n, scale = d_se_n_scale
    floor = max(s["min_rel"] * scale, 1e-7 * max(1.0, scale))
    noise = s["z"] * se if (n > 1 and math.isfinite(se)) else 0.0
    tol = min(s["abs"], s["rel"] * max(scale, 1e-6), max(noise, floor))
    return max(tol, min(floor, s["rel"] * max(scale, 1e-6)))


def _unit_chunk_solutions(chunks, units, weights, d, se, scale, v, s, n_theta: int = 3600):
    """Per-unit paired changes c consistent with the logged record-chunk mean d and SE: chunk j's change is
    (W c)_j, W the chunks' unit weights (rows sum to 1). c = d 1 + z with mean(W z) = 0 and |centred W z|^2 =
    n (n - 1) SE^2: two points for 2 units, an ellipse for 3 (bounded: adding a constant to c moves every chunk alike).
    Every solution is judged as unit chunks would (one chunk per unit, legacy rule). None if not identified."""
    import numpy as np
    n, k = len(chunks), len(units)
    W = np.zeros((n, k))
    for j, c in enumerate(chunks):
        tot = sum(weights[u] for u in c) or 1.0
        for u in c:
            W[j, units.index(u)] = weights[u] / tot
    C = np.eye(n) - np.ones((n, n)) / n
    a = W.mean(0)                                   # mean(W z) = a . z = 0
    _, _, vt = np.linalg.svd(a[None, :])
    B = vt[1:].T                                    # basis of {z : a . z = 0}, k x (k - 1)
    M = B.T @ W.T @ C.T @ C @ W @ B
    ev, evec = np.linalg.eigh(M)
    if ev.min() <= 1e-12 * max(ev.max(), 1e-30):
        return None
    r2 = n * (n - 1) * se ** 2
    if k == 2:
        ys = [np.array([math.sqrt(r2 / ev[0])]), np.array([-math.sqrt(r2 / ev[0])])]
    else:
        inv_sqrt = evec @ np.diag(1.0 / np.sqrt(ev)) @ evec.T
        ys = [math.sqrt(r2) * inv_sqrt @ np.array([math.cos(t), math.sin(t)])
              for t in np.linspace(0.0, 2 * math.pi, n_theta, endpoint=False)]
    sols = []
    for y in ys:
        c = d + B @ y
        du, seu = float(c.mean()), float(c.std(ddof=1) / math.sqrt(k))
        tol = _legacy_tol((seu, k, scale), s)
        acc = du <= tol and (float(v.get("drift_before", 0.0)) + du) <= float(v.get("drift_bound", 1e9))
        sols.append({**{"c_" + u: float(x) for u, x in zip(units, c)}, "d": du, "se": seu, "n": k,
                     "tolerance": tol, "accepted": bool(acc)})
    lo, hi = min(sols, key=lambda x: x["d"]), max(sols, key=lambda x: x["d"])
    return {"extremes": [lo, hi], "d_min": lo["d"], "d_max": hi["d"], "se_min": min(x["se"] for x in sols),
            "se_max": max(x["se"] for x in sols), "verdicts": sorted({x["accepted"] for x in sols})}


def analyse_run(run: str, work: str, units_k: int = 16, settings=None):
    from cam_live.credit.providers import _ReturnCache, HindsightProvider, is_top_level
    from cam_live.credit.replay import SqliteExperienceStore
    from cam_live.credit.segments import CreditUnits
    s = settings or {"z": 2.0, "abs": 0.01, "rel": 0.05, "min_rel": 1e-4, "chunks": 8, "val_batch": 32}
    rows = []
    for line in open(os.path.join(run, "learner", "learner_updates.jsonl")):
        r = json.loads(line)
        if not str(r.get("timescale", "")).startswith("slow"):
            continue
        g = (json.loads(r.get("notes") or "{}") or {}).get("guard")
        if isinstance(g, dict) and any(k in (g.get("by_provider") or {}) for k in ("cocoa", "rudder")):
            rows.append((r["ts"], r.get("model_version"), g))
    if not rows:
        return []
    st = SqliteExperienceStore(_copy_store(os.path.join(run, "learner"),
                                           os.path.join(work, os.path.basename(run.rstrip("/")))), seed=0)
    recs = list(st.iter_records(since_seq=0))
    held = [r for r in recs if any(k.startswith("val:") and v for k, v in r.eligible.items())]
    closed_at = {}
    for oid in st.objective_ids():
        o = st.objective_outcome(oid)
        if o is not None:
            closed_at[oid] = float(o.get("evaluated_at") or 0.0) if isinstance(o, dict) else 0.0
    U = CreditUnits(st, units_k)
    rc = _ReturnCache(st, 0.0, True, False, units=U)
    out = []
    for T, mv, g in rows:
        U.closed = (lambda oid, _T=T: oid in closed_at and closed_at[oid] <= _T)
        U._traj.clear()
        rc._final.clear()

        def unit_info(u, _T=T):
            """(matured at T, pair count, prefix weight, decisions) of a unit; events observed after T: not matured."""
            tr = rc.get(u)
            if not tr.matured:
                return False, 0, 0, 0
            tl = [x for x in (U.records(u) if "#seg" in u else st.trajectory(u)) if is_top_level(x)]
            if "#seg" in u:
                oid, k = u.rsplit("#seg", 1)
                n_before = sum(1 for x in st.trajectory(oid) if is_top_level(x) and x.decision.ts <= _T)
                if n_before < (int(k) + 1) * units_k:
                    return False, 0, 0, 0
            if any(ev.observed_at > _T for ev in tr.events) or any(x.decision.ts > _T for x in tl):
                return False, 0, 0, 0
            win = tl[-64:]
            enc = SimpleNamespace(exp_ids=[x.exp_id for x in win], ts=[float(x.decision.ts) for x in win])
            pairs = [p for p in HindsightProvider._pairs(None, enc, tr) if win[p[0]].decision.probabilities]
            return True, len(pairs), len(win) + 1, len(tl)
        for name in ("cocoa", "rudder"):
            v = (g.get("by_provider") or {}).get(name)
            if v is None:
                continue
            info = {}
            pool = []
            for r in held:
                if r.decision.ts > T or not is_top_level(r) or (name == "cocoa" and not r.decision.probabilities):
                    continue
                u = U.unit_of(r)
                if u not in info:
                    info[u] = unit_info(u)
                if info[u][0]:
                    pool.append(r)
            loss = "val:" + name
            ids = {r.exp_id for r in pool}
            with st.batch():
                for r in recs:
                    flag = r.exp_id in ids
                    if r.eligible.get(loss) is not flag:
                        r.eligible[loss] = flag
                        st.update(r)
            samp = st.sample(s["val_batch"], loss=loss, seed=0, strata={"family": 1.0})
            k = max(1, min(s["chunks"], len(samp)))
            su = [U.unit_of(r) for r in samp]
            chunks = [list(dict.fromkeys(su[j::k]))[:8] for j in range(k)]
            units = sorted(set(su))
            wkey = 1 if name == "cocoa" else 2
            weights = {u: info[u][wkey] for u in units}
            n, d, se = int(v["n_chunks"]), float(v["paired_change"]), float(v["paired_se"])
            scale = abs(float(v["validation_before"]))
            row = {"run": os.path.basename(run.rstrip("/")), "ts": _ts(T), "model_version": mv, "provider": name,
                   "accepted": v["accepted"], "d": d, "se": se, "n_chunks": n, "tolerance": v["tolerance"],
                   "rel": d / (scale or 1e-12), "pool_records": len(pool), "sample": len(samp),
                   "units": {u: {"records": su.count(u), "weight": weights[u], "decisions": info[u][3]} for u in units},
                   "chunk_unit_sets": [sorted(c) for c in chunks], "consistent": None, "unit_chunks": None}
            row["consistent"] = (min(s["chunks"], len(samp)) == n or len(samp) == 0) and \
                ((se == 0.0) == (len({tuple(sorted(c)) for c in chunks}) == 1) if n >= 2 else True)
            if not samp or not row["consistent"]:
                row["decision"] = "reconstruction does not match the log: not decidable here"
            elif len(units) == 1:
                tol = _legacy_tol((float("nan"), 1, scale), s)
                acc = d <= tol and (float(v.get("drift_before", 0.0)) + d) <= float(v.get("drift_bound", 1e9))
                row["unit_chunks"] = [{"d": d, "se": None, "n": 1, "tolerance": tol, "accepted": acc}]
                row["decision"] = ("decided: one unit - unit chunks give one chunk with the same d and the floor "
                                   "tolerance; verdict " + ("unchanged" if acc == v["accepted"] else "CHANGED"))
            elif len(units) in (2, 3):
                sols = _unit_chunk_solutions(chunks, units, weights, d, se, scale, v, s)
                if sols is None:
                    row["decision"] = "chunks do not identify the per-unit changes: needs the GPU replay"
                else:
                    row["unit_chunks"] = sols["extremes"]
                    row["unit_chunk_range"] = {k: sols[k] for k in ("d_min", "d_max", "se_min", "se_max", "verdicts")}
                    if len(sols["verdicts"]) == 1:
                        acc = sols["verdicts"][0]
                        row["decision"] = (f"decided: {len(units)} units, every per-unit solution consistent with the "
                                           f"logged d and SE gives " + ("acceptance" if acc else "a veto") +
                                           (" (unchanged)" if acc == v["accepted"] else " (CHANGED)"))
                    else:
                        row["decision"] = (f"{len(units)} units: the solutions consistent with the log disagree "
                                           "(acceptance and veto): needs the GPU replay")
            else:
                row["decision"] = f"{len(units)} units: (d, SE) do not determine the per-unit changes - GPU replay"
            out.append(row)
    st.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for run in a.runs:
        if os.path.exists(os.path.join(run, "learner", "learner_updates.jsonl")):
            rows += analyse_run(run, a.work)
    for r in rows:
        uc = r["unit_chunks"] or []
        print(f"{r['run'][-16:]} {r['ts']} {r['provider']:6s} {'acc ' if r['accepted'] else 'VETO'} n={r['n_chunks']} "
              f"d={r['d']:.3g} se={r['se']:.2g} tol={r['tolerance']:.2g} pool={r['pool_records']} "
              f"units={ {u[-8:]: x['records'] for u, x in r['units'].items()} } ok={r['consistent']} | {r['decision']}"
              + "".join(f" [d={x['d']:.3g} se={x['se'] if x['se'] is None else round(x['se'], 8)} "
                        f"tol={x['tolerance']:.2g} {'acc' if x['accepted'] else 'VETO'}]" for x in uc))
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
