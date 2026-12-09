"""Subsampled 32-world banks through the DISC_D3 rule (docs/STAT_C6SCI3.md sections 6-7). Resumable: one atomic npz
per (type, cell, chunk of CHUNK subsamples); a rerun skips finished chunks.

    python -m crucible6.statval evaluate --out DIR [--types ...] [--cells ...] [--shard i/n] [--hours H]
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import models as M
from .bank import TYPES, check_declarations

CHUNK = 250
FULL_COMPONENTS = 500          # every check is computed for subsamples i < 500 (unconditional component rates); from
#                                i = 500 on, a reproducibility FAIL stops the subsample (its verdict is REJECTED anyway)
PREFIX = "crucible6/discovery/verify"          # = LV.VERIFIER["bootstrap_stream_prefix"] (asserted)
VERSION = "statval-v1"
CONTROLS = ("random", "frozen", "wait_only", "contingency_shuffled_replay")
VERDICT_CODE = {"VERIFIED": 2, "INCONCLUSIVE": 1, "REJECTED": 0, None: -1}
STATUS_CODE = {"PASS": 2, "INCONCLUSIVE": 1, "FAIL": 0, "NOT_APPLICABLE": 3, "NOT_TESTED": 3, None: -1}


def cells_for(mtype: str) -> list:
    """The pre-specified grid (section 6). Power cells (k 2, 4) at 500 subsamples."""
    inf = math.inf
    base = {"P1": dict(model="M1", kappa=inf, S=5), "P2": dict(model="M1", kappa=4.0, S=5),
            "P3": dict(model="M2", kappa=inf, S=5, Ec=4), "P4": dict(model="M2", kappa=4.0, S=5, Ec=4),
            "P5": dict(model="M2", kappa=4.0, S=3, Ec=4), "P6": dict(model="M2", kappa=4.0, S=3, Ec=1)}
    ks = {"P1": (0, 1, 2, 4), "P2": (0, 1, 2), "P3": (0, 1, 2, 4), "P4": (0, 1, 2, 4), "P5": (0, 1, 2),
          "P6": (0, 1, 2)}
    out = []
    for p, kw in base.items():
        for k in ks[p]:
            out.append(M.Cell(f"{p}_k{k}", k=float(k), n=2000 if k <= 1 else 500,
                              role="primary" if k <= 1 else "power", **kw))
    if mtype in ("thermal", "ignition"):
        out.append(M.Cell("P7", model="M3", kappa=inf, S=5, target="survival", role="primary"))
    for p in ("P1", "P4"):
        for c in ("random", "wait_only", "contingency_shuffled_replay"):
            out.append(M.Cell(f"L-{p}_{c}", target=c, rule="repro", role="lfc", **base[p]))
        for c in ("random", "wait_only"):         # A11: the test-novel generalization compare at its own boundary
            out.append(M.Cell(f"G-{p}_{c}", target=f"novel:{c}", rule="gen_novel", role="lfc", **base[p]))
        for w, tag in (("tilt_up", "T-up"), ("tilt_down", "T-down"), ("half_even", "H1"), ("half_odd", "H2")):
            out.append(M.Cell(f"{tag}_{p}", weights=w, role="stress" if tag.startswith("T") else "bank",
                              **base[p]))
    out.append(M.Cell("NR_P1", replace=False, role="bank", **base["P1"]))
    return out


def cell_by_name(mtype: str, name: str) -> M.Cell:
    for c in cells_for(mtype):
        if c.name == name:
            return c
    raise KeyError(name)


def _record(res: dict, proto) -> dict:
    from .rule import bootstrap_only, lfc_pass
    ch = res["checks"]
    rep = ch["reproducibility"] if "reproducibility" in ch else ch["gen_novel"]
    r = {"verdict": VERDICT_CODE[res.get("verdict")], "rep": STATUS_CODE[rep["status"]]}
    for c in CONTROLS:
        tt = rep.get("tests", {}).get(c)
        if tt is None:
            for k in ("pass", "lfc", "boot", "seeds", "holm"):
                r[f"{c}:{k}"] = -1
            for k in ("p", "lo", "wfrac", "delta"):
                r[f"{c}:{k}"] = np.nan
            continue
        r.update({f"{c}:pass": int(tt["pass"]), f"{c}:lfc": int(lfc_pass(tt, proto)),
                  f"{c}:boot": int(bootstrap_only(tt, proto)), f"{c}:seeds": int(tt["per_seed"]["pass"]),
                  f"{c}:holm": int(tt["p_holm"] < float(proto["alpha"])), f"{c}:p": tt["p_one_sided"],
                  f"{c}:lo": tt["ci95_lo_minus_margin"], f"{c}:wfrac": tt["world_positive_fraction"],
                  f"{c}:delta": tt["delta"]})
    if res.get("verdict") is not None:
        iv = ch["intervention"]
        r["intervention"] = STATUS_CODE[iv["status"]]
        r["lab"] = STATUS_CODE[iv["lab_status"]]
        for k, v in iv["policy"].items():
            kk = "abl" if k.startswith("trigger") else "ko"
            r[f"{kk}"] = STATUS_CODE[v["status"]]
            r[f"{kk}:hi_ex"] = v.get("intervened_excess_ci95_hi", np.nan)
            r[f"{kk}:lo_drop"] = v.get("drop_ci95_lo", np.nan)
        g = ch["generalization"]
        r["gen"] = STATUS_CODE[g["status"]]
        r["gen_novel"] = STATUS_CODE[g["parts"]["test_novel"]["status"]]
        r["gen_nuis"] = STATUS_CODE[g["parts"]["nuisance"]["status"]]
        r["attribution"] = STATUS_CODE[ch["attribution"]["status"]]
    return r


def run_unit(out: Path, bank: M.Bank, cell: M.Cell, chunk: int, sol: dict, q, qv) -> Path:
    from ..discovery import levels as LV
    from .rule import assemble
    dest = out / "eval" / bank.type / cell.name / f"chunk_{chunk:03d}.npz"
    if dest.exists():
        return dest
    proto = dict(LV.VERIFIER)
    if proto["bootstrap_stream_prefix"] != PREFIX:
        raise RuntimeError("bootstrap stream prefix changed")
    t0, c0 = time.time(), time.process_time()
    rows, rows_exact = [], []
    first = chunk * CHUNK
    for i in range(first, min(first + CHUNK, cell.n)):
        rng = M.rng_for(f"crucible6/statval/v1/{bank.type}/{cell.name}/{i}")
        d = M.draw(bank, cell, sol["x"], rng, q, qv)
        stream = f"{PREFIX}/disc/{VERSION}-{bank.type}-{cell.name}-{i}/cand"
        ctrl = cell.model in ("M1", "M3")
        short = False
        if cell.rule == "full" and i >= FULL_COMPONENTS:
            # verdict-preserving short cut: reproducibility is gating, so a FAIL there makes the verdict REJECTED
            # whatever the other checks say (DiscVerifier's full=False stop); the same stream gives the same test
            res = assemble(d["tables"], stream, bank.type, controller=ctrl, proto=proto, repro_only=True)
            short = res["checks"]["reproducibility"]["status"] == "FAIL"
        if short:
            rec = _record(res, proto)
            rec["verdict"] = VERDICT_CODE["REJECTED"]
            rec["verdict_exact"] = VERDICT_CODE["REJECTED"]
        else:
            res = assemble(d["tables"], stream, bank.type, controller=ctrl, proto=proto,
                           repro_only=(cell.rule == "repro"), gen_novel_only=(cell.rule == "gen_novel"))
            rec = _record(res, proto)
        rec["short_circuit"] = int(short)
        rec["i"] = i
        rec["cand_mean"] = float(d["tables"]["cand"].mean())
        if cell.rule == "full" and not short:
            # the exact rule: the world-level lab computed on the subsample's worlds (only the verdict can change)
            ch = res["checks"]
            from ..discovery.verifier import _intervention_summary
            lab_st = _intervention_summary(d["lab"], proto)["status"]
            sts = [lab_st] + [v["status"] for v in ch["intervention"]["policy"].values()]
            iv = "FAIL" if "FAIL" in sts else ("PASS" if all(s == "PASS" for s in sts) else "INCONCLUSIVE")
            g = {c: ch[c]["status"] for c in res["gating"]}
            g["intervention"] = iv
            ex = ("REJECTED" if "FAIL" in g.values() else
                  "INCONCLUSIVE" if any(v in ("INCONCLUSIVE", "NOT_RUN", "NOT_TESTED") for v in g.values())
                  else "VERIFIED")
            rec["verdict_exact"] = VERDICT_CODE[ex]
            rec["lab_exact"] = STATUS_CODE[lab_st]
        rows.append(rec)
    keys = sorted({k for r in rows for k in r})
    arrays = {k: np.asarray([r.get(k, np.nan) for r in rows], np.float64) for k in keys}
    meta = {"type": bank.type, "cell": cell.spec(), "chunk": chunk, "x": sol["x"], "solution": sol,
            "wall_s": time.time() - t0, "cpu_s": time.process_time() - c0, "pid": os.getpid(),
            "affinity": sorted(os.sched_getaffinity(0))}
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, meta=np.asarray(json.dumps(meta, default=str)), **arrays)
    os.replace(tmp, dest)
    return dest


def plan(out: Path, types=TYPES, cells=None, extend: dict | None = None) -> list:
    """Units (type, cell name, chunk) still to run, in a load-balanced order (chunk-major)."""
    units = []
    for t in types:
        for c in cells_for(t):
            if cells and c.name not in cells:
                continue
            n = (extend or {}).get((t, c.name), c.n)
            for ch in range(math.ceil(n / CHUNK)):
                if not (out / "eval" / t / c.name / f"chunk_{ch:03d}.npz").exists():
                    units.append((t, c.name, ch, n))
    units.sort(key=lambda u: (u[2], u[0], u[1]))
    return units


_SOL: dict = {}


def solution(out: Path, bank: M.Bank, cell: M.Cell) -> tuple:
    k = (bank.type, cell.name)
    if k not in _SOL:
        q = M.weights(bank.score, cell.weights)
        qv = M.weights(bank.score_v, cell.weights)
        if cell.weights.startswith("tilt") and not M.tilt_applicable(bank.score):
            sol = {"feasible": False, "x": None, "reason": "no chance mass in the top decile: tilt not applicable"}
        else:
            sol = M.solve(bank, cell, q)
        _SOL[k] = (sol, q, qv)
        p = out / "eval" / bank.type / cell.name / "solution.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps({"cell": cell.spec(), "solution": sol}, indent=1, default=str))
        os.replace(tmp, p)
    return _SOL[k]


def evaluate(out_dir, types=TYPES, cells=None, shard: str = "0/1", hours: float | None = None,
             extend: dict | None = None, log=print) -> dict:
    check_declarations()
    out = Path(out_dir)
    i_sh, n_sh = (int(x) for x in shard.split("/"))
    deadline = None if hours is None else time.time() + 3600 * float(hours)
    banks = {}
    done = skipped = 0
    for j, (t, name, ch, n) in enumerate(plan(out, types, cells, extend)):
        if j % n_sh != i_sh:
            continue
        if deadline is not None and time.time() > deadline:
            log("deadline reached")
            break
        if t not in banks:
            banks[t] = M.Bank(out / "bank" / f"bank_{t}.npz")
        cell = cell_by_name(t, name)
        if n != cell.n:
            cell = dataclasses.replace(cell, n=n)
        sol, q, qv = solution(out, banks[t], cell)
        if not sol.get("feasible"):
            skipped += 1
            continue
        t0 = time.time()
        run_unit(out, banks[t], cell, ch, sol, q, qv)
        done += 1
        log(f"[eval {t} {name} chunk {ch}] x={sol['x']:.5f} ({time.time() - t0:.0f}s)")
    return {"done": done, "skipped_infeasible": skipped}
