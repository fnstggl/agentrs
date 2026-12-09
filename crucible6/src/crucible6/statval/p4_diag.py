"""WS-STAT round 4, DIAGNOSTIC (not pre-specified; runs only with the lead's OK): the studentized permutation test
(the Welch t statistic permuted over the same C(2S, S) splits) as a candidate fix for the unequal-variance failure
of the D6-108 mean-difference permutation test.

Each experiment's per-seed values are regenerated exactly from its p4_sim label (generation only) and the regenerated
estimate must equal the stored d bit for bit. Stored per contrast: p_stud (two-sided studentized permutation p).

    python -m crucible6.statval.p4_diag run --out DIR --bank-dir DIR --cells name ...
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import p3_contrast as P
from . import p4_rule as R4
from . import p4_sim as SIM


def stud_p(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided studentized permutation p: T = (mean1 - mean2) / sqrt(var1 / S + var2 / S) over every split."""
    S = len(a)
    M, _ = R4.splits(S)
    v = np.concatenate([a, b]).astype(np.float64)
    tot, tot2 = v.sum(), (v * v).sum()
    s1, q1 = M @ v, M @ (v * v)
    s2, q2 = tot - s1, tot2 - q1
    m1, m2 = s1 / S, s2 / S
    v1 = np.maximum(q1 / S - m1 * m1, 0.0) * S / (S - 1)
    v2 = np.maximum(q2 / S - m2 * m2, 0.0) * S / (S - 1)
    se = np.sqrt(v1 / S + v2 / S)
    diff = m1 - m2
    with np.errstate(divide="ignore", invalid="ignore"):
        T = np.where(se > 0, diff / np.where(se > 0, se, 1.0), np.sign(diff) * np.inf)
    T = np.where(np.isnan(T), 0.0, T)
    ident = int(np.where(M[:, :S].all(1))[0][0])
    t0 = abs(T[ident])
    if math.isinf(t0):
        return float(np.mean(np.abs(T) == np.inf))
    return float(np.mean(np.abs(T) >= t0 * (1 - 1e-12) - R4.TOL))


def welch_p(a: np.ndarray, b: np.ndarray) -> float:
    """Welch's two-sided t-test on the seed values (zero spread in both arms: 1 if equal means, else 0)."""
    from scipy import stats
    if np.std(a) == 0 and np.std(b) == 0:
        return 1.0 if a.mean() == b.mean() else 0.0
    return float(stats.ttest_ind(a, b, equal_var=False).pvalue)


DIAG_N = 2000


def regenerate(banks: dict, cell: SIM.Cell, i: int) -> list:
    from .models import rng_for
    rng = rng_for(f"crucible6/statval/p4/v1/S{cell.S}/{cell.name}/{i}")
    rows = []
    types = SIM.OTHER if cell.type == "f2" else (cell.type,)
    for ti, t in enumerate(types):
        b = banks[t]
        idx = np.asarray(rng.choice(b.N, cell.W, replace=True), np.int64)
        sv_cam = R4.seed_values(P.arm_levels(b, cell.cam, idx, cell.S, cell.E, rng))
        for j, a in enumerate(cell.competitors):
            sv_x = R4.seed_values(P.arm_levels(b, a, idx, cell.S, cell.E, rng))
            rows.append({"i": i, "t": ti, "j": j, "d": float(sv_cam["auc"].mean() - sv_x["auc"].mean()),
                         "p_stud": stud_p(sv_cam["auc"], sv_x["auc"]), "p_welch": welch_p(sv_cam["auc"], sv_x["auc"])})
    return rows


def run(out: Path, banks: dict, names, log=print) -> int:
    done = 0
    for name in names:
        cell = SIM.cell_by_name(name)
        dest = out / "diag" / (name.replace("/", "__") + ".npz")
        if dest.exists():
            continue
        t0, c0 = time.time(), time.process_time()
        rows = [r for i in range(min(cell.n, DIAG_N)) for r in regenerate(banks, cell, i)]
        meta = {"cpu_s": time.process_time() - c0, "wall_s": time.time() - t0,
                "code_commit": os.environ.get("STATVAL_CODE_COMMIT", "unrecorded")}
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, meta=np.asarray(json.dumps(meta)),
                                **{k: np.asarray([r[k] for r in rows], np.float64) for k in rows[0]})
        os.replace(tmp, dest)
        done += 1
        log(f"[p4 diag {name}] cpu {meta['cpu_s']:.0f}s")
    return done


def main():
    ap = argparse.ArgumentParser(prog="crucible6.statval.p4_diag")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--bank-dir", required=True)
    r.add_argument("--cells", nargs="+", required=True)
    a = ap.parse_args()
    from .a2_eval import A2Bank
    banks = {t: A2Bank(Path(a.bank_dir) / f"bank_{t}.npz") for t in SIM.TYPES}
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)        # noqa: E731
    print(run(Path(a.out), banks, a.cells, log))


if __name__ == "__main__":
    main()
