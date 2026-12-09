"""WS-STAT round 3, DIAGNOSTIC (not pre-specified; runs only with the lead's OK): seed-level alternatives to the
bootstrap p_two of the Phase 3 primary contrast, after the pre-specified cells showed the directional size above 5%
under seed heterogeneity (kappa 4, S 5).

Each experiment's data are regenerated exactly from its deterministic label (p3_contrast.experiment's RNG stream;
generation only, no bootstrap) and joined, by (i, j), to the stored bootstrap statistics (CI side, seed counts):
* the per-seed world-averaged AUC of each arm, a_cam[s] and a_x[s] (fsum AUC, as the rule);
* p_perm: the exact two-sided permutation p-value over the C(10, 5) = 252 re-assignments of the 10 seed values to
  the two arms (valid under H0 of exchangeable seeds given the shared worlds); the smallest value is 2/252;
* p_welch: Welch's two-sided t-test on the 5 + 5 seed values;
* the 10 per-seed values themselves, so that any other seed-level test can be computed afterwards.

    python -m crucible6.statval.p3_remedy run --out DIR --bank-dir DIR [--cells type/name ...]
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from . import p3_contrast as P

SPLITS = np.asarray([[1 if s in c else 0 for s in range(10)] for c in itertools.combinations(range(10), 5)], bool)


def seed_tests(a_cam: np.ndarray, a_x: np.ndarray) -> dict:
    from scipy import stats
    v = np.concatenate([a_cam, a_x])
    obs = a_cam.mean() - a_x.mean()
    d = (SPLITS * v).sum(1) / 5 - (~SPLITS * v).sum(1) / 5
    p_perm = float(np.sum(np.abs(d) >= abs(obs) - P.TIE_TOL) / len(d))
    if np.std(a_cam) == 0 and np.std(a_x) == 0:
        p_w = 1.0 if obs == 0 else 0.0
    else:
        p_w = float(stats.ttest_ind(a_cam, a_x, equal_var=False).pvalue)
    return {"d_obs": float(obs), "p_perm": p_perm, "p_welch": p_w}


def regenerate(b, cell: P.CCell, i: int) -> list:
    """p3_contrast.experiment's data, exactly (same label, same draw order), without the bootstrap."""
    from .models import rng_for
    rng = rng_for(f"crucible6/statval/p3/v1/{cell.type}/{cell.name}/{i}")
    idx = np.asarray(rng.choice(b.N, cell.W, replace=True), np.int64)
    y_cam = P.arm_levels(b, cell.cam, idx, cell.S, cell.E, rng)
    rows = []
    for j, a in enumerate(cell.competitors):
        y_x = P.arm_levels(b, a, idx, cell.S, cell.E, rng)
        ac, ax = P.auc(P.gains(y_cam)).mean(1), P.auc(P.gains(y_x)).mean(1)
        r = seed_tests(ac, ax)
        r.update({"i": i, "j": j, "auc_est": float(P.auc(P.gains(y_cam)).mean() - P.auc(P.gains(y_x)).mean())})
        r.update({f"a_cam_s{s}": float(ac[s]) for s in range(cell.S)})
        r.update({f"a_x_s{s}": float(ax[s]) for s in range(cell.S)})
        rows.append(r)
    return rows


def run(out: Path, bank_dir: Path, sel=None, log=print) -> int:
    from .a2_eval import A2Bank
    banks, done = {}, 0
    for c in P.cells():
        if sel is not None and (c.type, c.name) not in sel:
            continue
        dest = out / "remedy" / c.type / f"{c.name}.npz"
        if dest.exists():
            continue
        if c.type not in banks:
            banks[c.type] = A2Bank(bank_dir / f"bank_{c.type}.npz")
        if not P.feasible(banks[c.type], c)[0]:
            continue
        t0, c0 = time.time(), time.process_time()
        rows = [r for i in range(c.n) for r in regenerate(banks[c.type], c, i)]
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".tmp")
        meta = {"cpu_s": time.process_time() - c0, "wall_s": time.time() - t0,
                "code_commit": os.environ.get("STATVAL_CODE_COMMIT", "unrecorded")}
        with open(tmp, "wb") as f:
            np.savez_compressed(f, meta=np.asarray(json.dumps(meta)),
                                **{k: np.asarray([r[k] for r in rows], np.float64) for k in rows[0]})
        os.replace(tmp, dest)
        done += 1
        log(f"[p3 remedy {c.type} {c.name}] cpu {meta['cpu_s']:.0f}s")
    return done


def main():
    ap = argparse.ArgumentParser(prog="crucible6.statval.p3_remedy")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--bank-dir", required=True)
    r.add_argument("--cells", nargs="*", default=None)
    a = ap.parse_args()
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)        # noqa: E731
    sel = [tuple(x.split("/")) for x in a.cells] if a.cells else None
    print(run(Path(a.out), Path(a.bank_dir), sel, log))


if __name__ == "__main__":
    main()
