"""Meta-learning ("learning to diagnose"): BMRE runs through a curriculum of K training streams and updates its
priors by unsupervised empirical Bayes after each one (``Priors.update_from(engine.report())`` -- the engine's own
conclusions, never the generator's ground truth). Snapshots after K = 0, 5, 20, 80 streams are evaluated on
  (i)  held-out streams of the TRAINING family (numeric-threshold mechanisms, no recurring regimes), and
  (ii) a HELD-OUT family: recurring regimes and categorical-context mechanisms (cat_*), never seen in training.
K = 0 is the BMRE without accumulated priors. Replicates use different curricula.

    PYTHONPATH=src python3 experiments/swm3/revision/run_meta.py --reps 3 --test-same 12 --test-held 16
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRACK = HERE.parents[2]
sys.path.insert(0, str(TRACK / "src"))
sys.path.insert(0, str(HERE))

from arms import BMREArm, fit_initial_rule  # noqa: E402
from diagnosis_bench import HELDOUT_FAMILY, SCHEMA, TRAIN_FAMILY, W, World  # noqa: E402
from metrics import bootstrap, ece  # noqa: E402
from run_bench import run_arm  # noqa: E402
from swm2.revision.priors import Priors  # noqa: E402

KS = (0, 5, 20, 80)
OUT = TRACK / "results" / "swm3" / "revision"


def curriculum(rep: int, k_max: int) -> list[tuple[str, int]]:
    r = random.Random(f"curriculum|{rep}")
    out = []
    for k in range(k_max):
        out.append((r.choice(TRAIN_FAMILY), 500000 + 1000 * rep + k))
    return out


def train(task) -> dict:
    rep, k_max, ks = task
    pri = Priors()
    snaps = {0: pri.to_state()}
    log = []
    for k, (cond, seed) in enumerate(curriculum(rep, k_max), start=1):
        w = World(cond, seed)
        rule = fit_initial_rule(w.initial_rows(), SCHEMA)
        arm = BMREArm("bmre_meta", SCHEMA, w.initial_rows(), rule, pri, w.probe_set(), use_probes=True)
        oracle = w.probe_oracle() if w.cond.probes else None
        for t, x, yo, src, y in w.stream[W:]:
            arm.predict(x, t)
            if oracle is not None:
                oracle.t = t
            arm.observe(t, x, yo, src, oracle)
        rep_ = arm.engine.report()
        pri.update_from(rep_)
        log.append({"k": k, "cond": cond, "seed": seed, "diag": arm.diagnosis()["cause"]})
        if k in ks:
            snaps[k] = pri.to_state()
    return {"rep": rep, "snaps": {str(k): v for k, v in snaps.items()}, "log": log,
            "final": pri.as_dict()}


def evaluate(task) -> dict:
    rep, k, state, cond, seed, split = task
    w = World(cond, seed)
    rule = fit_initial_rule(w.initial_rows(), SCHEMA)
    r = run_arm(w, rule, "bmre_full", Priors.from_state(state), {})
    r.update({"rep": rep, "K": k, "split": split})
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--test-same", type=int, default=12, help="streams per training-family condition")
    ap.add_argument("--test-held", type=int, default=16, help="streams per held-out-family condition")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ks", default=",".join(str(k) for k in KS), help="curriculum lengths to evaluate")
    ap.add_argument("--out", default=str(OUT / "meta"))
    a = ap.parse_args()
    t0 = time.time()
    ks = tuple(int(k) for k in a.ks.split(","))
    with Pool(a.workers) as pool:
        trained = pool.map(train, [(r, max(ks), ks) for r in range(a.reps)])
    print(f"curricula done in {time.time() - t0:.0f}s", flush=True)
    for tr in trained:
        if tr["rep"] == 0 and "80" in tr["snaps"]:
            (OUT / "meta_priors_k80.json").write_text(json.dumps({"priors_state": tr["snaps"]["80"],
                                                                  "summary": tr["final"]}, indent=1))
    tests = [(c, 600000 + s, "same") for c in TRAIN_FAMILY for s in range(a.test_same)] + \
            [(c, 700000 + s, "heldout") for c in HELDOUT_FAMILY for s in range(a.test_held)]
    tasks = [(tr["rep"], k, tr["snaps"][str(k)], c, seed, split) for tr in trained for k in ks
             for c, seed, split in tests]
    recs = []
    with Pool(a.workers) as pool, open(f"{a.out}_records.jsonl", "w") as fh:
        for i, r in enumerate(pool.imap_unordered(evaluate, tasks, chunksize=4)):
            fh.write(json.dumps(r) + "\n")
            recs.append(r)
            if (i + 1) % 200 == 0:
                print(f"{i + 1}/{len(tasks)} test runs, {time.time() - t0:.0f}s", flush=True)
    summ: dict = {"curve": {}, "priors": {str(tr["rep"]): {k: Priors.from_state(v).as_dict()
                                                           for k, v in tr["snaps"].items()} for tr in trained},
                  "curricula": {str(tr["rep"]): tr["log"] for tr in trained}}
    for split in ("same", "heldout"):
        for k in ks:
            rs = [r for r in recs if r["split"] == split and r["K"] == k]
            cell = {"n": len(rs)}
            for m in ("correct", "action_correct", "noise_attr", "false_change", "adapt_cost", "recovered",
                      "regret", "component_correct", "probes"):
                xs = [float(r[m]) for r in rs if r.get(m) is not None]
                if xs:
                    mean, lo, hi = bootstrap(xs)
                    cell[m] = {"mean": round(mean, 4), "lo": round(lo, 4), "hi": round(hi, 4), "n": len(xs)}
            e, n = ece(rs)
            cell["ece"] = None if e is None else round(e, 4)
            per = {}
            for c in sorted({r["cond"] for r in rs}):
                xs = [float(r["correct"]) for r in rs if r["cond"] == c]
                per[c] = round(sum(xs) / len(xs), 4)
            cell["correct_by_condition"] = per
            summ["curve"][f"{split}|K={k}"] = cell
        # paired difference K=max - K=0 on the same test streams and curricula
        kmax = max(ks)
        for m in ("correct", "adapt_cost", "regret", "noise_attr", "false_change"):
            a80 = {(r["rep"], r["cond"], r["seed"]): r.get(m) for r in recs if r["split"] == split and r["K"] == kmax}
            a0 = {(r["rep"], r["cond"], r["seed"]): r.get(m) for r in recs if r["split"] == split and r["K"] == 0}
            keys = [k_ for k_ in a80 if a80[k_] is not None and a0.get(k_) is not None]
            mean, lo, hi = bootstrap([float(a80[k_]) - float(a0[k_]) for k_ in keys])
            if mean is not None:
                summ["curve"][f"{split}|K{kmax}-K0|{m}"] = {"mean": round(mean, 4), "lo": round(lo, 4),
                                                        "hi": round(hi, 4), "n": len(keys)}
    summ["meta"] = {"reps": a.reps, "Ks": list(ks), "test_same": a.test_same, "test_held": a.test_held,
                    "train_family": list(TRAIN_FAMILY), "heldout_family": list(HELDOUT_FAMILY),
                    "wall_seconds": round(time.time() - t0, 1)}
    Path(f"{a.out}_summary.json").write_text(json.dumps(summ, indent=1))
    print(f"done in {time.time() - t0:.0f}s -> {a.out}_summary.json")


if __name__ == "__main__":
    main()
