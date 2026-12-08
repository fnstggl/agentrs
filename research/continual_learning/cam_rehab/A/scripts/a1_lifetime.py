"""CAM-REHAB-A1: a warm-started lifetime of the faithful CAM research copy (Stage A) — reproduces the audit's failure
modes and produces the aged models used by CAM-REHAB-A3.

usage: python a1_lifetime.py --seeds 0,1,2 --arms sparse,informative
Each (arm, seed) is a resumable cell under results/cam_rehab/A/CAM-REHAB-A1/<arm>/seed<k>/.
"""
from __future__ import annotations

import argparse
import os

import expkit  # noqa: F401  (paths)
from expkit import CPU, atomic_json, run_cell

from camrehab.envs import EnvConfig, Evaluator
from camrehab.harness import LearnerHandle
from camrehab.metrics import prediction_metrics

EXP = "CAM-REHAB-A1"
ARMS = {"sparse": {"regime": "sparse", "n_runs": 8, "episodes": 24},
        "informative": {"regime": "informative", "n_runs": 8, "episodes": 40}}
N_FAM, EVAL_EPS, PRED_STATES = 4, 32, 48


def sealed(seed: int, arm: str) -> int:
    return 7_000_000 + 1000 * seed + (0 if arm == "sparse" else 1)


def cell(arm: str, seed: int):
    spec = ARMS[arm]

    def fn(d: str) -> dict:
        ev = Evaluator(EnvConfig(regime=spec["regime"]), n_families=N_FAM, sealed_seed=sealed(seed, arm))
        # the independent evaluation uses informative versions of the same families in both arms (the sparse arm's
        # own objective is unattainable, so only prediction / progress metrics are informative there)
        ev_ind = Evaluator(EnvConfig(regime="informative"), n_families=N_FAM, sealed_seed=sealed(seed, arm) + 17)
        assert (ev_ind.variants == ev.variants).all()
        q_act, _ = ev_ind.prediction_queries(0, 64, key="act")
        h = LearnerHandle("subprocess", "cam_live", {"seed": seed}, cpu=CPU)
        out = {"exp": EXP, "arm": arm, "seed": seed, "sealed_hash": ev.sealed_hash(), "spec": spec,
               "env": ev.cfg.to_dict(), "checkpoints": [], "runs": []}

        def evaluate(tag: str) -> None:
            row = {"tag": tag, "families": []}
            for f in range(N_FAM):
                fe = {"family": ev.labels[f]}
                for pol in ("ordinary", "learned"):
                    fe[f"heldout_{pol}"] = ev_ind.heldout_eval(h, f, EVAL_EPS, key="eval", policy=pol)
                pe = ev_ind.prediction_eval(h, f, PRED_STATES, key="pred")
                fe["pred"] = prediction_metrics(pe["truth"], pe["preds"])
                row["families"].append(fe)
            row["weights"] = h.call("analyze", {})
            row["activations"] = h.call("activation_stats", {"queries": q_act})
            row["diag"] = h.call("diagnostics", {})
            out["checkpoints"].append(row)
            atomic_json(os.path.join(d, "partial.json"), out)

        evaluate("init")
        for r in range(spec["n_runs"]):
            fam = r % N_FAM
            h.call("begin_run", {"run_id": f"run{r}", "family": ev.labels[fam]})
            res = ev.run_block(h, fam, spec["episodes"], stream=f"train{r}")
            prom = h.call("end_run", {})
            out["runs"].append({"run": r, "family": ev.labels[fam], "train_success": sum(x["success"] for x in res) / len(res),
                                "n_decisions": sum(x["steps"] for x in res), "end_promotion": prom})
            evaluate(f"after_run{r}")
        h.call("dump", os.path.join(d, "logs"))
        h.call("save", os.path.join(d, "agent_final.pt"))
        h.close()
        return out
    return fn


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--arms", default="sparse,informative")
    ap.add_argument("--smoke", default="", help="tiny settings, results to this directory (not a result)")
    a = ap.parse_args()
    if a.smoke:
        import time
        ARMS.update({"sparse": {"regime": "sparse", "n_runs": 2, "episodes": 3},
                     "informative": {"regime": "informative", "n_runs": 2, "episodes": 4}})
        EVAL_EPS, PRED_STATES = 4, 8
        for arm in a.arms.split(","):
            t0 = time.time()
            out = cell(arm, 0)(os.path.join(a.smoke, arm))
            print(arm, f"{time.time() - t0:.1f}s", [r["end_promotion"].get("promoted") for r in out["runs"]],
                  out["checkpoints"][-1]["families"][0]["pred"].get("ver_auroc"), flush=True)
        raise SystemExit(0)
    for arm in a.arms.split(","):
        for s in [int(x) for x in a.seeds.split(",")]:
            run_cell(EXP, arm, s, cell(arm, s))
