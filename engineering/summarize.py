"""Build compact, auditable development evidence. Read only our local JSON runs."""
import json
from pathlib import Path
import investigate as host
import numpy as np
import successor


def read(path):
    return json.loads(Path(path).read_text())


def rounded(values):
    return np.asarray(values).round(6).tolist()


def summarize(study, cross, later, kernel):
    rows = []
    for g in study["rows"]:
        row = {k: g[k] for k in ("seed", "n", "practice_labels", "train_ns", "weights_digest")}
        for family in study["worlds"]:
            row[family] = {k: rounded(np.mean(g[family][k], 0)) for k in ("regret", "mse")}
        rows.append(row)
    out = dict(study=rows, diagnostics_ns=[study["study_ns"], cross["study_ns"], later["wall_ns"]],
               crossover={}, successor={}, kernel={})
    for r in cross["groups"]:
        assert any(t["seed"] == r["seed"] and t["n"] == 2048 and
                   t["weights_digest"] == r["weights_digest"] for t in rows)
    for k, family in enumerate(cross["worlds"]):
        out["crossover"][family] = {}
        for a in ("uniform", "base", "adapt", "spread"):
            def vals(field):
                return np.array([[x[a][field] for x in g[family]] for g in cross["groups"]])
            out["crossover"][family][a] = dict(
                mse_base=rounded(vals("base").mean((0, 1))), mse_adapt=rounded(vals("adapt").mean((0, 1))),
                regret=rounded(vals("regret").mean()), per_task_adapt32=rounded(vals("adapt")[:, :, 2].mean(0)))
        arms = {}
        for a in successor.ARMS:
            m = np.array([[x[a][:2] for x in g[family]] for g in later["groups"]])
            assert m.shape == (4, 64, 2)
            arms[a] = dict(per_task=rounded(m.mean(0)), per_seed=rounded(m.mean(1)), mean=rounded(m.mean((0, 1))))
        # Post hoc sanity check: the mean of the eight revealed target labels.
        means = []
        for j in range(64):
            _, y = successor.pair(700000000+k*10000+j, family)
            v = successor.future(None, y)
            means.append(float(((v[56:] - v[48:56].mean())**2).mean()))
        arms["target_mean_diagnostic"] = rounded(np.mean(means))
        out["successor"][family] = arms
    out["successor_practice"] = [{k: group[k] for k in ("seed", "cost", "rules")} for group in later["groups"]]
    cases = []
    for r in kernel["cases"]:
        host.audit(r)
        cases.append(dict(seed=r["seed"], dims=r["dims"], layout=r["layout"],
                          ns={a: float(np.median(t)) for a, t in r["judged_ns"].items()},
                          new_work_ns=r["records"]["new"]["wall_ns"], dp_work_ns=r["dp_setup_ns"],
                          estimated_calls=r["estimated_calls_to_repay_vs_dp"],
                          new_plan=r["exports"]["new"],
                          choice9={a: ev["events"][8]["id"] for a, ev in r["records"].items() if len(ev["events"]) > 8}))
    assert host.evaluate(kernel["cases"]) == kernel["ratios"]
    weight_id = host.digest(kernel["model"]["weights"])
    assert any(t["seed"] == kernel["seed"] and t["n"] == 512 and t["weights_digest"] == weight_id for t in rows)
    out["kernel"] = dict(cases=cases, weights_digest=weight_id, practice_ns=kernel["model"]["wall_ns"],
                         ratios=kernel["ratios"], judge_ns=kernel["judge_wall_ns"], elapsed_ns=kernel["run_wall_ns"],
                         decision_digest=kernel["decision_digest"], numpy=kernel["numpy"])
    return out


if __name__ == "__main__":
    result = summarize(*(read(p+".json") for p in ("study", "cross", "later", "kernel")))
    with Path("evidence.json").open("x") as f:
        json.dump(result, f, separators=(",", ":"), allow_nan=False)
