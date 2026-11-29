"""XA stage 7 on Ornith's own candidate generation (the CAM-on-Ornith workshop run of xa_ornith_ws_run.sh):
coverage of the best feasible action, chosen / prior expected quality and the within-decision ranking of every
recorded signal against the evaluation-only oracle, by xa_recorded.workshop() on that run; plus coverage counted
on the generator's own calls only (provenance backbone, without the schema walker's candidates). Compared with
the Qwen3-4B workshop runs (docs/evidence/XA/recorded.json, pooled).

    python xa_ornith_ws.py RUN_DIR OUT.json
"""
from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from xa_common import X, Oracle, boot_mean, decision_logs, load_ds, run_meta  # noqa: E402
from xa_recorded import History, workshop  # noqa: E402

NAME = "ws_ornith_XAo"


def stage(run_dir: str) -> None:
    """The run in the layout xa_common reads: data/la/<name>/run.json + obj*/decisions.jsonl, ds/<name>.pkl."""
    d = f"{X}/data/la/{NAME[3:]}"
    os.makedirs(d, exist_ok=True)
    res = glob.glob(os.path.join(os.path.dirname(run_dir), os.path.basename(run_dir) + ".json"))
    shutil.copyfile(res[0], os.path.join(d, "run.json"))
    for od in sorted(glob.glob(os.path.join(run_dir, "obj*"))):
        os.makedirs(os.path.join(d, os.path.basename(od)), exist_ok=True)
        shutil.copyfile(os.path.join(od, "decisions.jsonl"), os.path.join(d, os.path.basename(od), "decisions.jsonl"))
    store = os.path.join(run_dir, "agent", "learner", "experience.sqlite")
    ex = os.path.join(os.environ["XA_CODE"], "docs/evidence/EU/scripts/eu_extract.py")
    subprocess.check_call([sys.executable, ex, f"{X}/ds", f"{store}={NAME}"])


def generated_only(name: str, raw: bool = False):
    """Coverage among the generator's own calls (provenance 'backbone') and the provenance mix."""
    meta = run_meta(name)
    orc = Oracle(int(meta["world_seed"]), float(meta.get("cooldown_s") or 0.0))
    cd = float(meta.get("cooldown_s") or 0.0)
    logs = decision_logs(name)
    hist = History()
    out = {"gen_best_feasible_absent": [], "gen_best_in_set_over_feasible": [], "n_generated": [], "n_walker": [],
           "gen_runs": [], "gen_distinct_runs": [], "prior_mass_on_generated": [], "per_decision": []}
    cur = None
    for row in sorted(load_ds(name)["rows"], key=lambda r: (r["ts"], r["exp_id"])):
        if row["objective_id"] != cur:
            cur = row["objective_id"]
            orc.reset()
            hist.new_objective()
        now = row["started"] or row["ts"]
        d = logs.get(row["decision_id"])
        if d and d.get("candidates"):
            cands = d["candidates"]
            gen = [i for i, c in enumerate(cands) if c["action"].get("provenance") == "backbone"]
            ora = [orc.value(c["action"]["operation"], c["action"]["arguments"] or {}, now) for c in cands]
            fb = orc.feasible_best(now)
            bg = max([ora[i] for i in gen], default=0.0)
            out["gen_best_feasible_absent"].append(float(bg < fb - 1e-9))
            out["gen_best_in_set_over_feasible"].append(bg / fb if fb > 0 else None)
            out["n_generated"].append(len(gen))
            out["n_walker"].append(len(cands) - len(gen))
            gr = [i for i in gen if cands[i]["action"]["operation"] == "workshop.run"]
            out["gen_runs"].append(len(gr))
            out["gen_distinct_runs"].append(len({json.dumps(cands[i]["action"]["arguments"], sort_keys=True) for i in gr}))
            la = ((d.get("diagnostics") or {}).get("selection") or {}).get("la") or {}
            pi0 = la.get("pi0")
            if pi0:
                out["prior_mass_on_generated"].append(float(sum(pi0[i] for i in gen)))
            ch = d.get("chosen_index")
            out["per_decision"].append({
                "objective": row["objective_id"], "feasible_best": fb, "best_in_set": max(ora),
                "best_generated": bg, "chosen": [cands[ch]["action"]["operation"], cands[ch]["action"]["arguments"]]
                if ch is not None else None, "chosen_oracle": ora[ch] if ch is not None else None,
                "status": row["status"],
                "offered": [[c["action"]["operation"], c["action"]["arguments"], c["action"].get("provenance"),
                             round(o, 3)] for c, o in zip(cands, ora)]})
        orc.observe(row, now)
        hist.observe(row, now)
    if raw:
        return out
    return {k: (boot_mean(v) if k != "per_decision" else v) for k, v in out.items()}


def main(run_dir: str, out: str) -> None:
    stage(run_dir)
    res = workshop([NAME])["per_run"][NAME]
    res["generated_only"] = generated_only(NAME)
    q = json.load(open(os.path.join(os.path.dirname(out), "recorded.json")))["workshop"]["pooled"]
    res["qwen_pooled_coverage"] = q["coverage"]
    res["qwen_pooled_rank_runs"] = {k: v["runs"] for k, v in q["rank"].items()
                                    if k in ("prior_logp", "la_Q", "la_Q_raw", "x:workshop.units.from.{action}",
                                             "pred:workshop.units.from", "cq_p_ok", "cq_p_new", "hist_life_cd")}
    from xa_common import WS_RUNS
    pool = {}
    for n in WS_RUNS:
        for k, v in generated_only(n, raw=True).items():
            if k != "per_decision":
                pool.setdefault(k, []).extend(v)
    res["qwen_generated_only"] = {k: boot_mean(v) for k, v in pool.items()}
    json.dump(res, open(out, "w"), indent=1, default=float)
    cov = res["coverage"]
    print("decisions", cov["best_feasible_absent"]["n"])
    for k in ("best_feasible_absent", "best_in_set_over_feasible", "distinct_runs_offered", "n_runs_offered",
              "history_best_absent", "chosen_quality", "prior_quality", "kl", "kl_budget", "tv_rule_vs_prior"):
        if k in cov:
            v, w = cov[k], q["coverage"].get(k, {})
            print(f"{k:28s} ornith {v['mean']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]   qwen {w.get('mean', float('nan')):.3f}")
    for k, v in res["generated_only"].items():
        if k != "per_decision":
            print(f"{k:32s} ornith {v['mean']}   qwen {res['qwen_generated_only'][k]['mean']}")
    for k in ("prior_logp", "la_pi0", "la_Q", "la_Q_raw", "x:workshop.units.from.{action}", "pred:workshop.units.from",
              "cq_p_ok", "cq_p_new", "hist_life_cd", "hist_obj_cd"):
        if k in res["rank"]:
            r = res["rank"][k]["runs"]
            print(f"{k:34s} runs acc {r['pairwise_acc_pooled']} (pairs {r['pairs']}) sp {r['spearman']['mean']}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
