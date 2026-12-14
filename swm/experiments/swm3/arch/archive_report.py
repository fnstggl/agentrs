"""experiments/swm3/arch/archive_report.py [--questions F,F] [--classes name=TAG,...] [--json OUT] <base arm prefix> <new arm prefix>

Read-out of the round-9 confirmation (aggregate numbers only). An arm is the set of runs
results/swm3/arch/<prefix>*/ (a prefix may contain "?" for the wave letter); runs are paired by wave and order.
Per arm: reward mean and range, by order, by half (requests 1-20 / 21-40); wrong answers by half and by class (the
first of the given classes whose tag the question carries -- benchmark metadata read at run time from --questions,
never written out); queries per question split into the executor's and the system's probes; the share of queries
that hit the environment's time limit (per run too: the discard rule is per wave); cost per instance. For the
archive arm, from the system's own per-request record: how the final result went out (the cell of a one-cell last
query / that cell rounded by the executor / the executor's own after a difference / after a larger result / without
a query), with the accuracy of each path; holds for a one-cell query and what was right afterwards; requests that
were shown worked examples, and their accuracy; the archive's counts (tests, solved by the executor's own query, by
the solver, unsolved, survived the change, carried, re-derived; probes by kind; solver calls).
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / "results" / "swm3" / "arch"


def load(d: Path) -> dict | None:
    fs = glob.glob(str(d / "clbench" / "*" / "traces" / "*" / "run_0000.json"))
    arts = glob.glob(str(d / "clbench" / "*" / "traces" / "*" / "artifacts" / "run_0000" / "artifacts.json"))
    if not fs:
        return None
    r = json.load(open(fs[0]))
    outs = r.get("instance_outcomes") or []
    if not outs:
        return None
    by: dict[str, list] = {}
    for it in r["interactions"]:
        by.setdefault(it["query"]["instance_id"], []).append(it)
    u = (r.get("execution") or {}).get("usage") or {}
    return {"outs": outs, "by": by, "art": json.load(open(arts[0])) if arts else {},
            "cost": (u.get("respond") or {}).get("cost_usd", 0.0) + (u.get("observe") or {}).get("cost_usd", 0.0)}


def acc(xs: list[bool]) -> str:
    return f"{sum(xs)}/{len(xs)}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="")
    ap.add_argument("--classes", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("base")
    ap.add_argument("new")
    a = ap.parse_args()
    tags: dict[str, list[str]] = {}
    for f in [x for x in a.questions.split(",") if x]:
        for q in json.load(open(f)):
            tags[str(q["question_id"])] = list(q.get("knowledge_dependencies") or [])
    classes = [tuple(c.split("=")) for c in a.classes.split(",") if c]
    tok = {arm: arm.split("db")[-1].strip("_") for arm in (a.base, a.new)}
    runs = {arm: {d.name.replace(tok[arm], "", 1): r for d in sorted(ROOT.glob(arm + "*")) if d.is_dir() and (r := load(d))}
            for arm in (a.base, a.new)}
    res: dict = {}
    for arm in (a.base, a.new):
        R = runs[arm]
        if not R:
            print(arm, "no runs")
            continue
        rew = {k: st.mean(float(o["reward"]) for o in r["outs"]) for k, r in R.items()}
        n = sum(len(r["outs"]) for r in R.values())
        half = {1: [], 2: []}
        wrong_half = {1: 0, 2: 0}
        cls = {c[0]: 0 for c in classes} | {"other": 0}
        q_exec = q_sys = to_exec = to_sys = 0
        per_run_to = {}
        paths: dict[str, list[bool]] = {}
        held: list[bool] = []
        diff_held: list[bool] = []
        with_ex: list[bool] = []
        without_ex: list[bool] = []
        ex_by_half = {1: 0, 2: 0}
        arch_tot: dict[str, float] = {}
        probe_kinds: dict[str, int] = {}
        order: dict[str, list[float]] = {}
        for k, r in R.items():
            order.setdefault(re.sub(r"^.*_p", "p", k), []).append(rew[k])
            rows = {str(x["instance_id"]): x for x in r["art"].get("instances") or []}
            rq = rt = 0
            for t, o in enumerate(r["outs"], 1):
                h = 1 if t <= len(r["outs"]) / 2 else 2
                iid = str(o["instance_id"])
                ok = bool(o["success"])
                half[h].append(float(o["reward"]))
                if not ok:
                    wrong_half[h] += 1
                    tg = tags.get(iid, [])
                    cls[next((c for c, tag in classes if tag in tg), "other")] += 1
                for it in r["by"].get(iid, []):
                    act = it["response"].get("action")
                    if not isinstance(act, dict) or str(act.get("action", "")).upper() == "ANSWER":
                        continue
                    probe = bool((it["response"].get("metadata") or {}).get("probe"))
                    timed = "timeout" in str(it["observation"].get("content"))[:300] and "ERROR" in str(it["observation"].get("content"))[:300]
                    rq += 1
                    rt += timed
                    if probe:
                        q_sys += 1
                        to_sys += timed
                    else:
                        q_exec += 1
                        to_exec += timed
                row = (rows.get(iid) or {}).get("arc")
                if row is not None:
                    paths.setdefault(row.get("final", "none"), []).append(ok)
                    if row.get("hold"):
                        held.append(ok)
                    if row.get("diff_hold"):
                        diff_held.append(ok)
                    (with_ex if row.get("examples") else without_ex).append(ok)
                    ex_by_half[h] += bool(row.get("examples"))
                    for kind in row.get("probes", []):
                        probe_kinds[kind] = probe_kinds.get(kind, 0) + 1
            per_run_to[k] = round(rt / max(1, rq), 3)
            ex = (r["art"].get("stores") or {}).get("archive")
            if ex:
                for kk, v in ex.items():
                    if isinstance(v, (int, float)):
                        arch_tot[kk] = arch_tot.get(kk, 0) + v
                for kk, v in (ex.get("counts") or {}).items():
                    arch_tot["n_" + kk] = arch_tot.get("n_" + kk, 0) + v
        vals = list(rew.values())
        row = {"runs": len(R), "reward_mean": round(st.mean(vals), 4), "reward_min": round(min(vals), 4), "reward_max": round(max(vals), 4),
               "per_run": {k: round(x, 4) for k, x in rew.items()}, "by_order": {k: round(st.mean(v), 4) for k, v in sorted(order.items())},
               "reward_first_half": round(st.mean(half[1]), 4), "reward_second_half": round(st.mean(half[2]), 4),
               "correct": sum(bool(o["success"]) for r in R.values() for o in r["outs"]), "instances": n,
               "wrong_first_half": wrong_half[1], "wrong_second_half": wrong_half[2], "wrong_by_class": cls,
               "queries_per_question": round((q_exec + q_sys) / n, 3), "executor_queries_per_question": round(q_exec / n, 3),
               "system_queries_per_question": round(q_sys / n, 3),
               "timed_out_share": round((to_exec + to_sys) / max(1, q_exec + q_sys), 4), "timed_out_executor": f"{to_exec}/{q_exec}",
               "timed_out_system": f"{to_sys}/{q_sys}", "timed_out_share_per_run": per_run_to,
               "cost_per_instance": round(sum(r["cost"] for r in R.values()) / n, 5), "cost_total": round(sum(r["cost"] for r in R.values()), 3)}
        if paths:
            row["final_paths_right_of"] = {k: acc(v) for k, v in sorted(paths.items())}
            cellp = paths.get("cell", []) + paths.get("cell_rounded", [])
            row["via_one_cell_query"] = {"share": round(len(cellp) / n, 3), "right_of": acc(cellp)}
            row["hold_for_one_cell_right_of"] = acc(held)
            row["hold_for_difference_right_of"] = acc(diff_held)
            row["with_examples"] = {"share": round(len(with_ex) / n, 3), "right_of": acc(with_ex), "without_right_of": acc(without_ex),
                                    "first_half": ex_by_half[1], "second_half": ex_by_half[2]}
            row["probes_by_kind"] = probe_kinds
            row["archive"] = arch_tot
        res[arm] = row
        print(f"\n== {arm}: {json.dumps(row)}")
    if a.base in res and a.new in res:
        common = [k for k in runs[a.new] if k in runs[a.base]]
        d = {k: round(res[a.new]["per_run"][k] - res[a.base]["per_run"][k], 4) for k in common}
        if d:
            res["diff"] = {"pairs": len(common), "mean": round(st.mean(d.values()), 4), "min": min(d.values()), "max": max(d.values()),
                           "positive": sum(x > 0 for x in d.values()), "per_pair": d}
            print("\nnew - base:", json.dumps(res["diff"]))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
