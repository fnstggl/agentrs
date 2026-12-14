"""experiments/swm3/arch/semgap.py [--questions F,F] [--classes name=TAG,...] [--json OUT] <base arm prefix> <new arm prefix>

Read-out of the semantic-layer arms (aggregate numbers only). An arm is the set of runs results/swm3/arch/<prefix>*/ ;
runs are paired by the suffix after the prefix. Per arm: reward mean and range over runs, correct answers, queries per
question (the environment's own count, system probes included), cost per instance, and
  * the KNOWLEDGE-ACTION GAP: the share of requests in which a system-verified entry applied to what the executor's
    last successful action read and that action went around it (read the replaced raw field, not the canonical
    one). For the new arm it is the system's own record (instances[].sem.bypassed). The base arm has no verified
    entries, so its gap is measured RETROACTIVELY against the layer the paired new run had verified and active at
    the same stream position, with the same tokenizer rule;
  * holds: fired, and what followed (changed / kept the raw field / repeated the same action), with the graded result;
  * wrong answers by class: the first of the given classes whose tag the question carries (benchmark metadata, read
    at run time from --questions and never written out), else "other".
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics as st
from pathlib import Path

from swm2.clb.semantic import SqlInterface, sql_idents

ROOT = Path(__file__).resolve().parents[3] / "results" / "swm3" / "arch"
IF = SqlInterface()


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


def layer_at(sem: dict, t: int) -> list[tuple[str, str, str]]:
    """(raw entity, raw field, canonical field) verified and active when request t began."""
    out = []
    for n, d in (sem.get("defs") or {}).items():
        for x in d["versions"]:
            if x.get("verified_t") and x["verified_t"] <= t and (x.get("ended_t") is None or x["ended_t"] > t):
                for f in x["fields"]:
                    for r in f.get("replaces", []):
                        e, _, fl = r.rpartition(".")
                        out.append(((e or x.get("base", "")).lower(), fl.lower(), f["name"].lower()))
    return out


def last_query(steps: list) -> str | None:
    last = None
    for it in steps:
        a = it["response"]["action"]
        at = IF.action_text(a) if isinstance(a, dict) else None
        if at and "ERROR" not in str(it["observation"].get("content"))[:400] and not (it["response"].get("metadata") or {}).get("probe"):
            last = at[1]
    return last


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
    # an arm prefix may contain "?" (e.g. c7?dbpre_): runs are then paired by their name with the arm token removed
    tok = {a.base: a.base.split("db")[-1].strip("_"), a.new: a.new.split("db")[-1].strip("_")} if "?" in a.base else None
    runs = {arm: {(d.name.replace(tok[arm], "", 1) if tok else d.name[len(arm):]): r
                  for d in sorted(ROOT.glob(arm + "*")) if d.is_dir() and (r := load(d))} for arm in (a.base, a.new)}
    res = {}
    for arm in (a.base, a.new):
        R = runs[arm]
        if not R:
            print(arm, "no runs")
            continue
        rew = [st.mean(float(o["reward"]) for o in r["outs"]) for r in R.values()]
        n = sum(len(r["outs"]) for r in R.values())
        gap = applied = gap_wrong = 0
        holds = {"fired": 0, "changed": 0, "kept_raw": 0, "repeated": 0, "open": 0, "right_after": 0, "wrong_after": 0, "answer_holds": 0}
        probes = 0
        cls = {c[0]: 0 for c in classes} | {"other": 0}
        views = []
        for k, r in R.items():
            sem_self = (r["art"].get("stores") or {}).get("sem")
            pair = runs[a.new].get(k)
            sem_ref = sem_self or ((pair["art"].get("stores") or {}).get("sem") if pair else None) or {}
            rows = {str(x["instance_id"]): x for x in r["art"].get("instances") or []}
            for t, o in enumerate(r["outs"], 1):
                iid = str(o["instance_id"])
                if not o["success"]:
                    tg = tags.get(iid, [])
                    cls[next((c for c, tag in classes if tag in tg), "other")] += 1
                row = (rows.get(iid) or {}).get("sem")
                if row is not None:
                    by = bool(row.get("bypassed"))
                    probes += row.get("probes", 0)
                else:
                    q = last_query(r["by"].get(iid, []))
                    ids = sql_idents(q) if q else set()
                    grp: dict[tuple[str, str], set[str]] = {}
                    for e, f, c in layer_at(sem_ref, t):
                        grp.setdefault((e, f), set()).add(c)
                    by = any(e in ids and f in ids and not (cs & ids) for (e, f), cs in grp.items())
                gap += by
                gap_wrong += by and not o["success"]
            if sem_self:
                views.append(sum(1 for d in sem_self["defs"].values() if d.get("active") is not None))
                for h in sem_self.get("holds", []):
                    holds["fired"] += 1
                    holds["answer_holds"] += h["kind"] == "answer"
                    holds[h["outcome"]] = holds.get(h["outcome"], 0) + 1
                    holds["right_after" if h.get("verdict") else "wrong_after"] += 1
        row = {"runs": len(R), "reward_mean": round(st.mean(rew), 4), "reward_min": round(min(rew), 4), "reward_max": round(max(rew), 4),
               "per_run": {k: round(x, 4) for k, x in zip(R, rew)},
               "correct": sum(bool(o["success"]) for r in R.values() for o in r["outs"]), "instances": n,
               "queries_per_question": round(sum((o.get("metadata") or {}).get("num_queries", 0) for r in R.values() for o in r["outs"]) / n, 2),
               "system_probe_queries_per_question": round(probes / n, 3),
               "cost_per_instance": round(sum(r["cost"] for r in R.values()) / n, 5), "cost_total": round(sum(r["cost"] for r in R.values()), 3),
               "gap_instances": gap, "gap_share": round(gap / n, 4), "gap_wrong": gap_wrong,
               "gap_measured": "own record" if arm == a.new else "retroactive, against the paired new run's verified layer",
               "wrong_by_class": cls, "holds": holds, "active_views_at_end": views}
        res[arm] = row
        print(f"\n== {arm}: {json.dumps(row)}")
    if a.base in res and a.new in res:
        common = [k for k in runs[a.new] if k in runs[a.base]]
        d = [res[a.new]["per_run"][k] - res[a.base]["per_run"][k] for k in common]
        if d:
            res["diff"] = {"pairs": len(common), "mean": round(st.mean(d), 4), "min": round(min(d), 4), "max": round(max(d), 4),
                           "positive": sum(x > 0 for x in d)}
            print("\nnew - base:", json.dumps(res["diff"]))
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
