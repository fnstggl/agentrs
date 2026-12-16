"""Policy-learning analysis of an SLB experiment directory (after ``run.py analyze``): Hidden / Fully Specified per
arm with paired task-bootstrap CIs, the serving learning curve by block of 12, executor turns / prompt tokens / cost
per task, learning cost per task, exploration log, and the STRUCTURE of the induced tables (kinds, features,
branches, support -- never a value, a task text or a policy text).

    python experiments/swm3/policy/analyze.py results/swm3/slb/<name> [--tag R2P_r1] [--pairs R2P-R2 R2P-R1]
"""
import argparse, glob, json, random, sys
from pathlib import Path


def boot(diffs, n=10000, seed=0):
    if not diffs:
        return None
    rng = random.Random(seed)
    m = sum(diffs) / len(diffs)
    bs = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return [round(m, 2), round(bs[int(0.025 * n)], 2), round(bs[int(0.975 * n)], 2), len(diffs)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--tag", default="R2P_r1")
    ap.add_argument("--pairs", nargs="*", default=["R2P-R2", "R2P-R1", "R2P-R0", "R2-R1"])
    a = ap.parse_args()
    out = Path(a.out)
    rows = {}
    for p in sorted(glob.glob(str(out / "rows_shard*.jsonl"))):
        for line in open(p):
            r = json.loads(line)
            if r.get("status") == "ok":
                rows[(r["arm"], r["ref"])] = r
    arms = sorted({k[0] for k in rows})
    rep = {"out": str(out), "arms": {}, "pairs": {}, "serving": {}}
    for arm in arms:
        rs = [r for (x, _), r in rows.items() if x == arm]
        d = {"n": len(rs)}
        for c in ("hidden", "fully_specified"):
            s = [r["score"] for r in rs if r["category"] == c]
            d[c] = {"n": len(s), "score": round(100 * sum(s) / max(1, len(s)), 1), "full": sum(1 for x in s if x >= 1)}
        cost = lambda r: sum(u.get("cost_usd", 0) for k, u in (r.get("usage") or {}).items() if k != "learner_total")
        d.update(exec_turns=round(sum(r.get("exec_turns") or 0 for r in rs) / len(rs), 2),
                 exec_prompt_tokens=round(sum(r.get("exec_prompt_tokens") or 0 for r in rs) / len(rs)),
                 actions=round(sum(r["actions"] for r in rs) / len(rs), 2),
                 cost_per_task=round(sum(cost(r) for r in rs) / len(rs), 5))
        rep["arms"][arm] = d
    for pr in a.pairs:
        x, y = pr.split("-")
        if x not in arms or y not in arms:
            continue
        for c in ("hidden", "fully_specified", "all"):
            diffs = [100 * (r["score"] - rows[(y, ref)]["score"]) for (arm, ref), r in rows.items()
                     if arm == x and (y, ref) in rows and (c == "all" or r["category"] == c)]
            rep["pairs"][f"{pr}:{c}"] = boot(diffs)
    for p in sorted(glob.glob(str(out / "serving_*.jsonl"))):
        sv = [json.loads(x) for x in open(p) if x.strip()]
        tag = Path(p).stem[len("serving_"):]
        blocks = [sv[i:i + 12] for i in range(0, len(sv), 12)]
        cost = lambda r, role=None: sum(u.get("cost_usd", 0) for k, u in (r.get("usage") or {}).items()
                                        if k != "learner_total" and (role is None or (k == "executor") == role))
        rep["serving"][tag] = {
            "n": len(sv), "mean": round(sum(r["score"] for r in sv) / max(1, len(sv)), 3),
            "curve_all": [round(sum(r["score"] for r in b) / len(b), 2) for b in blocks],
            "curve_hidden": [(round(sum(r["score"] for r in b if r["category"] == "hidden")
                                    / max(1, sum(1 for r in b if r["category"] == "hidden")), 2),
                              sum(1 for r in b if r["category"] == "hidden")) for b in blocks],
            "exec_cost_per_task": round(sum(cost(r, True) for r in sv) / max(1, len(sv)), 5),
            "learn_cost_per_task": round(sum(cost(r, False) for r in sv) / max(1, len(sv)), 5),
            "policy_learn_cost_per_task": round(sum((r.get("usage") or {}).get("learner_policy", {}).get("cost_usd", 0)
                                                    for r in sv) / max(1, len(sv)), 6),
            "exec_prompt_tokens": round(sum(r.get("exec_prompt_tokens") or 0 for r in sv) / max(1, len(sv))),
            "l2_stopped": {k: sum(1 for r in sv if r.get("l2") == k) for k in sorted({str(r.get("l2")) for r in sv})}}
    pol = out / f"policy_{a.tag}"
    if (pol / "tables.json").exists():
        tables = json.loads((pol / "tables.json").read_text())
        st = json.loads((pol / "state.json").read_text())
        struct = {}
        for scope, kinds in tables.items():
            for kind, t in kinds.items():
                struct[kind.split("|")[0] + "|" + "|".join(f.split("=")[0] + "=<v>" for f in kind.split("|")[1:])
                       + f"#{len(struct)}"] = {
                    "n": t["n"], "confidence": t["confidence"], "conflicts": len(t["conflicts"]),
                    "default": (t["default"] or "").split("(")[0] + ("(arg)" if "(" in (t["default"] or "") else ""),
                    "rules": [{"if": [(p["f"], p["op"], "named" if p.get("named") else "") for p in g["when"]],
                               "then": g["decision"].split("(")[0] + ("(arg)" if "(" in g["decision"] else ""),
                               "support": g["support"], "version": g.get("version")} for g in t["rules"]],
                    "avoid": [{"when": [(p["f"], p["op"]) for p in g["when"]], "not": g["decision"].split("(")[0],
                               "n": g["n"], "resolved": g.get("then") is not None} for g in t["avoid"]]}
        ex = [json.loads(x) for x in (pol / "explore.jsonl").read_text().splitlines()] if (pol / "explore.jsonl").exists() else []
        served = [json.loads(x) for x in (pol / "served.jsonl").read_text().splitlines()] if (pol / "served.jsonl").exists() else []
        rep["policy"] = {
            "tables": struct,
            "exploration": {"offered_or_logged": len(ex), "novel": sum(1 for e in ex if e["novel"]),
                            "novel_full": sum(1 for e in ex if e["novel"] and e["score"] >= 1),
                            "repeat_of_failed": sum(1 for e in ex if not e["novel"]),
                            "mean_score_exploratory": round(sum(e["score"] for e in ex) / max(1, len(ex)), 3)},
            "llm": {"calls": st.get("llm", {}).get("calls"),
                    "proposals": {s: sum(1 for p in st.get("proposals", []) if p.get("status") == s)
                                  for s in ("accepted", "confirmed", "refuted", "rejected")}},
            "versions_bumped": {k: v for k, v in st.get("versions", {}).items() if v > 1}, "cuts": len(st.get("cuts", [])),
            "served": {"episodes": len(served), "states": {s: sum(1 for x in served if x.get("state") == s)
                                                           for s in sorted({str(x.get("state")) for x in served})},
                       "mean_tokens": round(sum(x.get("tokens") or 0 for x in served) / max(1, len(served)), 1)}}
    (out / "policy_analysis.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


main()
