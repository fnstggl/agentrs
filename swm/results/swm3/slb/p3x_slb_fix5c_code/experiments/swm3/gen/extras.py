"""experiments/swm3/gen/extras.py DIR [--ledger FILE]

Descriptive additions to the frozen analyze.py report of one p3x_slb_gen_* result directory (written after the
snapshot; enters no criterion): ledger cost per run id; skills -- candidates by stage / status and kind, library at
the end of each window, skill invocations in the test rows by outcome; rulebook -- rules by class and decision,
class counts per window from the serving rows; test rows -- status counts, unfinished episodes.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--ledger", default="/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl")
    a = ap.parse_args()
    d = Path(a.dir)
    name = d.name
    out: dict = {"dir": str(d)}
    # ---- ledger
    cost: dict[str, float] = collections.defaultdict(float)
    calls: dict[str, int] = collections.defaultdict(int)
    for line in open(a.ledger):
        if name not in line:
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if str(r.get("run_id", "")).startswith(name) and r.get("provider") == "deepseek":
            cost[r["run_id"]] += float(r.get("cost_usd", 0.0))
            calls[r["run_id"]] += int(r.get("calls", 1) or 1)
    out["ledger"] = {k: {"usd": round(v, 4), "calls": calls[k]} for k, v in sorted(cost.items())}
    out["ledger_total_usd"] = round(sum(cost.values()), 4)
    # ---- test rows
    rows, status = [], collections.Counter()
    for p in sorted(glob.glob(str(d / "rows_shard*.jsonl"))):
        for line in open(p):
            r = json.loads(line)
            status[(r.get("arm"), r.get("status"))] += 1
            if r.get("status") == "ok":
                rows.append(r)
    last = {}
    for r in rows:
        last[(r["arm"], r["window"], r["ref"])] = r
    rows = list(last.values())
    out["test_status_rows"] = {f"{k[0]}:{k[1]}": v for k, v in sorted(status.items())}
    arms = sorted({r["arm"] for r in rows})
    out["test"] = {}
    for arm in arms:
        rs = [r for r in rows if r["arm"] == arm]
        e = {"n": len(rs), "unfinished": sum(1 for r in rs if not r.get("finished")),
             "stopped": dict(collections.Counter(str(r.get("stopped")) for r in rs)),
             "tasks_using_skills": sum(1 for r in rs if (r.get("skill_actions") or 0) > 0),
             "skill_invocations": {k: sum(int(r.get(f"skill_{k}") or 0) for r in rs) for k in (
                 "attempted", "succeeded", "refused_precondition", "refused_other", "postcondition_failed",
                 "failed_other", "unverified")},
             "guard_fired": sum(int(r.get("rules_guard_fired") or 0) for r in rs),
             "guard_overridden": sum(int(r.get("rules_guard_overridden") or 0) for r in rs),
             "per_window": {}}
        for w in sorted({r["window"] for r in rs}):
            ws = [r for r in rs if r["window"] == w]
            e["per_window"][f"w{w}"] = {
                "n": len(ws), "tasks_using_skills": sum(1 for r in ws if (r.get("skill_actions") or 0) > 0),
                "skill_actions": round(sum(float(r.get("skill_actions") or 0) for r in ws) / len(ws), 2),
                "rules_n": round(sum(float(r.get("rules_n") or 0) for r in ws) / len(ws), 2),
                "rules_settled": round(sum(float(r.get("rules_settled") or 0) for r in ws) / len(ws), 2),
                "rules_contradicted": round(sum(float(r.get("rules_contradicted") or 0) for r in ws) / len(ws), 2),
                "rules_tokens": round(sum(float(r.get("rules_tokens") or 0) for r in ws) / len(ws), 1)}
        out["test"][arm] = e
    # ---- skills
    out["skills"] = {}
    for p in sorted(glob.glob(str(d / "skills_auto_*.json"))):
        tag = Path(p).stem[len("skills_auto_"):]
        st = json.loads(Path(p).read_text())
        cands = list((st.get("candidates") or {}).values())
        sv = [json.loads(x) for x in open(d / f"serving_{tag}.jsonl") if x.strip()]
        lib = {}
        for r in sv:
            lb = (r.get("skills_auto") or {}).get("library")
            if lb:
                lib[f"w{r['window']}"] = lb
        adm = collections.defaultdict(list)
        for r in sv:
            for x in (r.get("skills_auto") or {}).get("admitted") or []:
                adm[f"w{r['window']}"].append([r["pos"], x])
        out["skills"][tag] = {
            "candidates": [{k: c.get(k) for k in ("key", "compiled", "route", "stage", "status", "n_instances",
                                                  "record_id", "failed_rung", "rungs", "l2_cases")}
                           | ({"failure": {k: str(v)[:300] for k, v in (c.get("failure") or {}).items()}}
                              if c.get("failure") else {}) for c in cands],
            "by_stage_status": {f"{k[0]}/{k[1]}": v for k, v in collections.Counter(
                (c.get("stage"), c.get("status")) for c in cands).items()},
            "admitted_by_kind": dict(collections.Counter(str(c.get("compiled")) for c in cands if c.get("stage") == "admitted")),
            "library_at_window_end": lib, "admitted_in_stream": dict(adm),
            "spent_usd": st.get("spent_usd"), "synth_calls": st.get("synth_calls"),
            "repair_calls": st.get("repair_calls"), "budget_exhausted": st.get("budget_exhausted")}
    # ---- rules
    out["rules"] = {}
    for p in sorted(glob.glob(str(d / "rules_*" / "rulebook.json"))):
        tag = Path(p).parent.name[len("rules_"):]
        book = json.loads(Path(p).read_text())
        rules = list((book.get("rules") or {}).values())
        hist_p = Path(p).parent / "history.jsonl"
        hist = [json.loads(x) for x in open(hist_p)] if hist_p.exists() else []
        sv_p = d / f"serving_{tag}.jsonl"
        sv = [json.loads(x) for x in open(sv_p) if x.strip()] if sv_p.exists() else []
        per_w = {}
        for r in sv:  # the rulebook in force when the last serving task of the window started
            per_w[f"w{r['window']}"] = {"rules": r.get("rules_n"), "settled": r.get("rules_settled"),
                                        "contradicted": r.get("rules_contradicted"), "tokens": r.get("rules_tokens")}
        blocks = [r["l2_block"] for r in sv if r.get("l2_block")]
        out["rules"][tag] = {
            "n_blocks": book.get("n_blocks"), "final": dict(collections.Counter(str(r.get("status")) for r in rules)),
            "final_rules": [{k: r.get(k) for k in ("id", "status", "decision_action", "decision_args", "when",
                                                   "n_matched", "n_support", "n_zero", "valid_from", "rule")}
                            for r in rules],
            "retired": len(book.get("retired") or []),
            "history_ops": dict(collections.Counter(f"{h.get('op')}{'->' + str(h.get('to')) if h.get('to') else ''}"
                                                    for h in hist)),
            "at_last_serving_task_of_window": per_w,
            "block_sessions_stopped": dict(collections.Counter(str(b.get("stopped")) for b in blocks)),
            "refused_writes": sum(int(b.get("refused") or 0) for b in blocks) if blocks and "refused" in blocks[0] else None}
    (d / "gen_extras.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
