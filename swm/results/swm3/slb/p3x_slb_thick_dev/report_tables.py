"""Tables of a thick-skills run from its out directory (summary.json, rows, serving rows, skills_report.json,
skills_auto_S_r1.json) and the track ledger. No task text.

    python results/swm3/slb/p3x_slb_thick_dev/report_tables.py results/swm3/slb/p3x_slb_thick_m1 [...]
"""
import json
import sys
from pathlib import Path

LEDGER = Path("/Users/beckettzahedi/Projects/agentrs/swm/results/cost_ledger.jsonl")


def jl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()] if Path(p).exists() else []


def main(outs):
    spend = {}
    for line in LEDGER.read_text().splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        rid = str(d.get("run_id") or "")
        if "p3x_slb_thick" in rid:
            spend[rid] = spend.get(rid, 0.0) + float(d.get("cost_usd") or 0)
    for out in map(Path, outs):
        print(f"\n===== {out.name} =====")
        s = json.loads((out / "summary.json").read_text())
        keys = ("n_test", "score_all", "own_actions", "skill_actions", "probe_actions", "actions", "skill_share",
                "exec_turns", "exec_prompt_tokens", "cost_per_task_usd", "tasks_using_skills", "skill_surface_tokens")
        print("arm  " + "  ".join(keys))
        for arm in ("S", "N"):
            v = s["per_arm"].get(arm) or {}
            print(arm, "  ", "  ".join(str(v.get(k)) for k in keys))
        print("S invocations", (s["per_arm"].get("S") or {}).get("skill_invocations"))
        print("non-ok rows", s.get("non_ok_rows"))
        pu, pp, rel = s["paired_diff_use_task_cluster_ci95"], s["paired_diff_points_task_cluster_ci95"], \
            s["paired_rel_own_actions_ci95"]
        print("PAIRED (S - N) [mean, lo, hi, n]:")
        for k, v in sorted(pu.items()):
            x, y = k.split(":")[0].split("-")
            if v and x == "N":
                print("  ", k.split(":")[1], [round(-v[0], 4), round(-v[2], 4), round(-v[1], 4), v[3]])
            elif v:
                print("  ", k.split(":")[1], v)
        print("   own_actions relative (S/N - 1)", rel.get("S-N:own_actions_rel"))
        for k, v in sorted(pp.items()):
            if v and k.startswith("N-S"):
                print("   score points", k.split(":")[1], [round(-v[0], 2), round(-v[2], 2), round(-v[1], 2), v[3]])
            elif v:
                print("   score points", k, v)
        rep = json.loads((out / "skills_report.json").read_text())["streams"].get("S_r1") or {}
        print("SERVING CURVE (blocks of", json.loads((out / "skills_report.json").read_text()).get("block"), ")")
        for c in rep.get("curve") or []:
            print("  ", c["tasks"], "own", c["own_actions"], "skill", c["skill_actions"], "probe", c["probe_actions"],
                  "share", c["skill_share"], "using", c["tasks_using_skills"], "att/succ", c["attempted"],
                  c["succeeded"], "refused", c["refused_precondition"], c["refused_other"], "failed",
                  c["postcondition_failed"], c["failed_other"], "turns", c["turns"], "ptok", c["prompt_tokens"],
                  "cost", c["cost_per_task"], "score", c["score"])
        st_p = out / "skills_auto_S_r1.json"
        if st_p.exists():
            st = json.loads(st_p.read_text())
            print("CANDIDATES")
            for k, c in st["candidates"].items():
                print("  ", k[:80], "|", c.get("compiled") or "model", c.get("stage"), c.get("status"),
                      c.get("record_id"), "inst", c.get("n_instances"), "thick", c.get("thickness"), "rungs",
                      c.get("rungs"), (c.get("failure") or {}).get("code"),
                      str((c.get("failure") or {}).get("message") or "")[:200],
                      "attempt:" + json.dumps(c.get("superseded_attempt")) if c.get("superseded_attempt") else "")
            print("   synth_calls", st.get("synth_calls"), "repair_calls", st.get("repair_calls"), "spent",
                  st.get("spent_usd"))
        sv = jl(out / "serving_S_r1.jsonl")
        print("serving n", len(sv), "mean score", round(sum(r["score"] for r in sv) / max(1, len(sv)), 3))
        print("serving own by task:", " ".join(str(r.get("own_actions")) for r in sv))
        print("serving skill by task:", " ".join(str(r.get("skill_actions")) for r in sv))
        rows = [r for r in jl(out / "rows_shard0.jsonl") if r.get("status") == "ok"]
        for arm in ("S", "N"):
            rs = sorted([r for r in rows if r["arm"] == arm], key=lambda r: r["ref"])
            print(arm, "test scores", "".join(str(int(r["score"])) for r in rs))
            print(arm, "test own   ", " ".join(str(r["own_actions"]) for r in rs))
        print("ledger:", {k: round(v, 4) for k, v in sorted(spend.items()) if out.name in k})
    print("\nLEDGER TOTAL (p3x_slb_thick_*):", round(sum(spend.values()), 4), {k: round(v, 4) for k, v in sorted(spend.items())})


if __name__ == "__main__":
    main(sys.argv[1:])
