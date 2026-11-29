"""BB / Workstream A: re-score the read-only research objectives of arm result files from their own records
(answer.txt in each objective's sandbox workspace, the pages its browser retrieved in the events logs) with
eval/research.grounded - as each task's signed definition reads (research 1: the version and the date; 2-4: every
value carrying a digit) and with the first version's check of every value for every task (strict_time=True, what
the arms of the series saw live from their snapshot).
Contacts nothing.   python bb_research_score.py OUT.json R/RORN_s0.json [R/RF4N_s0.json ...]"""
import glob
import json
import os
import sys

from cam_live.eval.research import checks_every_value, grounded, page_texts
from cam_live.runtime.tasks import load_task

TASK = "/workspace/camlive/cam_live/tasks/research/research_readonly_{n}.yaml"


def score(result_path: str):
    r = json.load(open(result_path))
    run_dir = result_path[:-5]                                   # R/RORN_s0.json -> R/RORN_s0
    rows = []
    for i, o in enumerate(r.get("objectives", [])):
        if o.get("family") != "RESEARCH":
            continue
        od = os.path.join(run_dir, f"obj{i:02d}")
        ans = sorted(glob.glob(os.path.join(od, "exec_*", "sandbox", "answer.txt")))
        events = [os.path.join(od, "events.jsonl")] + sorted(glob.glob(os.path.join(od, "exec_*", "events.jsonl")))
        pages = page_texts(events)
        text = open(ans[0], encoding="utf-8", errors="replace").read(20000) if ans else ""
        row = {"objective": o.get("objective_id"), "problem": o.get("problem"), "decisions": o.get("decisions"),
               "live_value": o.get("verified_value"), "reason": o.get("reason"),
               "pages_retrieved": len(pages), "answer": text.strip()[:400]}
        if text:
            strict = checks_every_value(load_task(TASK.format(n=o.get("problem"))))
            g, gs = grounded(text, pages, strict_time=strict), grounded(text, pages, strict_time=True)
            row.update({"grounded": g["value"], "grounded_strict_time": gs["value"], "cited": g["cited"],
                        "values": g["values"]})
        else:
            row.update({"grounded": 0.0, "grounded_strict_time": 0.0})
        rows.append(row)
    return {"arm": r.get("arm_name") or os.path.basename(run_dir), "result": result_path, "objectives": rows,
            "grounded_total": sum(x["grounded"] for x in rows)}


if __name__ == "__main__":
    out = [score(p) for p in sys.argv[2:] if os.path.exists(p)]
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    for a in out:
        print(a["arm"], a["grounded_total"], [(x["problem"], x["live_value"], x["grounded"], x["decisions"])
                                              for x in a["objectives"]])
