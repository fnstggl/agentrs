"""North-star view: cost per new task when the CPU learner answers first and the frozen LLM (memoryless) answers only
the tasks the learner cannot.

Router at checkpoint E, wake budget B: if the learner finds a demo-consistent program, its selected program answers
(no model call); otherwise the memoryless LLM solver's answer (measured once per task, ca100.py solve) is used.
Per task we report the LLM spend, CPU seconds, and whether all 10 test queries are right. The memoryless line is the
LLM alone on every task. Counts only are written (results/swm3/hybrid/ws_router.json).

    python ws_router.py --run main --ckpts 0,8,16,32,64,128,256,512,1071 --budgets 5000,20000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

WS = Path("/home/user/carc/ws")
CA = Path("/home/user/carc/ca100")
RES = Path(__file__).resolve().parents[3] / "results" / "swm3" / "hybrid"


def rows(p: Path) -> list:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--ckpts", default="0,8,16,32,64,128,256,512,1071")
    ap.add_argument("--budgets", default="5000,20000")
    ap.add_argument("--tag", default="full")
    a = ap.parse_args()
    out = {}
    for split in ("EVAL_B", "EVAL_C"):
        llm = {r["tid"]: r for r in rows(CA / f"ws_memless_{split}.jsonl")}
        n = len(llm)
        mem = {"n": n, "correct": sum(all(r["right"]) for r in llm.values()),
               "usd_per_task": sum(r["usd"] for r in llm.values()) / n,
               "calls_per_task": sum(r["calls"] for r in llm.values()) / n}
        out[f"{split}|memoryless_llm"] = mem
        for B in (int(b) for b in a.budgets.split(",")):
            for E in (int(e) for e in a.ckpts.split(",")):
                p = WS / a.run / f"eval_E{E}_{split}_B{B}_{a.tag}.jsonl"
                if not p.exists():
                    continue
                L = {r["tid"]: r for r in rows(p)}
                ids = [t for t in L if t in llm]
                claimed = [t for t in ids if L[t]["solved"]]
                right = sum((L[t]["correct_all"] if t in claimed else all(llm[t]["right"])) for t in ids)
                usd = sum(llm[t]["usd"] for t in ids if t not in claimed)
                out[f"{split}|{a.run}|E{E}|B{B}"] = {
                    "n": len(ids), "claimed_by_learner": len(claimed),
                    "learner_correct_of_claimed": sum(L[t]["correct_all"] for t in claimed),
                    "llm_correct_on_claimed": sum(all(llm[t]["right"]) for t in claimed),
                    "router_correct": right, "llm_usd_per_task": usd / len(ids),
                    "llm_calls_per_task": sum(llm[t]["calls"] for t in ids if t not in claimed) / len(ids),
                    "learner_cpu_s_per_task": sum(L[t]["cpu"] for t in ids) / len(ids)}
    RES.mkdir(parents=True, exist_ok=True)
    p = RES / "ws_router.json"
    prev = json.loads(p.read_text()) if p.exists() else {}
    prev.update(out)
    p.write_text(json.dumps(prev, indent=1, sort_keys=True))
    for k, v in out.items():
        print(k, json.dumps({kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in v.items()}))


if __name__ == "__main__":
    main()
