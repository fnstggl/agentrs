"""Grade the chain-of-thought fix probes (demo/cot_probe.py) against gold and against the same items' non-thinking A*
predictions; write results/cot_probe.json."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from policydesk.gate import build  # noqa: E402
from policydesk.testsets import grade  # noqa: E402

R = os.path.join(HERE, "runs", "w0")
w, st, tests = build(0)
byid = {it["id"]: it for it in tests}
out = {}
for model in ("Qwen3-0.6B", "Qwen3-1.7B"):
    f = os.path.join(R, f"cot_oracle_{model}.jsonl")
    if not os.path.exists(f):
        continue
    nt = {json.loads(x)["id"]: json.loads(x) for x in open(os.path.join(R, f"preds_oracle_{model}.jsonl"))}
    rows = []
    f2 = os.path.join(R, f"cot2_oracle_{model}.jsonl")
    lines = list(open(f)) + (list(open(f2)) if os.path.exists(f2) else [])
    for x in lines:
        d = json.loads(x)
        it = byid[d["id"]]
        rows.append({"id": d["id"], "gold": it["gold"] if it["family"] not in ("X1", "X3") else
                     it.get("x1_true", it.get("x3_T")), "cot_pred": d["pred"],
                     "cot_correct": grade(w, it, d["pred"], st)["correct"],
                     "family": it["family"],
                     "no_think_pred_mean_rule": nt[d["id"]]["pred"] if d["id"] in nt else None,
                     "no_think_correct": grade(w, it, nt[d["id"]]["pred"], st)["correct"] if d["id"] in nt else None,
                     "think_tokens": d["think_tokens"], "think_closed": d["think_closed"],
                     "cpu_s": round(d["cpu_s"], 1)})
    out[model] = {"items": rows, "cot_acc": sum(r["cot_correct"] for r in rows) / len(rows),
                  "no_think_acc": sum(r["no_think_correct"] or 0 for r in rows) / len(rows),
                  "cpu_s_per_item": sum(r["cpu_s"] for r in rows) / len(rows), "n": len(rows)}
json.dump(out, open(os.path.join(HERE, "results", "cot_probe.json"), "w"), indent=1)
for m, d in out.items():
    print(m, "n", d["n"], "CoT acc", round(d["cot_acc"], 3), "no-think acc", round(d["no_think_acc"], 3),
          "cpu/item", round(d["cpu_s_per_item"], 1))
    for r in d["items"]:
        print("  ", r["id"], "gold", r["gold"], "| cot", r["cot_pred"], r["cot_correct"], "| no-think",
              r["no_think_pred_mean_rule"], r["no_think_correct"], "| think", r["think_tokens"], r["think_closed"])
