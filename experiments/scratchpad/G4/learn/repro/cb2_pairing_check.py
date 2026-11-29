"""G4-learn: are CB2's 'paired seeds' (docs/CB.md 9.3) paired? Compares decision 0 of every objective between the arms
EV0 / EX / EV1 of one seed (before anything learned or any evidence existed, the arms can only differ by noise):
prompt sha256, chosen operation and arguments, and the first raw backbone sample. Read-only.
Usage: python -I cb2_pairing_check.py runs/cam_live/cb/ev"""
import json, os, sys
D = sys.argv[1]
out = []
for s in (0, 1, 2):
    for o in ("obj00", "obj01"):
        row = {"seed": s, "objective": o}
        for arm in ("EV0", "EX", "EV1"):
            p = os.path.join(D, f"{arm}_s{s}", o, "decisions.jsonl")
            if not os.path.exists(p):
                continue
            r = json.loads(open(p).readline())["data"]["decision"]
            g = r["diagnostics"].get("generation", {}) or {}
            row[arm] = {"decision_id": r["decision_id"], "prompt_sha256": (g.get("prompt_sha256") or "")[:16],
                        "chosen": [r["chosen"]["operation"], json.dumps(r["chosen"]["arguments"], sort_keys=True)[:90]]}
        arms = [a for a in ("EV0", "EX", "EV1") if a in row]
        row["same_prompt_at_decision_0"] = len({row[a]["prompt_sha256"] for a in arms}) == 1
        row["same_choice_at_decision_0"] = len({json.dumps(row[a]["chosen"]) for a in arms}) == 1
        out.append(row)
exw = {}
for s in (0, 1, 2):          # EX's execution-residual weight over all its decisions (0 = EX behaves as EV0)
    ws = []
    for o in ("obj00", "obj01"):
        p = os.path.join(D, f"EX_s{s}", o, "decisions.jsonl")
        for l in (open(p) if os.path.exists(p) else []):
            pr = (json.loads(l)["data"]["decision"]["diagnostics"].get("selection", {}) or {}).get("prior_residual") or {}
            w = (pr.get("exec_weight") or {}).get("weight")
            if w is not None:
                ws.append(float(w))
    exw[s] = {"decisions": len(ws), "positive": sum(w > 0 for w in ws), "max": max(ws) if ws else None}
print(json.dumps({"rows": out, "pairs_identical_at_decision_0": sum(r["same_prompt_at_decision_0"] for r in out),
                  "same_choice_at_decision_0": sum(r["same_choice_at_decision_0"] for r in out),
                  "of": len(out), "EX_exec_residual_weight": exw}, indent=1))
