"""Counterfactual for the `swm_gated` condition's paired synthesis (learner.py:390-401, skill_pair_jaccard=0.3):
which successful pilot learning episodes would have found an earlier success with action-key Jaccard >= 0.3?
Pure log analysis (trajectories of results/ab_pilot_swm_s0), no LLM, no benchmark import."""
import json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "results" / "ab_pilot_swm_s0"

def action_key(name, args):  # copy of AutomationBenchAdapter.action_key (adapters/automationbench.py:159-168)
    if name != "api_fetch":
        return name
    url = str(args.get("url", "")).split("?")[0]
    url = re.sub(r"https?://", "", url)
    segs = [("{id}" if (re.search(r"\d", s) and len(s) > 3) or len(s) > 24 else s) for s in url.split("/")]
    return f"{str(args.get('method', 'GET')).upper()} {'/'.join(segs)}"

def is_write(k): return k.split(" ", 1)[0] in ("POST", "PUT", "PATCH", "DELETE")

eps = []
for p in sorted((RUN / "trajectories").glob("learn_*.json")):
    d = json.loads(p.read_text())
    keys = {action_key(s["name"], s["args"]) for s in d["steps"] if s["kind"] == "action" and s["ok"]}
    eps.append((p.stem, d["outcome"]["success"], keys))
succ = []
for name, ok, keys in eps:
    best = max([(len(keys & k2) / max(1, len(keys | k2)), n2) for n2, k2 in succ], default=(0.0, None))
    wk = {k for k in keys if is_write(k)}
    bestw = max([(len(wk & {k for k in k2 if is_write(k)}) / max(1, len(wk | {k for k in k2 if is_write(k)})), n2)
                 for n2, k2 in succ], default=(0.0, None))
    print(f"{name:70s} success={ok!s:5s} keys={len(keys):2d} writes={len(wk):2d} "
          f"best_J_prev_success={best[0]:.2f} ({best[1]}) best_write_J={bestw[0]:.2f}")
    if ok:
        succ.append((name, keys))
