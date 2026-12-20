"""Diagnostic 3 ($0): selection and ambiguity in the cached memoryless LLM runs on ConceptARC-100. Every program the
model wrote is recovered from the call logs and re-executed (sandbox) on the task's demonstrations and its 10 test
queries (evaluator-only). Per task: verified candidates, distinct test predictions among them, whether ANY verified
candidate is fully correct (best-of), whether the SELECTED one is (the run's choice = shortest verified)."""
import json, re, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, "/home/user/agentrs/swm/src")
from swm2.carc.sandbox import run_programs

T = json.loads(Path("/home/user/carc/ca100/tasks.json").read_text())
render = lambda g: "\n".join("".join(map(str, r)) for r in g)
key_of = {}
for tid, t in T.items():
    key_of.setdefault(render(t["train"][0][0]) + "|" + render(t["train"][0][1]), tid)
PY = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S)
runs = {"exp_fresh": "ca100_exp_fresh", "heldB_fresh": "ca100_heldB_fresh", "heldC_fresh": "ca100_heldC_fresh",
        "stream_ref_fresh": "ca100_stream_ref_fresh"}
cands = defaultdict(set)
for run, d in runs.items():
    p = Path(f"/home/user/carc/ca/{d}/calls.jsonl")
    if not p.exists():
        continue
    for line in p.read_text().splitlines():
        c = json.loads(line)
        user = next((m["content"] for m in c["messages"] if m["role"] == "user"), "")
        m = re.search(r"Example 1 input \(\d+x\d+\):\n(.*?)\nExample 1 output \(\d+x\d+\):\n(.*?)\n\n", user, re.S)
        if not m:
            continue
        tid = key_of.get(m.group(1).strip() + "|" + m.group(2).strip())
        progs = [b for b in PY.findall(c.get("reply") or "") if "def transform" in b]
        if tid and progs:
            cands[(run, tid)].add(progs[-1].strip())
selected = {}
for run in runs:
    p = Path(f"/home/user/carc/ca100/{run}.jsonl")
    if p.exists():
        for line in p.read_text().splitlines():
            r = json.loads(line)
            selected[(run, r["tid"])] = r

def one(item):
    (run, tid), progs = item
    t = T[tid]
    grids = [x for x, _ in t["train"]] + [x for x, _ in t["test"]]
    res = run_programs(sorted(progs), grids, wall_s=120)
    ver, preds = [], []
    for prog, out in zip(sorted(progs), res):
        demo_ok = all(e is None and g == y for (g, e), (_, y) in zip(out[:3], t["train"]))
        if demo_ok:
            test = [g for g, _ in out[3:]]
            ver.append(all(g == y for g, (_, y) in zip(test, t["test"])))
            preds.append(json.dumps(test))
    sel = selected.get((run, tid))
    return {"run": run, "tid": tid, "n_cands": len(progs), "n_verified": len(ver), "distinct_test_preds": len(set(preds)),
            "any_verified_correct": any(ver), "all_verified_correct": bool(ver) and all(ver),
            "selected_correct": bool(sel and all(sel["right"]))}
with ThreadPoolExecutor(max_workers=4) as ex:
    rows = list(ex.map(one, cands.items()))
n = len(rows)
ver = [r for r in rows if r["n_verified"]]
amb = [r for r in ver if r["distinct_test_preds"] > 1]
summ = {"task_runs": n, "with_verified_candidate": len(ver),
        "ambiguous (>=2 verified, different test outputs)": len(amb),
        "best_of_verified_correct": sum(r["any_verified_correct"] for r in rows),
        "selected_correct": sum(r["selected_correct"] for r in rows),
        "verified_but_none_correct": sum(r["n_verified"] > 0 and not r["any_verified_correct"] for r in rows),
        "no_verified_candidate": n - len(ver),
        "mean_candidates": round(sum(r["n_cands"] for r in rows) / n, 2)}
print(json.dumps(summ, indent=1))
Path("/home/user/agentrs/swm/results/swm3/hybrid/diag_selection_headroom.json").write_text(json.dumps({"summary": summ}, indent=1))
