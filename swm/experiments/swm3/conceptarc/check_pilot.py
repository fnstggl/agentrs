"""Hypothesis C2 pilot: is a NARROW check call ("is this verified program the intended rule? YES, or fix it") much
cheaper than generation, and does it catch wrong candidates? Candidates: the verified programs of val_fresh_r0
(their test correctness is known to the analysis only). Low effort. Counts only -> results/.../check_pilot.json."""
import json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer"))
os.environ.setdefault("CA_EFFORT", "low")
import common  # noqa
import data as D
from run_ca import make_chat
from swm2.cl.solve import SYSTEM, task_text, check, program_of

ASK = ("A program was proposed for this puzzle. It reproduces every example exactly:\n```python\n{prog}\n```\n"
       "Decide whether it applies the intended rule to the TEST inputs too (look at what the test inputs contain that "
       "the examples do not). If it does, reply with exactly YES. If it does not, reply with a corrected program in "
       "one ```python block.")
cands = {}
for l in open("/home/user/carc/ca/val_fresh_r0/full.jsonl"):
    d = json.loads(l); r = d["rec"]
    if r.get("path") == "llm" and r.get("verified"):
        cands[d["tid"]] = r
chat = make_chat("check_pilot")

def one(tid):
    t = D.load(tid); r = cands[tid]
    tests, truths = [x for x, _ in t["test"]], [y for _, y in t["test"]]
    cand_right = [bool(p) and p[0] == y for p, y in zip(r["preds"], truths)]
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task_text(t["train"], tests) + "\n\n" + ASK.format(prog=r["program"])}]
    res = chat(msgs, max_tokens=12000)
    text = res.text or ""
    yes = text.strip().upper().startswith("YES") and "```" not in text
    fix_right = None
    if not yes:
        prog = program_of(text)
        if prog:
            c = check("", prog, t["train"], tests)
            fix_right = [c["ok"] and g == y for g, y in zip(c["test"], truths)]
    return {"tid": tid, "cand_right_all": all(cand_right), "yes": yes, "fix_right_all": all(fix_right) if fix_right else None,
            "out_tokens": res.usage.completion_tokens, "usd": res.usage.cost_usd}

with ThreadPoolExecutor(max_workers=6) as ex:
    rows = list(ex.map(one, sorted(cands)))
n = len(rows)
good = [r for r in rows if r["cand_right_all"]]; bad = [r for r in rows if not r["cand_right_all"]]
out = {"n": n, "mean_out_tokens": round(sum(r["out_tokens"] for r in rows) / n), "mean_usd": round(sum(r["usd"] for r in rows) / n, 5),
       "right_candidates": len(good), "wrong_candidates": len(bad),
       "YES_on_right": sum(r["yes"] for r in good), "YES_on_wrong": sum(r["yes"] for r in bad),
       "fixes_on_wrong_that_are_right": sum(1 for r in bad if r["fix_right_all"]),
       "precision_of_YES": round(sum(r["yes"] and r["cand_right_all"] for r in rows) / max(1, sum(r["yes"] for r in rows)), 3)}
print(json.dumps(out, indent=1))
json.dump(out, open(Path(__file__).resolve().parents[3] / "results/swm3/conceptarc/check_pilot.json", "w"), indent=1)
