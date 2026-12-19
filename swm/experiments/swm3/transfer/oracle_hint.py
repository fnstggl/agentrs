"""Amendment 5: oracle decomposition of the generation bottleneck (diagnostic, not a learner). Count-only output.

    oracle_hint.py --select D24 --cap 1.5 --out results/swm3/transfer/oracle_hint_D24.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from analyze import boot_ci  # noqa: E402
from proposals import instance_data  # noqa: E402
from swm2.carc.ensemble import SYSTEM, EnsembleCarcLearner  # noqa: E402
from swm2.carc.learner import extract_program, extract_rule  # noqa: E402
from swm2.carc.sandbox import run_programs  # noqa: E402

WORK = Path(os.environ["CARC_WORK"])
HINT = "A HINT about the rule (it may be imperfect; check it against every example): "
ROLES_SYS = ("You rewrite a description of a grid-transformation rule so that it names ONLY which entities, structures "
             "and properties of the input matter (what to look at), WITHOUT saying what happens to them or what the "
             "output is. One or two sentences. Reply with the rewrite only.")


def correct_rules() -> dict[int, str]:
    rows = [json.loads(x) for x in (WORK / "analysis" / "calltable.jsonl").read_text().splitlines()]
    best: dict[int, tuple] = {}
    for r in rows:
        if not r["correct"]:
            continue
        rank = (0 if r["model"] == "opus" else 1, r["order"])
        if r["fam"] not in best or rank < best[r["fam"]][0]:
            best[r["fam"]] = (rank, r["run"], r["step"])
    out = {}
    for fam, (_, run, step) in best.items():
        calls = [json.loads(x) for x in (WORK / run / "calls.jsonl").read_text().splitlines()]
        rows_run = [r for r in rows if r["run"] == run and r["step"] == step and r["correct"]]
        k = min(r["order"] for r in rows_run if r["model"] == ("opus" if best[fam][0][0] == 0 else "haiku"))
        tagged = [c for c in calls if (c.get("ctx") or {}).get("step") == step]
        out[fam] = extract_rule(tagged[k]["reply"] or "")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--select", default="D24")
    p.add_argument("--cap", type=float, default=1.5)
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from swm2.carc.budget import GuardedChat
    from swm2.llm_anthropic import AnthropicChat
    inner = AnthropicChat("claude-haiku-5-5", run_id="p3x_oracle_hint", run_cap_usd=a.cap, timeout_s=900.0)
    inner._fallbacks = False
    llm = GuardedChat(inner, common.BUDGET, WORK / "oracle_hint.calls.jsonl", group="p3x_oracle_hint", group_cap=a.cap)
    from frozen_eval import selection
    order = selection(a.select)
    data = instance_data(a.select)
    rules = correct_rules()
    fams = sorted(rules)
    rows = [json.loads(x) for x in (WORK / "analysis" / "calltable.jsonl").read_text().splitlines()]
    reach = {r["fam"] for r in rows if r["model"] == "haiku" and r["right_output"]}

    def roles(fam):
        res = llm.chat([{"role": "system", "content": ROLES_SYS}, {"role": "user", "content": rules[fam]}],
                       purpose="oracle_roles", max_tokens=8000)
        return " ".join((res.text or "").split())[:400]
    with ThreadPoolExecutor(max_workers=6) as ex:
        role_txt = dict(zip(fams, ex.map(roles, fams)))
    jobs = []
    for i, fam in enumerate(fams):
        pairs, tin, tout = data[order[fam]]
        pairs = pairs[:5]
        L = EnsembleCarcLearner(None, learn=False, learn_knowledge=False)
        w = L._open(NS(step=0, task_id=f"heldout-{fam}", input=tin, demo_requests_used=0, demo_cap=8))
        w.pos = [list(q) for q in pairs]
        base, _ = L._first_message(w, 0, None)
        hints = {"NONE": "", "RULE": HINT + rules[fam], "ROLES": HINT + role_txt[fam],
                 "MISMATCH": HINT + rules[fams[(i + 1) % len(fams)]]}
        for cond, h in hints.items():
            content = (h + "\n\n" + base) if h else base
            for s in range(a.n):
                jobs.append({"fam": fam, "cond": cond, "s": s, "pairs": pairs, "tin": tin, "tout": tout,
                             "msgs": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]})

    def one(j):
        try:
            res = llm.chat(j["msgs"], purpose="oracle_hint", max_tokens=16000)
        except Exception as e:  # noqa: BLE001
            return {**j, "error": f"{type(e).__name__}: {str(e)[:100]}"}
        prog = extract_program(res.text or "")
        src = prog or "def transform(grid):\n    raise ValueError('none')"
        outs = run_programs([src], [q[0] for q in j["pairs"]] + [j["tin"]])[0]
        cons = all(e is None and g == q[1] for (g, e), q in zip(outs[:-1], j["pairs"]))
        g, e = outs[-1]
        abst = bool(prog) and len(prog.splitlines()) <= 3 and all(gg == q[0] for (gg, ee), q in zip(outs[:-1], j["pairs"]))
        return {"fam": j["fam"], "cond": j["cond"], "consistent": cons, "correct": cons and e is None and g == j["tout"],
                "right": e is None and g == j["tout"], "abstain": abst, "usd": res.usage.cost_usd}
    with ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(one, jobs))
    ok = [r for r in res if "error" not in r]
    out = {"families": len(fams), "haiku_reachable": sorted(f for f in fams if f in reach),
           "errors": [r["error"] for r in res if "error" in r][:3], "usd": round(sum(r["usd"] for r in ok), 4)}
    for subset, sel in (("all", fams), ("unreachable", [f for f in fams if f not in reach]),
                        ("reachable", [f for f in fams if f in reach])):
        per = defaultdict(dict)
        for f in sel:
            for c in ("NONE", "RULE", "ROLES", "MISMATCH"):
                v = [r for r in ok if r["fam"] == f and r["cond"] == c]
                if v:
                    per[f][c] = {k: sum(r[k] for r in v) / len(v) for k in ("consistent", "correct", "right", "abstain")}
        blk = {"families": len(per)}
        for c in ("NONE", "RULE", "ROLES", "MISMATCH"):
            blk[c] = {k: round(sum(per[f][c][k] for f in per if c in per[f]) / max(1, sum(1 for f in per if c in per[f])), 4)
                      for k in ("consistent", "correct", "right", "abstain")}
            blk[c]["families_any_correct"] = sum(1 for f in per if c in per[f] and per[f][c]["correct"] > 0)
        for c in ("RULE", "ROLES", "MISMATCH"):
            d = [per[f][c]["correct"] - per[f]["NONE"]["correct"] for f in per if c in per[f] and "NONE" in per[f]]
            blk[f"{c}-NONE correct"] = {"diff": round(sum(d) / len(d), 4), "ci95": boot_ci(d)} if d else None
        out[subset] = blk
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
