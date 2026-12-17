"""Amendment 6: can the generator supply its own focus? Stage 1: 5 distinct focus hypotheses (one call); stage 2: one
program call per hypothesis with the oracle test's ROLES wording. Compared with amendment 5's matched NONE calls.

    self_focus.py --cap 0.7 --out results/swm3/transfer/self_focus_D24.json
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
from oracle_hint import HINT, correct_rules  # noqa: E402
from proposals import instance_data  # noqa: E402
from swm2.carc.ensemble import SYSTEM, EnsembleCarcLearner  # noqa: E402
from swm2.carc.learner import extract_program  # noqa: E402
from swm2.carc.sandbox import run_programs  # noqa: E402

WORK = Path(os.environ["CARC_WORK"])
FOCUS_SYS = ("You study example pairs of ONE hidden rule that maps an input grid to an output grid (rows of digits 0-9). "
             "Do NOT state the rule. Instead propose 5 DISTINCT hypotheses about WHAT TO LOOK AT: which entities, "
             "structures and properties of the inputs and outputs matter (e.g. which objects, colours, lines, regions, "
             "counts, positions), each one or two sentences, each a genuinely different reading. Reply with a JSON list "
             "of 5 strings and nothing else.")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cap", type=float, default=0.7)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from swm2.carc.budget import GuardedChat
    from swm2.llm_anthropic import AnthropicChat
    inner = AnthropicChat("claude-haiku-5-5", run_id="p3x_self_focus", run_cap_usd=a.cap, timeout_s=900.0)
    inner._fallbacks = False
    llm = GuardedChat(inner, common.BUDGET, WORK / "self_focus.calls.jsonl", group="p3x_self_focus", group_cap=a.cap)
    from frozen_eval import selection
    order = selection("D24")
    data = instance_data("D24")
    fams = sorted(correct_rules())
    rows = [json.loads(x) for x in (WORK / "analysis" / "calltable.jsonl").read_text().splitlines()]
    reach = {r["fam"] for r in rows if r["model"] == "haiku" and r["right_output"]}
    base_msgs = {}
    for fam in fams:
        pairs, tin, tout = data[order[fam]]
        pairs = pairs[:5]
        L = EnsembleCarcLearner(None, learn=False, learn_knowledge=False)
        w = L._open(NS(step=0, task_id=f"heldout-{fam}", input=tin, demo_requests_used=0, demo_cap=8))
        w.pos = [list(q) for q in pairs]
        base_msgs[fam] = (L._first_message(w, 0, None)[0], pairs, tin, tout)
    usage = defaultdict(float)

    def stage1(fam):
        res = llm.chat([{"role": "system", "content": FOCUS_SYS},
                        {"role": "user", "content": base_msgs[fam][0]}], purpose="self_focus_s1", max_tokens=8000)
        usage["s1_usd"] += res.usage.cost_usd
        m = re.search(r"\[.*\]", res.text or "", re.S)
        try:
            hyps = [" ".join(str(x).split())[:400] for x in json.loads(m.group(0))][:5] if m else []
        except ValueError:
            hyps = []
        return fam, hyps
    with ThreadPoolExecutor(max_workers=6) as ex:
        focus = dict(ex.map(stage1, fams))
    jobs = [(fam, h) for fam in fams for h in focus[fam]]

    def stage2(job):
        fam, h = job
        content, pairs, tin, tout = base_msgs[fam]
        try:
            res = llm.chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": HINT + h + "\n\n" + content}],
                           purpose="self_focus_s2", max_tokens=16000)
        except Exception as e:  # noqa: BLE001
            return {"fam": fam, "error": f"{type(e).__name__}: {str(e)[:100]}"}
        prog = extract_program(res.text or "")
        outs = run_programs([prog or "def transform(grid):\n    raise ValueError('none')"], [q[0] for q in pairs] + [tin])[0]
        cons = all(e is None and g == q[1] for (g, e), q in zip(outs[:-1], pairs))
        g, e = outs[-1]
        return {"fam": fam, "consistent": cons, "correct": cons and e is None and g == tout, "usd": res.usage.cost_usd}
    with ThreadPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(stage2, jobs))
    ok = [r for r in res if "error" not in r]
    none = json.loads((common.TRACK / "results" / "swm3" / "transfer" / "oracle_hint_D24.json").read_text())
    # matched NONE per family: recompute from the oracle call log is not stored per family; use the oracle per-family
    # NONE rates from its calls (re-derived here from the log)
    log = [json.loads(x) for x in (WORK / "oracle_hint.calls.jsonl").read_text().splitlines()]
    out = {"families": len(fams), "stage1_hyps": sum(len(v) for v in focus.values()), "stage2_replies": len(ok),
           "errors": [r["error"] for r in res if "error" in r][:3],
           "usd": round(usage["s1_usd"] + sum(r["usd"] for r in ok), 4)}
    per = defaultdict(list)
    for r in ok:
        per[r["fam"]].append(r["correct"])
    out["per_family_selffocus"] = {str(f): round(sum(v) / len(v), 3) for f, v in per.items()}
    out["oracle_none_reference"] = {k: none[k]["NONE"] for k in ("reachable", "unreachable")}
    # matched NONE per family from the oracle log: the call whose user content IS the family's base message
    by_content = {v[0]: f for f, v in base_msgs.items()}
    none_per = defaultdict(list)
    srcs, keys = [], []
    for c in log:
        if c.get("purpose") != "oracle_hint":
            continue
        u = next((m["content"] for m in c["messages"] if m["role"] == "user"), "")
        f = by_content.get(u)
        if f is None:
            continue
        prog = extract_program(c.get("reply") or "")
        srcs.append(prog or "def transform(grid):\n    raise ValueError('none')")
        keys.append(f)
    for f, src in zip(keys, srcs):
        _, pairs, tin, tout = base_msgs[f]
        outs = run_programs([src], [q[0] for q in pairs] + [tin])[0]
        cons = all(e is None and g == q[1] for (g, e), q in zip(outs[:-1], pairs))
        g, e = outs[-1]
        none_per[f].append(cons and e is None and g == tout)
    for subset, sel in (("reachable", [f for f in fams if f in reach]), ("unreachable", [f for f in fams if f not in reach])):
        v = [sum(per[f]) / len(per[f]) for f in sel if per.get(f)]
        d = [sum(per[f]) / len(per[f]) - sum(none_per[f]) / len(none_per[f]) for f in sel if per.get(f) and none_per.get(f)]
        out[subset] = {"families": len(v), "p_correct": round(sum(v) / max(1, len(v)), 4),
                       "families_any_correct": sum(1 for f in sel if per.get(f) and any(per[f])),
                       "none_p_correct": round(sum(sum(none_per[f]) / len(none_per[f]) for f in sel if none_per.get(f))
                                               / max(1, sum(1 for f in sel if none_per.get(f))), 4),
                       "selffocus_minus_none": {"diff": round(sum(d) / len(d), 4), "ci95": boot_ci(d),
                                                "families": len(d)} if d else None}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
