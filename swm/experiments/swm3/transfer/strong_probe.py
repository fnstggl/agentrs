"""Amendment 4: does the experienced state's prompt knowledge raise the STRONG proposer's first-reply correctness?

For each pre-registered family: the same example pairs and test input; the escalation first message built by the
unchanged EnsembleCarcLearner._first_message for (E) the experienced state and (F) the empty state; one Opus reply per
prompt; replies checked in the sandbox against the pairs and the test output (experimenter only). Count-only output.

    strong_probe.py --state <final-state.json> --select D24 --samples 2 --cap 9.0 --out results/swm3/transfer/strong_probe.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from analyze import boot_ci, sign_test  # noqa: E402
from proposals import instance_data  # noqa: E402
from swm2.carc.ensemble import SYSTEM, EnsembleCarcLearner  # noqa: E402
from swm2.carc.learner import extract_program  # noqa: E402
from swm2.carc.sandbox import run_programs  # noqa: E402


def prompt(state, pairs, test_input, task):
    L = EnsembleCarcLearner(None, learn=False, learn_knowledge=False, state=state, restore_on_reset=True)
    w = L._open(NS(step=0, task_id=task, input=test_input, demo_requests_used=0, demo_cap=8))
    w.pos = [list(p) for p in pairs]
    content, _ = L._first_message(w, L.k, None)
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}], w.lib


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--state", required=True)
    p.add_argument("--select", default="D24")
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--cap", type=float, default=9.0)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from swm2.carc.budget import GuardedChat
    from swm2.llm_anthropic import AnthropicChat
    log = Path(os.environ["CARC_WORK"]) / "strong_probe.calls.jsonl"
    inner = AnthropicChat("claude-opus-5-5", run_id="p3x_strongprobe", run_cap_usd=a.cap, timeout_s=900.0)
    inner._fallbacks = False
    llm = GuardedChat(inner, common.BUDGET, log, group="p3x_strongprobe", group_cap=a.cap)
    E = json.loads(Path(a.state).read_text())["stores"]
    data = instance_data(a.select)
    from frozen_eval import selection
    order = selection(a.select)
    jobs = []
    for s in range(a.samples):
        for i, task in enumerate(order):
            pairs, tin, tout = data[task]
            pairs = pairs[:5]
            for cond, st in (("E", E), ("F", None)):
                msgs, lib = prompt(st, pairs, tin, f"heldout-{i}")
                jobs.append({"sample": s, "fam": i, "cond": cond, "msgs": msgs, "lib": lib, "pairs": pairs,
                             "tin": tin, "tout": tout})

    def one(j):
        try:
            res = llm.chat(j["msgs"], purpose="strong_probe", max_tokens=12000)
        except Exception as e:  # noqa: BLE001
            return {**j, "error": f"{type(e).__name__}: {str(e)[:120]}"}
        prog = extract_program(res.text or "")
        src = "\n\n".join(x for x in (j["lib"], prog or "") if x) if prog else "def transform(grid):\n    raise ValueError('none')"
        outs = run_programs([src], [q[0] for q in j["pairs"]] + [j["tin"]])[0]
        cons = all(e is None and g == q[1] for (g, e), q in zip(outs[:-1], j["pairs"]))
        g, e = outs[-1]
        return {**j, "consistent": cons, "correct": cons and e is None and g == j["tout"],
                "usd": res.usage.cost_usd, "completion": res.usage.completion_tokens,
                "prompt_tokens": res.usage.prompt_tokens}
    results = []
    for s in range(a.samples):          # every family's sample s (both conditions) before sample s+1
        batch = [j for j in jobs if j["sample"] == s]
        with ThreadPoolExecutor(max_workers=6) as ex:
            results += list(ex.map(one, batch))
        if any("error" in r for r in results):
            break
    ok = [r for r in results if "error" not in r]
    fams = sorted({r["fam"] for r in ok})
    per = {}
    for f in fams:
        rs = {c: [r for r in ok if r["fam"] == f and r["cond"] == c] for c in ("E", "F")}
        if rs["E"] and rs["F"]:
            per[f] = {c: {"n": len(v), "p_correct": sum(r["correct"] for r in v) / len(v),
                          "p_consistent": sum(r["consistent"] for r in v) / len(v)} for c, v in rs.items()}
    d = [v["E"]["p_correct"] - v["F"]["p_correct"] for v in per.values()]
    dc = [v["E"]["p_consistent"] - v["F"]["p_consistent"] for v in per.values()]
    out = {"families": len(per), "replies": len(ok), "errors": [r["error"] for r in results if "error" in r][:3],
           "E": {"p_correct": round(sum(v["E"]["p_correct"] for v in per.values()) / len(per), 4),
                 "p_consistent": round(sum(v["E"]["p_consistent"] for v in per.values()) / len(per), 4)},
           "F": {"p_correct": round(sum(v["F"]["p_correct"] for v in per.values()) / len(per), 4),
                 "p_consistent": round(sum(v["F"]["p_consistent"] for v in per.values()) / len(per), 4)},
           "E-F p_correct": {"diff": round(sum(d) / len(d), 4), "ci95": boot_ci(d), "sign_p": round(sign_test(d), 4),
                             "wins": sum(x > 0 for x in d), "losses": sum(x < 0 for x in d)},
           "E-F p_consistent": {"diff": round(sum(dc) / len(dc), 4), "ci95": boot_ci(dc)},
           "usd": round(sum(r.get("usd", 0) for r in ok), 4),
           "mean_prompt_tokens": {c: round(sum(r["prompt_tokens"] for r in ok if r["cond"] == c) /
                                         max(1, sum(1 for r in ok if r["cond"] == c))) for c in ("E", "F")},
           "mean_completion_tokens": {c: round(sum(r["completion"] for r in ok if r["cond"] == c) /
                                             max(1, sum(1 for r in ok if r["cond"] == c))) for c in ("E", "F")},
           "per_family": {str(f): {c: v[c]["p_correct"] for c in ("E", "F")} for f, v in per.items()}}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "per_family"}, indent=1))


if __name__ == "__main__":
    main()
