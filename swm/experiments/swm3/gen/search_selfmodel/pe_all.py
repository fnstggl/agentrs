"""Per-proposal exactness on ALL of the family's example pairs (purchase order), for instances that ended with fewer
examples than the family supplies (experimenter-only; sandbox only). Output: $CARC_WORK/analysis/pe_all.jsonl
(numbers and ordinals only; stays on the container disk)."""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/home/user/agentrs/swm/experiments/swm3/transfer")
import common  # noqa: E402,F401
from frozen_eval import selection  # noqa: E402
from proposals import instance_data  # noqa: E402
from swm2.carc.learner import extract_program  # noqa: E402
from swm2.carc.sandbox import run_programs  # noqa: E402

WORK = Path("/home/user/carc/runs")


def main() -> None:
    P = [json.loads(x) for x in (WORK / "analysis" / "proposal_tree.jsonl").read_text().splitlines()]
    need = defaultdict(list)
    for p in P:
        if p["n_pos"] < min(p["n_pairs_known"], 5):
            need[(p["run"], p["step"])].append(p)
    order = {t: i for i, t in enumerate(selection("D24"))}
    data = {order[t]: v for t, v in instance_data("D24").items()}
    out = []
    for (run, st), L in sorted(need.items()):
        d = WORK / run
        recs = {json.loads(x)["step"]: json.loads(x) for x in (d / "records.jsonl").read_text().splitlines() if x.strip()}
        calls = [json.loads(x) for x in (d / "calls.jsonl").read_text().splitlines() if x.strip()]
        tagged = all("step" in (c.get("ctx") or {}) for c in calls)
        if tagged:
            blk = [c for c in calls if c["ctx"]["step"] == st]
        else:
            i = 0
            for s in sorted(recs):
                r = recs[s]["resources"]
                n = int(r.get("llm_calls", 0) + r.get("strong_calls", 0))
                if s == st:
                    blk = calls[i:i + n]
                    break
                i += n
        fam = L[0]["fam"]
        pairs, tin, tout = data[fam]
        pairs = pairs[:5]
        # final call index of each proposal: recompute as in proposals_tree (same order of non-forced, non-strong)
        props = []
        for k, c in enumerate(blk):
            pur = c.get("purpose") or ""
            if pur.endswith("_strong"):
                continue
            if pur.endswith("_forced"):
                for p in reversed(props):
                    if json.dumps(p[1]) == json.dumps(c["messages"][:len(p[1])]):
                        p[0] = k
                        break
                continue
            props.append([k, c["messages"]])
        srcs = []
        for p in L:
            prog = extract_program(blk[props[p["idx"]][0]].get("reply") or "")
            srcs.append(prog or "def transform(grid):\n    raise ValueError('none')")
        res = run_programs(srcs, [q[0] for q in pairs] + [tin])
        for p, outs in zip(L, res):
            pe = [e is None and g == q[1] for (g, e), q in zip(outs[:len(pairs)], pairs)]
            g, e = outs[-1]
            ok_prefix = pe[:p["n_pos"]] == p["pair_exact"]
            out.append({"run": run, "step": st, "idx": p["idx"], "pe_all": pe, "right": e is None and g == tout,
                        "match": ok_prefix and (e is None and g == tout) == p["right_output"]})
    with (WORK / "analysis" / "pe_all.jsonl").open("w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    print(len(out), "proposals re-run;", sum(o["match"] for o in out), "match the calltable on the shared prefix")


if __name__ == "__main__":
    main()
