"""Cross-examination: identify the seed program shown in every restart ("A program written earlier ...") and how many
of the held examples it reproduces (experimenter-only; no sandbox needed: the seed is matched to an earlier logged
proposal of the same instance). Output: $CARC_WORK/analysis/seeds.jsonl (numbers only; stays on the container disk)."""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, "/home/user/agentrs/swm/src")
from swm2.carc.learner import extract_program  # noqa: E402

WORK = Path("/home/user/carc/runs")


def main() -> None:
    P = [json.loads(x) for x in (WORK / "analysis" / "proposal_tree.jsonl").read_text().splitlines()]
    pe = {(o["run"], o["step"], o["idx"]): o["pe_all"] for o in
          (json.loads(x) for x in (WORK / "analysis" / "pe_all.jsonl").read_text().splitlines())}
    inst = defaultdict(list)
    for p in P:
        inst[(p["run"], p["step"])].append(p)
    need = {k for k, L in inst.items() if any(p["old_prog"] for p in L)}
    out = []
    for run in sorted({k[0] for k in need}):
        d = WORK / run
        recs = {json.loads(x)["step"]: json.loads(x) for x in (d / "records.jsonl").read_text().splitlines() if x.strip()}
        calls = [json.loads(x) for x in (d / "calls.jsonl").read_text().splitlines() if x.strip()]
        tagged = all("step" in (c.get("ctx") or {}) for c in calls)
        blocks = {}
        if tagged:
            for c in calls:
                blocks.setdefault(c["ctx"]["step"], []).append(c)
        else:
            i = 0
            for s in sorted(recs):
                r = recs[s]["resources"]
                n = int(r.get("llm_calls", 0) + r.get("strong_calls", 0))
                blocks[s], i = calls[i:i + n], i + n
        for st in sorted(s for (r_, s) in need if r_ == run):
            blk = blocks[st]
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
            progs = [(extract_program(blk[k].get("reply") or "") or "").strip() for k, _ in props]
            L = sorted(inst[(run, st)], key=lambda p: p["idx"])
            for p in L:
                if not p["old_prog"]:
                    continue
                first = [m["content"] for m in props[p["idx"]][1] if m["role"] == "user"][0]
                m = re.search(r"A program written earlier for this same rule.*?```python\n(.*?)\n```", first, re.S)
                seed = m.group(1).strip() if m else ""
                match = [q for q in L if q["idx"] < p["idx"] and progs[q["idx"]] and
                         (progs[q["idx"]] == seed or progs[q["idx"]].startswith(seed[:400]))]
                if not match:
                    out.append({"run": run, "step": st, "idx": p["idx"], "seed_found": False})
                    continue
                q = match[-1]
                spe = pe.get((run, st, q["idx"]), q["pair_exact"])
                out.append({"run": run, "step": st, "idx": p["idx"], "seed_found": True, "seed_idx": q["idx"],
                            "seed_pass_old": sum(spe[:q["n_held"]]), "seed_n_old": q["n_held"],
                            "seed_pass_now": sum(spe[:p["n_held"]]), "n_now": p["n_held"],
                            "seed_right": q["right_output"]})
    with (WORK / "analysis" / "seeds.jsonl").open("w") as f:
        for o in out:
            f.write(json.dumps(o) + "\n")
    from collections import Counter
    print(len(out), "restarts;", Counter((o.get("seed_found"), o.get("seed_pass_old"), o.get("seed_n_old"),
                                          o.get("seed_pass_now"), o.get("n_now")) for o in out))


if __name__ == "__main__":
    main()
