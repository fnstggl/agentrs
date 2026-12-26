"""content_info step 1: join calltable rows with the program text of their logged replies (experimenter only, free).

Output (task content: CONTAINER DISK ONLY, never the repository): $CI_SCRATCH/progs.jsonl, one row per calltable row
with the program text added (key: run, step, order -- the same block logic as transfer/calltable.py).
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, "/home/user/agentrs/swm/experiments/swm3/transfer")
import common  # noqa: E402,F401
from swm2.carc.learner import extract_program  # noqa: E402

WORK = Path(os.environ["CARC_WORK"])
OUT = Path(os.environ.get("CI_SCRATCH", "/tmp/claude-0/s/454347990715/scratchpad/ci"))


def blocks_of(run: str) -> dict[int, list]:
    d = WORK / run
    recs = {json.loads(x)["step"]: json.loads(x) for x in (d / "records.jsonl").read_text().splitlines() if x.strip()}
    calls = [json.loads(x) for x in (d / "calls.jsonl").read_text().splitlines() if x.strip()]
    blocks: dict[int, list] = {}
    if all("step" in (c.get("ctx") or {}) for c in calls):
        for c in calls:
            blocks.setdefault(c["ctx"]["step"], []).append(c)
    else:
        i = 0
        for st in sorted(recs):
            r = recs[st]["resources"]
            n = int(r.get("llm_calls", 0) + r.get("strong_calls", 0))
            blocks[st], i = calls[i:i + n], i + n
    return blocks


def main() -> None:
    rows = [json.loads(x) for x in (WORK / "analysis" / "calltable.jsonl").read_text().splitlines() if x.strip()]
    cache: dict[str, dict] = {}
    OUT.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    with (OUT / "progs.jsonl").open("w") as f:
        for r in rows:
            if r["run"] not in cache:
                cache[r["run"]] = blocks_of(r["run"])
            blk = cache[r["run"]].get(r["step"], [])
            prog = None
            if r["order"] < len(blk):
                prog = extract_program(blk[r["order"]].get("reply") or "")
            if prog and r.get("has_prog") and len(prog) == r.get("chars"):
                n_ok += 1
            keep = {k: r[k] for k in ("arm", "run", "rep", "fam", "step", "model", "round", "conv", "order", "n_avail",
                                      "consistent", "consistent_avail", "correct", "right_output", "mean_score",
                                      "test_out_key", "parse_ok", "chars", "has_prog") if k in r}
            keep["prog"] = prog
            f.write(json.dumps(keep) + "\n")
    print(len(rows), "rows;", n_ok, "programs matched by length")


if __name__ == "__main__":
    main()
