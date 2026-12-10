"""LM-free learner process for harness tests (byte audit, determinism, restart plumbing). Speaks the DEMO_DESIGN §6.1
Learner protocol over JSON lines on stdin/stdout. Imports nothing from the environment package.

arms:  cycle  - try the valid actions in their listed order, skipping actions already tried on this case
       prior  - first try the action most often verified correct so far, then cycle (a tiny frequency learner)
       explore - first attempt as `prior`; attempts 2-3 uniformly at random among untried actions (seeded), so
                 every action can be verified (label coverage), at a 2/9 chance per non-first-choice case
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="cycle")
    a = ap.parse_args()
    freq: Counter = Counter()
    rnd = random.Random(12345)
    for line in sys.stdin:
        m = json.loads(line)
        t = m["type"]
        out: dict = {"ok": True}
        if t == "act":
            v = m["view"]
            tried = {h["action"] for h in v["history"]}
            base = list(v["valid_actions"])
            order = sorted(base, key=lambda x: (-freq[x], base.index(x))) if a.arm in ("prior", "explore") else base
            if a.arm == "explore" and v["attempt"] > 1:
                order = [x for x in order if x not in tried]
                rnd.shuffle(order)
            out = {"action": next(x for x in order if x not in tried)}
        elif t == "observe":
            for at in m["record"]["attempts"]:
                if at["verdict"] == "correct":
                    freq[at["action"]] += 1
        elif t == "save":
            blob = json.dumps(sorted(freq.items())).encode()
            out = {"weights": {"freq.json": hashlib.sha256(blob).hexdigest()}, "memory": {}}
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()
        if t == "quit":
            break


if __name__ == "__main__":
    main()
