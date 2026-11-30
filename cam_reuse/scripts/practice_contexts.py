"""Self-posed practice contexts for consolidation (CAM Reuse research code; the idea is AgentEvolver's self-questioning,
reduced to its essentials): from its own records of a world the agent takes every component it has seen and poses
the practice objective "get <component> installed and healthy" (``component_objective_text``). The initial decision
context of each practice objective (empty installation, no history) is added to the consolidation contexts, so the
teacher's knowledge about every component is exercised, not only in the states the train-feature episodes visited.
No environment interaction happens here: no new facts enter; the teacher still sees only the original records.

    python practice_contexts.py --raw experience_raw.json --out practice_deploy.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import cam_reuse  # noqa: E402,F401
import lc_env  # noqa: E402

from cam_reuse.envs.servicelab import ServiceLabTask, component_objective_text  # noqa: E402
from cam_reuse.path_a.ornith_policy import OrnithPolicy  # noqa: E402  (messages() is a pure function of its inputs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeat", type=int, default=1)
    a = ap.parse_args()
    raw = json.load(open(a.raw))
    rows = []
    for w, text in raw.items():
        seen = [c for c in lc_env.NAMES if c in text]
        for c in seen:
            obs = ServiceLabTask(int(w), lc_env.FEATURE_NAMES[0]).initial_obs()
            msgs = OrnithPolicy.messages(None, component_objective_text(c), [], obs, "")
            for _ in range(a.repeat):
                rows.append({"messages": msgs, "response": "", "world": int(w), "feature": f"practice:{c}", "t": 0})
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(len(rows), "practice contexts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
