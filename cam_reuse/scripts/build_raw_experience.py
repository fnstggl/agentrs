"""Raw-trajectory "experience": each world's earlier episodes written out verbatim (action -> environment response,
then the final result), no extraction. Used (a) in context as the raw written-memory control and (b) as the teacher
context of the same OEL consolidation, to compare consolidating extracted knowledge against raw trajectories.

    python build_raw_experience.py --rounds DIR/rounds.jsonl --features train --out experience_raw.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from cam_reuse.path_a.ornith_policy import parse_call  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", required=True, nargs="+")
    ap.add_argument("--features", default="train")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from cam_reuse.envs.servicelab import TEST_FEATURES, TRAIN_FEATURES, action_text
    keep = set(TRAIN_FEATURES) if a.features == "train" else set(TEST_FEATURES) if a.features == "test" else None
    eps = defaultdict(list)
    for path in a.rounds:
        for ln in open(path):
            r = json.loads(ln)
            if keep is None or r["feature"] in keep:
                eps[int(r["world"])].append(r)
    for w in eps:
        eps[w].sort(key=lambda r: r["index"])
    out = {}
    for w, rs in sorted(eps.items()):
        parts = []
        for k, r in enumerate(rs):
            lines = [f"Attempt {k + 1} (objective: get '{r['feature']}' working):"]
            rounds = r["rounds"]
            for j, (obs_before, resp) in enumerate(rounds):
                c = parse_call(resp)
                act = action_text(c["name"], c["arguments"]) if c and c.get("name") in ("inspect", "install") and \
                    "component" in c.get("arguments", {}) and (c["name"] == "inspect" or "variant" in c["arguments"]) \
                    else "(invalid action)"
                nxt = rounds[j + 1][0] if j + 1 < len(rounds) else "(see result)"
                lines.append(f"- {act} -> {nxt}")
            lines.append(r["final_feedback"])
            parts.append("\n".join(lines))
        out[str(w)] = "Earlier attempts in this environment (raw records):\n\n" + "\n\n".join(parts)
    json.dump(out, open(a.out, "w"), indent=1)
    print({w: len(v) for w, v in out.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
