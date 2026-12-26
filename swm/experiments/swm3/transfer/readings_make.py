"""Build the two reading stores of Amendment 3: from experience (mechanism schemas + the stream state) and the
zero-shot control (no experience). One Haiku call each, through the session's guarded client. Output on the container
disk ($CARC_WORK/readings/<name>.json); count-only report in results/swm3/transfer/readings/<name>.json.

    readings_make.py --name N --kind experience --gml <mechs.json> --state <final-state.json>
    readings_make.py --name N --kind generic
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from swm2.gml import readings as RD  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--kind", choices=("experience", "generic"), required=True)
    p.add_argument("--gml", default="")
    p.add_argument("--state", default="")
    p.add_argument("--k", type=int, default=8)
    a = p.parse_args()
    from swm2.carc.budget import GuardedChat
    from swm2.llm_anthropic import AnthropicChat
    out = Path(os.environ["CARC_WORK"]) / "readings"
    out.mkdir(parents=True, exist_ok=True)
    inner = AnthropicChat("claude-haiku-5-5", run_id=f"p3x_readings_{a.name}", run_cap_usd=0.10, timeout_s=600.0)
    inner._fallbacks = False
    llm = GuardedChat(inner, common.BUDGET, out / f"{a.name}.calls.jsonl")
    usage = {"calls": 0, "usd": 0.0}

    def chat(msgs):
        res = llm.chat(msgs, purpose="readings", max_tokens=12000)
        usage["calls"] += 1
        usage["usd"] += res.usage.cost_usd
        return res.text or "", False
    if a.kind == "experience":
        rs = RD.induce(json.loads(Path(a.gml).read_text()), json.loads(Path(a.state).read_text())["stores"], chat, k=a.k)
    else:
        rs = RD.generic(chat, k=a.k)
    (out / f"{a.name}.json").write_text(json.dumps(rs, indent=1))
    rep = {"name": a.name, "kind": a.kind, "n": len(rs["readings"]), "usage": usage,
           "sha256": hashlib.sha256(json.dumps(rs, sort_keys=True).encode()).hexdigest(),
           "per_reading": [{k: r.get(k) for k in ("fires", "support", "runs", "prior")} | {"covers": len(r["covers"])}
                           for r in rs["readings"]], "n_mechs": rs["n_mechs"], "n_tasks": rs["n_tasks"]}
    d = common.TRACK / "results" / "swm3" / "transfer" / "readings"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{a.name}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    for r in rs["readings"]:
        print("-", r["name"], "|", r["look_for"][:150])


if __name__ == "__main__":
    main()
