"""Extract mechanism schemas (swm2.gml.extract) from a frozen CARC state: a stream's final state or an authentic
snapshot. Haiku 5.5 through the session's guarded client. Output (task content: container disk only):
$CARC_WORK/gml/<name>.json; count-only report: results/swm3/transfer/gml/<name>.json.

    gml_extract.py --name N --state <final-state.json | snapshot.json> [--cap USD] [--repairs 2]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from swm2.gml.extract import extract  # noqa: E402

_TRANSIENT = re.compile(r"HTTP (?:408|429|5\d\d)|timed? ?out|Connection|overload|InternalServerError|"
                        r"APIStatusError|APIConnectionError|rate.?limit", re.I)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--state", required=True)
    p.add_argument("--cap", type=float, default=0.60)
    p.add_argument("--repairs", type=int, default=2)
    p.add_argument("--model", default="claude-haiku-5-5")
    p.add_argument("--max-tokens", type=int, default=12000)
    a = p.parse_args()
    from swm2.llm_anthropic import AnthropicChat
    from swm2.carc.budget import GuardedChat
    out_dir = Path(os.environ["CARC_WORK"]) / "gml"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / f"{a.name}.calls.jsonl"
    inner = AnthropicChat(a.model, run_id=f"p3x_gml_extract_{a.name}", run_cap_usd=a.cap, timeout_s=900.0)
    inner._fallbacks = False
    llm = GuardedChat(inner, common.BUDGET, log_path)
    usage = {"calls": 0, "usd": 0.0, "prompt": 0, "completion": 0, "cut": 0}

    def factory():
        def chat(messages):
            for attempt in range(5):
                try:
                    res = llm.chat(messages, purpose="gml_extract", max_tokens=a.max_tokens)
                    break
                except Exception as e:  # noqa: BLE001
                    if type(e).__name__ == "BudgetExceeded" or not _TRANSIENT.search(f"{type(e).__name__} {e}"):
                        raise
                    time.sleep(6 * 2 ** attempt)
            else:
                raise RuntimeError("model call failed")
            fin = (res.raw.get("choices") or [{}])[0].get("finish_reason")
            usage["calls"] += 1
            usage["usd"] += res.usage.cost_usd
            usage["prompt"] += res.usage.prompt_tokens
            usage["completion"] += res.usage.completion_tokens
            usage["cut"] += int(fin in ("length", "max_tokens"))
            return res.text or "", fin in ("length", "max_tokens")
        return chat

    raw = json.loads(Path(a.state).read_text())
    state = raw["stores"]
    t0 = time.time()
    mstate, report = extract(state, factory, repairs=a.repairs)
    mstate["source"] = {"state_sha256": common.sha(state), "families_met": raw.get("families_met"),
                        "instances_played": raw.get("instances_played")}
    (out_dir / f"{a.name}.json").write_text(json.dumps(mstate, indent=1))
    rep = {"name": a.name, "state_sha256": common.sha(state), "families_met": raw.get("families_met"),
           "instances_played": raw.get("instances_played"),
           "mech_sha256": hashlib.sha256(json.dumps(mstate, sort_keys=True).encode()).hexdigest(),
           "usage": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in usage.items()},
           "wall_s": round(time.time() - t0), "code": common.code_hashes(["src/swm2/gml/extract.py",
                                                                          "src/swm2/gml/mechanisms.py"]),
           **report}
    d = common.TRACK / "results" / "swm3" / "transfer" / "gml"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{a.name}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("tasks", "admitted", "usage", "wall_s", "cross_full")}, indent=1))


if __name__ == "__main__":
    main()
