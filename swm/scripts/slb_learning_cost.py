"""Learning cost and memory size per ServeLearnBench run, from the learner's own log (one line per learned block).

For each run: total learning spend (sum of learn_cost_usd over blocks, each block counted once even for runs resumed
with replay), the mean learning spend per block in the first and last third of the stream (F6), and the injected
context size at the end of each third (F7). Writes nothing; prints a table and, with --json, a JSON object.

  python3 swm/scripts/slb_learning_cost.py slb_b1_swm_s0 slb_b1_notesc_s0 ... [--json out.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def blocks(run: str) -> list[dict]:
    for base in ("slb", "slb_chain"):
        p = ROOT / "results" / base / run / "memory" / "learning_log.jsonl"
        if p.exists():
            return [x for x in (json.loads(s) for s in p.read_text().splitlines() if s.strip())
                    if isinstance(x.get("block"), int)]
    return []


def summarise(run: str) -> dict:
    b = blocks(run)
    n = len(b)
    if not n:
        return {"run": run, "blocks": 0}
    k = max(1, n // 3)
    first, last = b[:k], b[-k:]
    cost = [x.get("learn_cost_usd", 0) or 0 for x in b]
    ctx = [x.get("context_tokens", 0) or 0 for x in b]
    return {"run": run, "blocks": n, "learn_usd": round(sum(cost), 4),
            "per_block_first_third": round(sum(cost[:k]) / k, 5), "per_block_last_third": round(sum(cost[-k:]) / k, 5),
            "ctx_tokens_at_thirds": [ctx[k - 1], ctx[min(n - 1, 2 * k - 1)], ctx[-1]],
            "ctx_tokens_max": max(ctx), "errors_logged": None}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    out = [summarise(r) for r in a.runs]
    for s in out:
        if not s["blocks"]:
            print(f"{s['run']:<34} no learning log")
            continue
        ch = (s["per_block_last_third"] / s["per_block_first_third"] - 1) * 100 if s["per_block_first_third"] else 0
        print(f"{s['run']:<34} blocks {s['blocks']:>3}  learn ${s['learn_usd']:.4f}  per block first/last third "
              f"${s['per_block_first_third']:.5f} / ${s['per_block_last_third']:.5f} ({ch:+.0f}%)  "
              f"ctx tokens at thirds {s['ctx_tokens_at_thirds']} (max {s['ctx_tokens_max']})")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
