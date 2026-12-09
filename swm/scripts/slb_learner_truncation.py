"""Learner budget audit: how often a learner call used its whole token budget (reasoning ate the answer).

For every SLB run in results/slb and results/slb_chain, reads the cost ledger (completion tokens per learner call)
and the learner's own log (blocks whose update failed to parse, or notes blocks that added nothing).
Writes results/analysis/slb_learner_truncation.json. LLM-free.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAPS = {"learn_rules": None, "learn_notes": 6000, "consolidate_notes": 6000}  # learn_rules cap read from manifest


def main() -> None:
    ledger = [json.loads(x) for x in (ROOT / "results" / "cost_ledger.jsonl").open()]
    calls = collections.defaultdict(list)
    for x in ledger:
        if x.get("purpose") in ("learn_rules", "learn_notes", "consolidate", "consolidate_notes"):
            calls[(x["run_id"], x["purpose"])].append(x["completion_tokens"] / max(1, x.get("calls", 1)))
    out = {}
    for d in sorted([*(ROOT / "results" / "slb").glob("slb_*"), *(ROOT / "results" / "slb_chain").glob("slb_*")]):
        log = d / "memory" / "learning_log.jsonl"
        man = d / "manifest.json"
        if not log.exists() or not man.exists():
            continue
        m = json.loads(man.read_text())
        args = m.get("args", m)
        rid = args.get("run_id") or d.name
        method = args.get("method", "")
        recs = [json.loads(x) for x in log.open()]
        blocks = [r for r in recs if isinstance(r.get("block"), int)]
        if not blocks:
            continue
        if method.startswith("swm"):
            argv = args.get("argv") or []
            cap = int(argv[argv.index("--learn-max-tokens") + 1]) if "--learn-max-tokens" in argv else 12000
            purpose = "learn_rules"
            failed = sum(1 for r in blocks if r.get("error") == "unparseable learner output")
        elif method.startswith("notes"):
            purpose, cap = "learn_notes", 6000
            failed = sum(1 for r in blocks if not r.get("added"))
        else:
            continue
        c = calls.get((rid, purpose), [])
        out[d.name] = {"run_id": rid, "scenario": args.get("scenario", ""), "method": method,
                       "learner": args.get("learn_model", args.get("learn", "")), "token_cap": cap, "learner_calls": len(c),
                       "calls_at_cap": sum(1 for v in c if v >= cap - 1), "blocks": len(blocks),
                       "blocks_without_update": failed,
                       "share_without_update": round(failed / len(blocks), 3)}
    dst = ROOT / "results" / "analysis" / "slb_learner_truncation.json"
    dst.write_text(json.dumps(out, indent=1))
    print(f"{'run':42s} {'learner':10s} {'cap':>6s} {'calls@cap':>10s} {'no-update blocks':>17s}")
    for k, v in out.items():
        print(f"{k:42s} {v['learner']:10s} {v['token_cap']:6d} {v['calls_at_cap']:4d}/{v['learner_calls']:<5d} "
              f"{v['blocks_without_update']:6d}/{v['blocks']:<4d} ({100 * v['share_without_update']:.0f}%)")


if __name__ == "__main__":
    main()
