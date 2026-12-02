"""ACCEL: markdown tables from accel_profile.py result lines (timing per phase, backbone work, verdicts, diagnosis,
alternative updates).

    python cam_live/scripts/accel_summary.py RESULTS.jsonl
"""
from __future__ import annotations

import json
import sys

PHASES = ("sample_s", "validation_before_s", "hash_probe_before_s", "collect_core_s", "collect_vjp_s", "combine_s",
          "readers_s", "step_s", "project_s", "validation_after_s", "revert_s", "hash_probe_after_s")
WORK = ("grad_texts", "grad_tokens", "deferred_texts", "vjp_texts", "vjp_tokens", "vjp_passes", "embedded_texts",
        "embedded_tokens", "logprob_calls", "logprob_tokens", "cache_restores")


def main() -> int:
    rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
    print("| variant | wall s | " + " | ".join(p.replace("_s", "") for p in PHASES) + " | peak GiB | verdict |")
    print("|---" * (len(PHASES) + 4) + "|")
    for r in rows:
        t = r.get("timing") or {}
        v = "skip" if r.get("skipped") else ("accept" if r.get("accepted") else "reject")
        print(f"| {r['variant']} | {r['wall_s']} | " + " | ".join(str(t.get(p, "")) for p in PHASES) +
              f" | {r.get('peak_gib')} | {v} |")
    print()
    print("| variant | " + " | ".join(WORK) + " |")
    print("|---" * (len(WORK) + 1) + "|")
    for r in rows:
        w = r.get("backbone_work") or {}
        print(f"| {r['variant']} | " + " | ".join(str(w.get(k, 0)) for k in WORK) + " |")
    print()
    for r in rows:
        print(f"{r['variant']}: reasons={r.get('reasons')} readers={r.get('protected_readers')} "
              f"chunks_eval={r.get('reader_chunks_evaluated')} cache_restored={r.get('embedding_cache_restored')}")
        for name, v in (r.get("by_provider") or {}).items():
            print(f"    {name}: d={v.get('paired_change'):.4g} se={v.get('paired_se'):.3g} tol={v.get('tolerance'):.3g} "
                  f"n={v.get('n_chunks')} before={v.get('validation_before'):.4g} ok={v.get('accepted')}")
        if r.get("diagnosis"):
            print("  diagnosis (first-order prediction of the held-out change):")
            for name, res in r["diagnosis"].items():
                act = (r.get("by_provider") or {}).get(name, {}).get("paired_change")
                print(f"    {name}: actual={act} " + "; ".join(
                    f"grad_last={G}: {x.get('first_order') if isinstance(x, dict) else x}"
                    + (f" (|g|={x.get('grad_norm'):.3g})" if isinstance(x, dict) and 'grad_norm' in x else "")
                    + (f" [{x.get('error')}]" if isinstance(x, dict) and 'error' in x else "")
                    for G, x in res.items()))
        if r.get("alt"):
            print("  alternative updates from the same state:")
            for k, v in r["alt"].items():
                if k == "sign_check":
                    print(f"    sign_check: {v}")
                    continue
                print(f"    {k}: accepted={v['accepted']} reasons={v['reasons']}")
                for name, b in v["by_provider"].items():
                    print(f"        {name}: d={b['d']:.4g} se={b['se']:.3g} tol={b['tol']:.3g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
