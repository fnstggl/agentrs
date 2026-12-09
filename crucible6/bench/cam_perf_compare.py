"""Compare two bench/cam_perf.py results bit for bit (WS-PERF equivalence evidence, docs/CAM_PERF.md).

    python bench/cam_perf_compare.py REF.json FAST.json [--out summary.json]

Equal means: the same per-step action hashes (every actor's physical action id at every step), the same per-update
parameter sha256, replay mismatch and KL, the same harness checkpoint sha256 at every log-spaced budget, the same
final checkpoint sha256 and the same adapter counters. Also prints the throughput ratio.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def compare(a: dict, b: dict) -> dict:
    out = {
        "steps": (a["steps"], b["steps"]),
        "actions_identical": a["act_hashes"] == b["act_hashes"],
        "updates": (a["updates"], b["updates"]),
        "update_params_identical": [x["params_sha256"] == y["params_sha256"]
                                    for x, y in zip(a["updates_detail"], b["updates_detail"])],
        "update_stats_identical": all(x == y for x, y in zip(a["updates_detail"], b["updates_detail"]))
        and len(a["updates_detail"]) == len(b["updates_detail"]),
        "harness_checkpoints_identical": [x["checkpoint_sha256"] == y["checkpoint_sha256"]
                                          for x, y in zip(a["checkpoints"], b["checkpoints"])],
        "final_checkpoint_identical": a["final_checkpoint_sha256"] == b["final_checkpoint_sha256"],
        "counters_identical": a["counters"] == b["counters"],
        "transitions": (a["transitions"], b["transitions"]),
        "transitions_per_s": (a["transitions_per_s"], b["transitions_per_s"]),
        "speedup": b["transitions_per_s"] / a["transitions_per_s"],
        "cpu_s_per_1k_transitions": (1000 * a["cpu_s"] / a["transitions"], 1000 * b["cpu_s"] / b["transitions"]),
        "peak_rss_gb": (a["peak_rss_bytes"] / 2**30, b["peak_rss_bytes"] / 2**30),
        "mismatch": [x["mismatch"] for x in a["updates_detail"]],
    }
    out["bit_identical"] = bool(out["actions_identical"] and all(out["update_params_identical"])
                                and out["update_stats_identical"] and all(out["harness_checkpoints_identical"])
                                and out["final_checkpoint_identical"] and out["counters_identical"]
                                and a["transitions"] == b["transitions"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("other")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    r = compare(json.loads(Path(a.ref).read_text()), json.loads(Path(a.other).read_text()))
    print(json.dumps(r, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1))
    return r


if __name__ == "__main__":
    main()
