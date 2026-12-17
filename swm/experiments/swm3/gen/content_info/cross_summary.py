"""Summarise cross.jsonl (count-only) -> swm/results/swm3/gen/content_info/cross_summary.json.

Per TARGET family (unit of inference): the best explanation any OTHER held-out family's correct program gives (as is;
best over re-fitted variants), vs the same search over control sources: inconsistent proposals of other families
(arm A) and stream programs. Counts of full explanations (every pair incl. the test pair exact), of exact pairs, and of
right test outputs; family-clustered bootstrap of max/mean adjusted scores and of correct - control differences.
"""
from __future__ import annotations

import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

SCR = Path("/tmp/claude-0/s/454347990715/scratchpad/ci")
RES = Path("/home/user/agentrs/swm/results/swm3/gen/content_info")


def boot(d: dict, n: int = 4000):
    x = list(d.values())
    if not x:
        return None
    rng = random.Random(1)
    bs = sorted(statistics.fmean(rng.choice(x) for _ in x) for _ in range(n))
    return [statistics.fmean(x), bs[int(0.025 * n)], bs[int(0.975 * n) - 1]]


def main() -> None:
    rows = [json.loads(x) for x in (SCR / "cross.jsonl").read_text().splitlines() if x.strip()]
    V = ("asis", "perm", "lit")

    def best(r, ks=V):
        return max((r[k]["adj"] for k in ks if r.get(k)), default=0.0)

    def nex(r, ks=V):
        return max((r[k]["n_exact"] for k in ks if r.get(k)), default=0)

    out = {"n_rows": len(rows), "by_kind": {}}
    per_t = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per_t[r["skind"]][r["tfam"]].append(r)
    for kind, d in per_t.items():
        rs = [r for v in d.values() for r in v]
        out["by_kind"][kind] = {
            "pairs": len(rs), "source_families": len({r["sfam"] for r in rs}), "target_families": len(d),
            "full_explanations": sum(1 for r in rs if nex(r) == r["asis"]["n"]),
            "pairs_with_any_exact_example": sum(1 for r in rs if nex(r) > 0),
            "pairs_with_best_adj_ge_0.5": sum(1 for r in rs if best(r) >= 0.5),
            "pairs_with_best_adj_ge_0.25": sum(1 for r in rs if best(r) >= 0.25),
            "mean_adj_asis": statistics.fmean(best(r, ("asis",)) for r in rs),
            "mean_adj_refit": statistics.fmean(best(r) for r in rs),
            "target_max_adj_refit": boot({t: max(best(r) for r in v) for t, v in d.items()}),
            "target_mean_adj_refit": boot({t: statistics.fmean(best(r) for r in v) for t, v in d.items()}),
            "targets_with_any_source_ge_0.5": sum(1 for v in d.values() if max(best(r) for r in v) >= 0.5),
        }
    # paired per target: correct sources vs controls (mean over sources; max over sources)
    for ctrl in ("wrong", "stream"):
        ts = sorted(set(per_t["correct"]) & set(per_t[ctrl]))
        out[f"correct_minus_{ctrl}"] = {
            "n_targets": len(ts),
            "mean_adj": boot({t: statistics.fmean(best(r) for r in per_t["correct"][t]) -
                              statistics.fmean(best(r) for r in per_t[ctrl][t]) for t in ts}),
            "max_adj": boot({t: max(best(r) for r in per_t["correct"][t]) - max(best(r) for r in per_t[ctrl][t])
                             for t in ts}),
        }
    fams_c = {r["sfam"] for r in per_t["correct"][next(iter(per_t["correct"]))]} if per_t["correct"] else set()
    # family-level pairs among held-out families (source family with a correct program x other target family)
    src_f = {r["sfam"] for v in per_t["correct"].values() for r in v}
    out["pairs_total_family_level"] = sum(1 for s in src_f for t in range(24) if t != s) + 25 * 24
    out["full_explanations"] = sum(v["full_explanations"] for k, v in out["by_kind"].items() if k in ("correct", "stream"))
    out["note"] = ("pairs_total_family_level pools held-out x held-out (this run) and stream x held-out (25 x 24, "
                   "this run); the coordinator's 22 x 24 stream x stream count is not included")
    (RES / "cross_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
