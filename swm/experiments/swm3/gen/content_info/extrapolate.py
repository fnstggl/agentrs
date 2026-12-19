"""content_info (d): extrapolate the experience-scaling curves (scaling.json, family-level) with a family bootstrap.

Model: excess(k) = a + b * log2(k), excess = normalised gain of library X minus that of the byte-matched BASE library
(the generator's own wrong proposals), per target family. Reports b (per doubling of library size) and the number
of doublings needed for the excess to reach the SAME-FAMILY calibration gap (one same-family correct program vs one
other-family correct program; calibration.json), i.e. for a k-family library to carry as much information about a
new family's correct program as one sibling solution does. Also the family-level coverage bound from the cross-
explanation counts (rule of three).
"""
from __future__ import annotations

import json
import math
import random
import statistics
from pathlib import Path

RES = Path("/home/user/agentrs/swm/results/swm3/gen/content_info")


def fit(xs, ys):
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b


def main() -> None:
    sc = json.loads((RES / "scaling.json").read_text())
    cal = json.loads((RES / "calibration.json").read_text())
    gap = cal["same_fam_correct"]["ngain"][0] - cal["other_fam_correct"]["ngain"][0]
    out = {"same_family_gap_ngain": gap}
    for x, base in (("STREAM", "BASE"), ("EVAL", "BASE"), ("STREAM_N", "BASE_N"), ("STREAM", None), ("EVAL", None)):
        for metric in ("ngain", "ast10"):
            cx = sc["curves"][x]
            ks = sorted(int(k) for k in cx)
            fams = sorted(set.intersection(*[set(cx[str(k)]["_fam"]) for k in ks]))
            val = {}
            for f in fams:
                val[f] = [cx[str(k)]["_fam"][f][metric] - (sc["curves"][base][str(k)]["_fam"][f][metric] if base else 0)
                          for k in ks]
            lx = [math.log2(k) for k in ks]
            rng = random.Random(3)
            bs = []
            for _ in range(4000):
                s = [rng.choice(fams) for _ in fams]
                ys = [statistics.fmean(val[f][i] for f in s) for i in range(len(ks))]
                bs.append(fit(lx, ys))
            ys = [statistics.fmean(val[f][i] for f in fams) for i in range(len(ks))]
            a, b = fit(lx, ys)
            bb = sorted(t[1] for t in bs)
            key = f"{x}-{base}" if base else x
            rec = {"a": a, "b_per_doubling": b, "b_ci": [bb[100], bb[3899]], "at_k20": a + b * math.log2(20),
                   "n_fam": len(fams)}
            if metric == "ngain" and base:
                # doublings beyond k=20 for the excess to reach the same-family gap (if slope > 0)
                need = (gap - rec["at_k20"]) / b if b > 0 else float("inf")
                hi = (gap - rec["at_k20"]) / bb[3899] if bb[3899] > 0 else float("inf")
                rec["doublings_beyond_20_to_same_family_gap"] = need
                rec["doublings_beyond_20_at_upper_slope"] = hi
                rec["k_needed_point"] = 20 * 2 ** need if need < 60 else "> 1e18"
                rec["k_needed_at_upper_slope"] = 20 * 2 ** hi if hi < 60 else "> 1e18"
            out[f"{key}:{metric}"] = rec
    # family-level coverage from cross-explanations (0 full explanations): rule-of-three bound on q per (library
    # family, new family) pair, and the library size giving P(new family covered) = 0.5 at that bound.
    cross_p = RES / "cross_summary.json"
    if cross_p.exists():
        cs = json.loads(cross_p.read_text())
        n_pairs = cs["pairs_total_family_level"]
        q = 3.0 / n_pairs
        out["coverage"] = {"pairs_family_level": n_pairs, "full_explanations": cs["full_explanations"],
                           "q_upper95": q, "k_for_half_coverage_at_q_upper": math.log(2) / q}
    (RES / "extrapolate.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
