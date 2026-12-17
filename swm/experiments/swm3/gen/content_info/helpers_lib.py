"""content_info (b, helpers): information the 24 stored HELPERS (knowledge.helpers of the f200r final state) carry about
a new family's correct program, vs byte-matched BASE (the generator's own wrong proposals of other families) and STREAM
programs. Also: share of correct programs that contain a helper's body (alpha-normalised sub-tree of >= 10 nodes).
"""
from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compress as C  # noqa: E402


def main() -> None:
    rows, targets, eval_unit, base_pool, stream, helpers, std = C.load()
    nb = sum(len(h) + 2 for h in helpers) - 2
    per = {"HELPERS": {}, "BASE": {}, "STREAM": {}}
    uses = {}
    hsub = C.lib_sub_of(helpers)
    for f, ts in targets.items():
        vals = {k: [] for k in per}
        for t in ts:
            p = t["ctext"]
            for d in range(8):
                r = random.Random(d * 31 + f)
                bu = []
                for g in base_pool:
                    if g != f and base_pool[g]:
                        bu += r.sample(base_pool[g], min(2, len(base_pool[g])))
                libs = {"HELPERS": ("\n\n".join(helpers), helpers), "BASE": C.build(bu, nb, random.Random(d)),
                        "STREAM": C.build(stream, nb, random.Random(d))}
                for k, L in libs.items():
                    m = C.measure(p, L[0], C.lib_sub_of(L[1]))
                    vals[k].append(m)
        for k in per:
            per[k][f] = {m: statistics.fmean(x[m] for x in vals[k] if x[m] is not None) for m in ("ngain", "ast10", "ast20")}
        uses[f] = max(1.0 if (C.unit_sub(t["ctext"], 10) & hsub[10]) else 0.0 for t in ts)
    out = {"helpers_bytes": nb, "n_fam": len(per["HELPERS"]),
           **{k: {m: C.boot({f: v[m] for f, v in d.items()}) for m in ("ngain", "ast10", "ast20")} for k, d in per.items()},
           "HELPERS-BASE": {m: C.boot({f: per["HELPERS"][f][m] - per["BASE"][f][m] for f in per["HELPERS"]}) for m in ("ngain", "ast10", "ast20")},
           "share_fams_correct_prog_shares_a_10node_subtree_with_a_helper": statistics.fmean(uses.values())}
    (C.RES / "helpers_lib.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items()}, indent=0))


if __name__ == "__main__":
    main()
