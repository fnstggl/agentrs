"""Free, offline coverage analysis (PREREG amendment 1): on each selected held-out family's OWN example pairs (the
pairs the learner buys, in the order it buys them), how far does prior experience reach?

  implementation level  every stored verified program of the experienced state, run AS IS (its constants fixed):
                        full reproductions (= the baseline's exact transfer), best pair_score;
  retrieval             which stored programs ``related()`` would show (grid-feature similarity >= 0.5);
  mechanism level       every mechanism schema with parameters RE-INFERRED from the new pairs: full explanations,
                        best score, schemas reaching gml_min.

Computed on the first 2 pairs (what the learner has when it tries transfer) and on all pairs. Count-only output.

    coverage.py --state <final-state.json> --gml <mechs.json> --select D24 --out results/swm3/transfer/coverage_D24.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402,F401

from swm2.carc.sandbox import run_programs  # noqa: E402
from swm2.carc.stores import CarcStores, features  # noqa: E402
from swm2.gml.mechanisms import harness, pair_score, score_pairs  # noqa: E402


def family_pairs(select: str) -> list[tuple[str, list[list]]]:
    from continual_arc.configs import test_schedule
    from continual_arc.tasks import TaskRegistry
    from frozen_eval import selection
    keep = set(selection(select))
    s = test_schedule("arc2", 0, "held-out", width=1)
    reg = TaskRegistry.default()
    reg.assign_many(s.sources)
    out = []
    for slot in s.slots:
        if slot.task_id not in keep:
            continue
        test = reg.test_instance(slot.task_id, slot.instance_seed)
        cap = reg.demo_supply(slot.task_id, slot.instance_seed, test)
        pairs = []
        for k in range(min(cap or 8, 8)):
            got = reg.demos(slot.task_id, slot.instance_seed, k, 1, test)
            if not got:
                break
            pairs += [[p.input, p.output] for p in got]
        out.append((slot.task_id, pairs))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--state", required=True)
    p.add_argument("--gml", default="")
    p.add_argument("--select", default="D24")
    p.add_argument("--gml-min", type=float, default=0.5)
    p.add_argument("--out", default="")
    a = p.parse_args()
    st = CarcStores(json.loads(Path(a.state).read_text())["stores"])
    skills = [(n, e) for n, e in st.state["skills"].items() if e["status"] == "ok"]
    mechs = list(json.loads(Path(a.gml).read_text())["mechs"].values()) if a.gml else []
    rows = []
    for i, (task, pairs) in enumerate(family_pairs(a.select)):
        row = {"family": i, "n_pairs": len(pairs)}
        for label, sub in (("p2", pairs[:2]), ("all", pairs)):
            prog = run_programs([((e.get("lib") or "") + "\n\n" + e["program"]) for _, e in skills],
                                [q[0] for q in sub]) if skills else []
            sc = [score_pairs(sub, outs) for outs in prog]
            row[f"{label}_impl_full"] = sum(1 for s in sc if s["full"])
            row[f"{label}_impl_best"] = max((s["score"] for s in sc), default=0.0)
            if mechs:
                res = run_programs([harness(m["code"], sub) for m in mechs], [q[0] for q in sub])
                ms = [score_pairs(sub, outs) for outs in res]
                row[f"{label}_mech_full"] = sum(1 for s in ms if s["full"])
                row[f"{label}_mech_best"] = max((s["score"] for s in ms), default=0.0)
                row[f"{label}_mech_above"] = sum(1 for s in ms if s["score"] >= a.gml_min)
                row[f"{label}_mech_applies"] = sum(1 for s in ms if s["applies"] and not s["err"])
        row["related_shown"] = len(st.related(features(pairs[:2]), "__none__"))
        rows.append(row)
    n = len(rows)
    agg = {"families": n, "skills": len(skills), "mechanisms": len(mechs)}
    for k in rows[0]:
        if k in ("family",):
            continue
        vals = [r[k] for r in rows]
        agg[k + "_mean"] = round(sum(vals) / n, 4)
        if k.endswith("_full") or k.endswith("_above") or k == "related_shown":
            agg[k + "_families"] = sum(1 for v in vals if v > 0)
    out = {"aggregate": agg, "per_family": rows}
    print(json.dumps(agg, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
