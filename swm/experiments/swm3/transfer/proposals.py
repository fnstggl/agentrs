"""Proposal-level measurement (experimenter only; free): every program a model wrote in a frozen run, re-run in the
sandbox on the examples the instance had and on its test input; compared with the test's true output, which the
EXPERIMENTER reads from the benchmark registry (the learner never sees it).

Per call: consistent (reproduces the examples), correct (consistent and right on the test input), calls a helper /
mechanism. Per family: P(consistent per call), P(correct per call), any correct proposal. Paired over families.

    proposals.py --arm A=tA_r1_p0,... --arm B=... [--state-B <final-state.json>] [--gml-C <mechs.json>] --out X
    (``--state-<label>``: the arm's loaded state, whose helper library is defined for its programs;
     ``--gml-<label>``: the arm's mechanism store, whose shown mechanisms are defined.)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402,F401

from analyze import boot_ci, sign_test  # noqa: E402
from swm2.carc.learner import extract_program  # noqa: E402
from swm2.carc.sandbox import run_programs  # noqa: E402

WORK = Path(os.environ["CARC_WORK"])


def instance_data(select: str) -> dict[str, tuple[list, list, list]]:
    """task -> (example pairs in purchase order, test input, test output)."""
    from continual_arc.configs import test_schedule
    from continual_arc.tasks import TaskRegistry
    from frozen_eval import selection
    keep = set(selection(select))
    s = test_schedule("arc2", 0, "held-out", width=1)
    reg = TaskRegistry.default()
    reg.assign_many(s.sources)
    out = {}
    for slot in s.slots:
        if slot.task_id in keep:
            test = reg.test_instance(slot.task_id, slot.instance_seed)
            cap = reg.demo_supply(slot.task_id, slot.instance_seed, test) or 8
            pairs = []
            for k in range(min(cap, 8)):
                got = reg.demos(slot.task_id, slot.instance_seed, k, 1, test)
                pairs += [[p.input, p.output] for p in got]
            out[slot.task_id] = (pairs, test.input, test.output)
    return out


def run_arm(runs: list[str], data: dict, lib: str, mlib: dict[str, str]) -> list[dict]:
    rows = []
    for run in runs:
        d = WORK / run
        recs = {json.loads(x)["step"]: json.loads(x) for x in (d / "records.jsonl").read_text().splitlines() if x.strip()}
        trace = {json.loads(x)["step"]: json.loads(x) for x in (d / "trace.jsonl").read_text().splitlines() if x.strip()}
        calls = [json.loads(x) for x in (d / "calls.jsonl").read_text().splitlines() if x.strip()]
        tagged = all("step" in (c.get("ctx") or {}) for c in calls)
        blocks = defaultdict(list)
        if tagged:
            for c in calls:
                blocks[c["ctx"]["step"]].append(c)
        else:
            i = 0
            for st in sorted(recs):
                r = recs[st]["resources"]
                n = int(r.get("llm_calls", 0) + r.get("strong_calls", 0))
                blocks[st], i = calls[i:i + n], i + n
        for st, rec in recs.items():
            task = rec["task_id"]
            pairs, tin, tout = data[task]
            npos = trace[st]["n_pos"]
            sub = pairs[:npos]
            progs, meta = [], []
            for c in blocks.get(st, []):
                prog = extract_program(c.get("reply") or "")
                first = next((m["content"] for m in c["messages"] if m["role"] == "user"), "")
                shown = re.findall(r"^- (mech\d+) \(", first, re.M) if first.startswith("MECHANISMS") else []
                extra = "\n\n".join(mlib[a] for a in shown if a in mlib)
                src = "\n\n".join(x for x in (lib, extra, prog or "") if x)
                meta.append({"strong": "opus" in (c.get("model") or ""), "has_prog": prog is not None,
                             "calls_mech": bool(prog and re.search(r"\bmech\d+_(?:apply|infer)\s*\(", prog))})
                progs.append(src if prog else "def transform(grid):\n    raise ValueError('no program')")
            res = run_programs(progs, [p[0] for p in sub] + [tin]) if progs else []
            calls_out = []
            for m, outs in zip(meta, res):
                cons = all(e is None and g == p[1] for (g, e), p in zip(outs[:npos], sub))
                g, e = outs[-1]
                calls_out.append({**m, "consistent": cons, "correct": cons and e is None and g == tout,
                                  "right_any": e is None and g == tout})
            rows.append({"run": run, "task": task, "step": st, "solved": bool(rec["solved"]), "n_pos": npos,
                         "calls": calls_out})
    return rows


def per_family(rows: list[dict]) -> dict[str, dict]:
    by = defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    out = {}
    for t, rs in by.items():
        cs = [c for r in rs for c in r["calls"] if not c["strong"]]
        out[t] = {"n_calls": len(cs), "p_consistent": sum(c["consistent"] for c in cs) / max(1, len(cs)),
                  "p_correct": sum(c["correct"] for c in cs) / max(1, len(cs)),
                  "p_right_output": sum(c["right_any"] for c in cs) / max(1, len(cs)),
                  "any_correct": float(any(c["correct"] for r in rs for c in r["calls"])),
                  "solved": sum(r["solved"] for r in rs) / len(rs),
                  "p_calls_mech": sum(c["calls_mech"] for c in cs) / max(1, len(cs)),
                  "n_strong": len(ss := [c for r in rs for c in r["calls"] if c["strong"]]),
                  "p_correct_strong": (sum(c["correct"] for c in ss) / len(ss)) if ss else 0.0,
                  "p_consistent_strong": (sum(c["consistent"] for c in ss) / len(ss)) if ss else 0.0}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", action="append", required=True)
    p.add_argument("--pair", action="append", default=[])
    p.add_argument("--select", default="D24")
    p.add_argument("--out", default="")
    a, extra = p.parse_known_args()
    opts = dict(zip(extra[::2], extra[1::2]))
    from swm2.carc.stores import CarcStores
    from swm2.gml.mechanisms import MechanismStore, library_entry
    data = instance_data(a.select)
    fams = {}
    for spec in a.arm:
        label, runs = spec.split("=", 1)
        st = opts.get(f"--state-{label}")
        lib = CarcStores(json.loads(Path(st).read_text())["stores"]).lib_source() if st else ""
        g = opts.get(f"--gml-{label}")
        mlib = {m["alias"]: library_entry(m["alias"], m["code"])
                for m in MechanismStore(json.loads(Path(g).read_text())).mechs()} if g else {}
        fams[label] = per_family(run_arm(runs.split(","), data, lib, mlib))
    keys = ["p_consistent", "p_correct", "p_right_output", "any_correct", "solved", "p_calls_mech", "n_strong",
            "p_correct_strong", "p_consistent_strong"]
    res = {"arms": {k: {m: round(sum(v[m] for v in f.values()) / len(f), 4) for m in keys} | {"families": len(f)}
                    for k, f in fams.items()}, "pairs": {}}
    for pr in a.pair:
        x, y = pr.split(":")
        common_t = sorted(set(fams[x]) & set(fams[y]))
        res["pairs"][pr] = {m: {"diff": round(sum(fams[x][t][m] - fams[y][t][m] for t in common_t) / len(common_t), 4),
                                "ci95": boot_ci([fams[x][t][m] - fams[y][t][m] for t in common_t]),
                                "sign_p": round(sign_test([fams[x][t][m] - fams[y][t][m] for t in common_t]), 4)}
                            for m in keys} | {"families": len(common_t)}
    print(json.dumps(res, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
