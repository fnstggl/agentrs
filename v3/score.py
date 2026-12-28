"""Reduce predeclared paired experiments. Python 3.9+ with standard library only.

    python -B test_score.py --fixture acquisition /tmp/demo
    python -B score.py /tmp/demo/PLAN.json /tmp/demo/ROWS.jsonl

Run the fixture with recursion for a second example. Freeze the original plan
before collecting data. Each row scores one arm on the same held-out query
set as all other arms for this unit. Loss is absolute and lower is better. Use a common scale across families.
Cost is cumulative through that arm, including search, failures and replay.
The plan supplies one common cap, not an assertion of equal expenditure.

Acquisition: start identifies the eight-example fork on active8 and its
continuations. Replay uses only those eight examples. Noedit freezes topology
while adapting weights and hypothesis beliefs. Fixed is an independently
refitted fixed topology under the same cap. Baseline is the strongest
conventional procedure selected on development data, locked before testing.
Recursion: seed identifies lineage. Cross-test generations 2 and 3 on the
same fresh target and researcher with identical starting memory. Practised
receives equivalent experience without recursive edits. Noedit is the
untouched target, frozen uses the original improver. Charge prior work.

Checks declared pairing and arithmetic. Cannot authenticate a freeze, traces,
unseen families, actual resource use, treatment semantics or independence.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
import sys

DISTINCT = {"active8": 8, "baseline8": 8, "active32": 32, "baseline32": 32,
            "replay32": 8, "restart32": 32, "noedit32": 32, "fixed32": 32}
RECUR = ("live", "frozen", "practised", "noedit")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def parse(raw):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate JSON field")
        return obj

    def invalid(s):
        raise ValueError("non-finite JSON number " + s)

    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


def field(obj, key):
    value = obj[key]
    require(isinstance(value, str) and value and value == value.strip(), f"invalid {key}")
    return value


def number(obj, key):
    value = obj[key]
    require(type(value) in (float, int) and math.isfinite(value), f"invalid {key}")
    return value


def unit(obj):
    seed = obj["seed"]
    require(type(seed) is int and seed >= 0, "invalid seed")
    return field(obj, "family"), field(obj, "task"), seed


def read_rows(plan, rows):
    run, mode = field(plan, "run"), field(plan, "mode")
    field(plan, "cost_unit")
    cap = number(plan, "budget")
    require(cap > 0, "nonpositive budget")
    require(mode in ("acquisition", "recursion"), "unknown mode")
    is_rec = mode == "recursion"
    arms = RECUR if is_rec else DISTINCT
    gens = (2, 3) if is_rec else (0,)
    expected = {(g, a) for g in gens for a in arms}
    queries, owners, grouped = {}, {}, {}
    require(isinstance(plan["units"], list) and plan["units"], "empty plan")
    for u in plan["units"]:
        k, q = unit(u), field(u, "query")
        require(k not in queries, f"duplicate planned unit {k}")
        require(owners.setdefault(q, k[:2]) == k[:2], "query reused across tasks")
        queries[k], grouped[k] = q, {}

    for i, r in enumerate(rows, 1):
        k, a = unit(r), field(r, "arm")
        g = r.get("generation", 0)
        require(type(g) is int and (g, a) in expected, f"unexpected arm/generation row {i}")
        require(field(r, "run") == run and field(r, "query") == queries.get(k),
                f"unplanned unit, run or query row {i}")
        require((g, a) not in grouped[k], f"duplicate result {k} {g} {a}")
        number(r, "loss")
        require(0 < number(r, "cost") <= cap, f"invalid or over-budget cost row {i}")
        field(r, "start")
        if is_rec:
            field(r, "memory")
        else:
            require(type(r["distinct"]) is int and r["distinct"] == DISTINCT[a],
                    f"wrong evidence count row {i}")
        grouped[k][g, a] = r

    for k, group in grouped.items():
        missing = expected.difference(group)
        require(not missing, f"missing rows for {k} {sorted(missing)}")
        if is_rec:
            for key in ("start", "memory"):
                require(len({r[key] for r in group.values()}) == 1, f"unpaired {key} {k}")
        else:
            base = group[0, "active8"]
            for a in ("active32", "replay32", "noedit32"):
                require(group[0, a]["start"] == base["start"], f"wrong fork {k} {a}")
                require(group[0, a]["cost"] >= base["cost"], f"missing prefix cost {k} {a}")
    return grouped


def contrasts(loss, mode):
    if mode == "acquisition":
        a, b = loss["active8"], loss["active32"]
        u, v = loss["baseline8"], loss["baseline32"]
        return {"active_progress": a - b, "baseline_progress": u - v,
                "edge8": u - a, "edge32": v - b,
                "extra_progress": (a - b) - (u - v),
                "information_over_replay": loss["replay32"] - b,
                "vs_restart": loss["restart32"] - b,
                "vs_frozen_topology": loss["noedit32"] - b,
                "vs_refit_fixed": loss["fixed32"] - b}

    result = {}
    for g in ("g2_", "g3_"):
        for a in ("live", "frozen", "practised"):
            result[g + a + "_gain"] = loss[g + "noedit"] - loss[g + a]
        for a in ("frozen", "practised"):
            result[g + "live_vs_" + a] = loss[g + a] - loss[g + "live"]
    for key in ("live_gain", "live_vs_frozen", "live_vs_practised"):
        result["growth_" + key] = result["g3_" + key] - result["g2_" + key]
    return result


def average(vectors):
    return {key: fmean(v[key] for v in vectors) for key in vectors[0]}


def aggregate(items):
    # Within each family give each task equal weight regardless of seed count.
    groups = defaultdict(lambda: defaultdict(list))
    for (family, task, _), vector in items.items():
        groups[family][task].append(vector)
    families = {f: average([average(vs) for vs in tasks.values()])
                for f, tasks in groups.items()}
    return average(list(families.values())), families


def reduce_rows(plan, rows):
    grouped = read_rows(plan, rows)
    margin = number(plan, "margin") if "margin" in plan else 0
    require(margin >= 0, "negative margin")
    values, cost, effect = {}, {}, {}
    for k, group in grouped.items():
        values[k], cost[k] = {}, {}
        for (g, arm), row in group.items():
            name = f"g{g}_{arm}" if g else arm
            values[k][name], cost[k][name] = row["loss"], row["cost"]
        effect[k] = contrasts(values[k], plan["mode"])
    means, families = aggregate(effect)
    by_seed = defaultdict(dict)
    for k, vector in effect.items():
        by_seed[k[2]][k] = vector
    def exceeds(value):
        return value > margin and not math.isclose(value, margin, abs_tol=1e-14, rel_tol=1e-12)

    return {"run": plan["run"], "mode": plan["mode"], "status": "DESCRIPTIVE_ONLY",
            "scope": "Declared pairing, cap and arithmetic only. No runtime, independence, "
                     "freeze, fixed-quality speedup or causal claim verified.",
            "units": len(grouped), "families": len(families),
            "cost_unit": plan["cost_unit"], "common_cap": plan["budget"],
            "mean_cost": aggregate(cost)[0], "mean_loss": aggregate(values)[0],
            "contrasts_positive_is_better": means, "by_family": families,
            "by_seed": {s: aggregate(v)[0] for s, v in by_seed.items()}, "margin": margin,
            "families_above_margin": {m: sum(exceeds(v[m]) for v in families.values())
                                      for m in means}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("rows", type=Path)
    args = parser.parse_args()
    try:
        p, data = args.plan.read_bytes(), args.rows.read_bytes()
        result = reduce_rows(parse(p), (parse(line) for line in data.splitlines()))
        result.update(plan_sha256=hashlib.sha256(p).hexdigest(),
                      rows_sha256=hashlib.sha256(data).hexdigest())
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    except (ValueError, TypeError, OSError, KeyError, OverflowError) as e:
        print(f"INVALID INPUT: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
