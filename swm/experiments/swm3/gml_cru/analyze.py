"""GML-CRU analysis: paired comparisons over evaluation worlds (PREREG.md), count-only summary JSON and markdown tables.

    PYTHONPATH=src /home/user/carc/venv/bin/python experiments/swm3/gml_cru/analyze.py [--eval eval]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

TRACK = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(TRACK / "src"))

from swm2.gml_cru import stats as ST  # noqa: E402

RES = TRACK / "results" / "swm3" / "gml_cru"
ARMS = ("fresh", "exp2", "exp6", "exp12", "ctrl12")
RELATIONS = ("compositional", "structural", "cross_impl")
# name -> (extractor, lower_is_better)
METRICS = {
    "AC": (lambda r: r["preq"]["ratio"], True),
    "TTT": (lambda r: float(r["ticks_to_threshold"]), True),
    "probe_mean": (lambda r: _mean([v["ratio"] for v in r["probe"].values()]), True),
    "probe36": (lambda r: r["probe"]["36"]["ratio"], True),
    "NAE": (lambda r: r["preq"]["nae"], True),
    "control": (lambda r: (r.get("control") or {}).get("score"), False),
}
COMPARISONS = [("C1", "fresh", "exp12"), ("C2", "ctrl12", "exp12"), ("K2", "fresh", "exp2"), ("K6", "fresh", "exp6"),
               ("ctrl_vs_fresh", "fresh", "ctrl12"), ("K6_vs_K12", "exp6", "exp12")]


def _mean(xs):
    v = [x for x in xs if x is not None and math.isfinite(x)]
    return sum(v) / len(v) if v else None


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def by_world(recs: list[dict]) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for r in recs:
        out.setdefault(r["world"], {})[r["arm"]] = r
    return out


def gain(a: dict, b: dict, metric: str) -> float | None:
    """Benefit of arm b over arm a (positive = b better)."""
    f, lower = METRICS[metric]
    x, y = f(a), f(b)
    if x is None or y is None:
        return None
    return (x - y) if lower else (y - x)


def compare(worlds: dict, a: str, b: str, metric: str, subset=None) -> dict:
    gs = []
    for wid, arms in worlds.items():
        if subset is not None and not subset(next(iter(arms.values()))):
            continue
        if a in arms and b in arms:
            g = gain(arms[a], arms[b], metric)
            if g is not None:
                gs.append(g)
    return ST.paired(gs, [0.0] * len(gs))


def arm_means(recs: list[dict], metric: str, subset=None) -> dict:
    f, _ = METRICS[metric]
    out = {}
    for arm in ARMS:
        xs = [f(r) for r in recs if r["arm"] == arm and (subset is None or subset(r))]
        out[arm] = ST.mean_ci(xs)
    return out


def fmt_ci(s: dict, nd: int = 3) -> str:
    if s.get("mean") is None:
        return "n/a"
    return f"{s['mean']:+.{nd}f} [{s['ci'][0]:+.{nd}f}, {s['ci'][1]:+.{nd}f}]"


def fmt_m(s: dict, nd: int = 3) -> str:
    if s.get("mean") is None:
        return "n/a"
    return f"{s['mean']:.{nd}f} [{s['ci'][0]:.{nd}f}, {s['ci'][1]:.{nd}f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", default="eval")
    ap.add_argument("--out", default="summary.json")
    args = ap.parse_args()
    recs = load(RES / args.eval / "records.jsonl")
    worlds = by_world(recs)
    complete = {w: a for w, a in worlds.items() if all(x in a for x in ARMS)}
    summary: dict = {"eval_dir": args.eval, "n_records": len(recs), "n_worlds": len(worlds),
                     "n_complete_worlds": len(complete),
                     "worlds_per_family": {}, "arm_means": {}, "comparisons": {}, "per_relation": {},
                     "per_family": {}, "cost": {}, "schema_use": {}, "acceptance": {}}
    for r in recs:
        summary["worlds_per_family"].setdefault(r["family"], set()).add(r["world"])
    summary["worlds_per_family"] = {k: len(v) for k, v in summary["worlds_per_family"].items()}
    for m in METRICS:
        summary["arm_means"][m] = arm_means([r for r in recs if r["world"] in complete], m)
        summary["comparisons"][m] = {name: dict(compare(complete, a, b, m), a=a, b=b) for name, a, b in COMPARISONS}
        summary["per_relation"][m] = {
            rel: {"arm_means": arm_means([r for r in recs if r["world"] in complete], m,
                                         lambda r, rel=rel: r["transfer"] == rel),
                  **{name: dict(compare(complete, a, b, m, lambda r, rel=rel: r["transfer"] == rel), a=a, b=b)
                     for name, a, b in COMPARISONS}} for rel in RELATIONS}
        summary["per_family"][m] = {
            fam: {"arm_means": arm_means([r for r in recs if r["world"] in complete], m,
                                         lambda r, fam=fam: r["family"] == fam),
                  **{name: dict(compare(complete, a, b, m, lambda r, fam=fam: r["family"] == fam), a=a, b=b)
                     for name, a, b in COMPARISONS[:2]}} for fam in sorted(summary["worlds_per_family"])}
    for arm in ARMS:
        rs = [r for r in recs if r["arm"] == arm]
        calls = [c for r in rs for c in r["calls"]]
        acc = [c for c in calls if c.get("accepted")]
        summary["cost"][arm] = {"episodes": len(rs), "calls": len(calls),
                                "usd": sum(r["cost"]["usd"] for r in rs),
                                "prompt_tokens_per_call": _mean([c.get("prompt_tokens") for c in calls]),
                                "completion_tokens_per_call": _mean([c.get("completion_tokens") for c in calls]),
                                "prompt_chars_per_call": _mean([c.get("prompt_chars") for c in calls]),
                                "library_chars_per_call": _mean([c.get("library_chars") for c in calls])}
        summary["acceptance"][arm] = {"accepted": len(acc), "calls": len(calls),
                                      "failed_calls": sum(1 for c in calls if c.get("error"))}
        summary["schema_use"][arm] = {"accepted_models_calling_a_schema": sum(1 for c in acc if c.get("uses_schemas")),
                                      "accepted_models": len(acc),
                                      "final_model_calls_a_schema": sum(
                                          1 for r in rs if any(c.get("uses_schemas") for c in r["calls"][-1:]
                                                               if c.get("accepted")))}
    ttt = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for r in recs:
            if r["arm"] == arm and r["world"] in complete:
                ttt[arm][str(r["ticks_to_threshold"])] = ttt[arm].get(str(r["ticks_to_threshold"]), 0) + 1
    summary["ttt_distribution"] = ttt
    # learning curves (mean probe ratio per checkpoint) and prequential block ratios
    summary["probe_curve"] = {arm: {c: _mean([r["probe"][c]["ratio"] for r in recs if r["arm"] == arm
                                              and r["world"] in complete]) for c in ("6", "12", "20", "28", "36")}
                              for arm in ARMS}
    summary["preq_blocks"] = {arm: {b: _mean([r["preq"]["blocks"][b]["ratio"] for r in recs if r["arm"] == arm
                                              and r["world"] in complete])
                                    for b in ("6-12", "12-20", "20-28", "28-36")} for arm in ARMS}
    summary["best_observed_control"] = ST.mean_ci([r["control"]["best_observed_score"] for r in recs
                                                   if r["arm"] == "fresh" and r["world"] in complete])
    summary["training"] = training_summary()
    summary["grounding_in_eval"] = grounding_summary(recs)
    (RES / args.out).write_text(json.dumps(summary, indent=1, default=float))
    print_tables(summary)


def training_summary() -> dict:
    out = {}
    for kind in ("exp", "ctrl"):
        recs = load(RES / "train" / kind / "records.jsonl")
        lib_path = RES / "artifacts" / f"library_{kind}.json"
        lib = json.loads(lib_path.read_text()) if lib_path.exists() else {"schemas": [], "log": []}
        verdicts = [v for r in recs for v in ((r.get("consolidation") or {}).get("verdicts") or [])]
        out[kind] = {
            "worlds": len(recs), "usd": sum(r["cost"]["usd"] for r in recs),
            "calls": sum(r["cost"]["n_calls"] for r in recs),
            "worlds_with_verified_model": sum(1 for r in recs if r.get("final_verified")),
            "consolidation_calls": len(verdicts),
            "verdicts": {v: verdicts.count(v) for v in sorted(set(verdicts))},
            "admitted": len(lib["schemas"]),
            "preq_ratio_mean": _mean([r["preq"]["ratio"] for r in recs]),
            "schemas": [{"id": s["id"], "name": s["name"], "added_after": s["added_after"],
                         "origin_ratio": s["evidence"].get("origin_ratio"),
                         "sibling_ratio": s["evidence"].get("sibling_ratio"),
                         "transfer_ratios_training": [t["ratio"] for t in s["transfers"]],
                         "code_chars": len(s["code"])} for s in lib["schemas"]]}
    return out


def grounding_summary(recs: list[dict]) -> dict:
    """Per library arm: how often each schema was ranked first at the last call, and its mean grounding ratio there."""
    out = {}
    for arm in ARMS[1:]:
        top: dict[str, int] = {}
        ratios: dict[str, list] = {}
        for r in recs:
            if r["arm"] != arm or not r["calls"]:
                continue
            g = r["calls"][-1].get("grounding") or {}
            rk = g.get("ranking") or []
            if rk:
                top[rk[0]["id"]] = top.get(rk[0]["id"], 0) + 1
            for row in rk:
                ratios.setdefault(row["id"], []).append(row["ratio"])
        out[arm] = {"top1_at_last_call": top, "mean_grounding_ratio_at_last_call":
                    {k: _mean(v) for k, v in sorted(ratios.items())},
                    "share_below_1": {k: sum(1 for x in v if x is not None and x < 1) / len(v)
                                      for k, v in sorted(ratios.items())}}
    return out


def print_tables(s: dict) -> None:
    print(f"# {s['eval_dir']}: {s['n_complete_worlds']} complete worlds ({s['worlds_per_family']})\n")
    print("| metric | " + " | ".join(ARMS) + " |\n|---|" + "---|" * len(ARMS))
    for m in METRICS:
        print(f"| {m} | " + " | ".join(fmt_m(s["arm_means"][m][a]) for a in ARMS) + " |")
    print("\nPaired gains (positive = second arm better), mean [95% CI], wins/losses, sign p:\n")
    print("| metric | " + " | ".join(f"{n}: {a}->{b}" for n, a, b in COMPARISONS) + " |\n|---|"
          + "---|" * len(COMPARISONS))
    for m in METRICS:
        row = []
        for n, a, b in COMPARISONS:
            c = s["comparisons"][m][n]
            row.append(f"{fmt_ci(c)} {c['wins']}/{c['losses']} p={c['sign_p'] if c['sign_p'] is None else round(c['sign_p'], 3)}")
        print(f"| {m} | " + " | ".join(row) + " |")
    print("\nAC per transfer relation (arm means) and C1/C2 gains:\n")
    print("| relation | n | " + " | ".join(ARMS) + " | C1 fresh->exp12 | C2 ctrl12->exp12 |\n|---|---|"
          + "---|" * (len(ARMS) + 2))
    for rel, d in s["per_relation"]["AC"].items():
        n = d["arm_means"]["fresh"]["n"]
        print(f"| {rel} | {n} | " + " | ".join(fmt_m(d["arm_means"][a]) for a in ARMS)
              + f" | {fmt_ci(d['C1'])} | {fmt_ci(d['C2'])} |")
    print("\nAC per family:\n")
    print("| family | n | " + " | ".join(ARMS) + " | C1 | C2 |\n|---|---|" + "---|" * (len(ARMS) + 2))
    for fam, d in s["per_family"]["AC"].items():
        n = d["arm_means"]["fresh"]["n"]
        print(f"| {fam} | {n} | " + " | ".join(fmt_m(d["arm_means"][a]) for a in ARMS)
              + f" | {fmt_ci(d['C1'])} | {fmt_ci(d['C2'])} |")
    print("\nK-curve (AC mean by library checkpoint, all worlds and per relation):\n")
    print("| set | K=0 | K=2 | K=6 | K=12 | ctrl12 |\n|---|---|---|---|---|---|")
    print("| all | " + " | ".join(fmt_m(s["arm_means"]["AC"][a]) for a in ARMS) + " |")
    for rel, d in s["per_relation"]["AC"].items():
        print(f"| {rel} | " + " | ".join(fmt_m(d["arm_means"][a]) for a in ARMS) + " |")
    print("\nProbe-ratio learning curve (mean over worlds):\n")
    print("| arm | c=6 | 12 | 20 | 28 | 36 |\n|---|---|---|---|---|---|")
    for a in ARMS:
        print(f"| {a} | " + " | ".join(f"{v:.3f}" if v is not None else "n/a" for v in s["probe_curve"][a].values()) + " |")
    print("\nTTT distribution:", json.dumps(s["ttt_distribution"]))
    print("\nCost / usage:\n")
    print("| arm | episodes | calls | USD | prompt tok/call | completion tok/call | library chars/call | accepted | "
          "accepted models calling a schema |\n|---|---|---|---|---|---|---|---|---|")
    for a in ARMS:
        c, u, ac = s["cost"][a], s["schema_use"][a], s["acceptance"][a]
        print(f"| {a} | {c['episodes']} | {c['calls']} | {c['usd']:.4f} | {c['prompt_tokens_per_call'] or 0:.0f} | "
              f"{c['completion_tokens_per_call'] or 0:.0f} | {c['library_chars_per_call'] or 0:.0f} | "
              f"{ac['accepted']}/{ac['calls']} | {u['accepted_models_calling_a_schema']}/{u['accepted_models']} |")
    print(f"\nbest-observed control reference: {fmt_m(s['best_observed_control'])}")


if __name__ == "__main__":
    main()
