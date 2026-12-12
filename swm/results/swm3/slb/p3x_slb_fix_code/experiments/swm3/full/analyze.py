"""experiments/swm3/full/analyze.py LABEL=DIR [LABEL=DIR ...] --out FILE.json

The pre-registered tables of results/swm3/slb/p3x_slb_full_PREREG.md. Each LABEL=DIR is one result directory of
experiments/swm3/slb/run.py holding ONE learning stream per learning arm (label = stream name, e.g. s1); the test
rows of an arm in a directory belong to that stream (R0 has no stream; its rows are used once).

Scopes: "full" = the directories whose plan covers every window (overall and per-window results); "w0" = window 0 of
every directory (between-stream spread). An arm's value on a test task is the mean over its streams in the scope;
paired differences are per test task, percentile bootstrap over tasks (10,000 resamples, seed 20261212).
Category labels are evaluator-side: read here from the rows, never by a system.
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import statistics
from pathlib import Path
from typing import Any

CATS = ("hidden", "fully_specified")
SEED = 20261212
PAIRS = (("R2BS", "R2B"), ("R2BS", "R1"), ("R2B", "R1"), ("R2BS", "R0"), ("R2B", "R0"), ("R1", "R0"), ("R2BS", "R2BSn"),
         # the fair notes baseline (audit-3 F1): same learner model / settings / blocks / material, free text
         ("R2B", "R1B"), ("R2BS", "R1BS"), ("R2BS", "R1B"), ("R1BS", "R1B"), ("R1B", "R1"), ("R1B", "R0"))


def cost(r: dict, role: str | None = None, learner: bool = False) -> float:
    tot = 0.0
    for k, u in (r.get("usage") or r.get("usage_delta") or {}).items():
        if k == "learner_total" or (role is not None and k != role) or (learner and not k.startswith("learner")):
            continue
        tot += float(u.get("cost_usd", 0.0))
    return tot


def tool_calls(r: dict) -> float:
    """Executor tool calls of a task (audit-3 F3). Rows written before the field existed: the executor's own
    environment actions + its skill calls + its recall calls (the same calls, counted from the older fields)."""
    if r.get("exec_tool_calls") is not None:
        return float(r["exec_tool_calls"])
    return float((r.get("own_actions") or 0) + (r.get("skill_calls") or 0) + (r.get("recall_calls") or 0))


def env_actions(r: dict) -> float:
    """Environment actions of a task: all of them, also those inside skills and enforcement probes."""
    return float(r["env_actions"] if r.get("env_actions") is not None else (r.get("actions") or 0))


M = {"own_actions": lambda r: float(r.get("own_actions") or 0), "exec_turns": lambda r: float(r.get("exec_turns") or 0),
     "exec_tool_calls": tool_calls, "env_actions": env_actions,
     "exec_prompt_tokens": lambda r: float(r.get("exec_prompt_tokens") or 0),
     "exec_completion_tokens": lambda r: float(r.get("exec_completion_tokens") or 0),
     "exec_cost_usd": lambda r: cost(r, "executor"), "score": lambda r: 100.0 * float(r["score"])}


def mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def rnd(x: float | None, n: int = 2) -> float | None:
    return None if x is None else round(x, n)


def boot(diffs: list[float], n: int) -> list[float] | None:
    if not diffs:
        return None
    rng = random.Random(SEED)
    m = len(diffs)
    bs = sorted(sum(diffs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return [round(sum(diffs) / m, 3), round(bs[int(0.025 * n)], 3), round(bs[int(0.975 * n) - 1], 3), m]


def boot_ratio(pairs: list[tuple[float, float]], n: int) -> list[float] | None:
    if not pairs or not sum(b for _, b in pairs):
        return None
    rng = random.Random(SEED)
    m = len(pairs)
    bs = []
    for _ in range(n):
        smp = [pairs[rng.randrange(m)] for _ in range(m)]
        den = sum(b for _, b in smp)
        if den:
            bs.append(sum(a for a, _ in smp) / den - 1.0)
    bs.sort()
    return [round(sum(a for a, _ in pairs) / sum(b for _, b in pairs) - 1.0, 4), round(bs[int(0.025 * len(bs))], 4),
            round(bs[int(0.975 * len(bs)) - 1], 4), m]


def load(spec: str) -> dict[str, Any]:
    label, _, d = spec.partition("=")
    plan = json.loads(Path(d, "plan.json").read_text())
    rows, bad = {}, 0
    for p in sorted(glob.glob(str(Path(d) / "rows_shard*.jsonl"))):
        for line in open(p):
            r = json.loads(line)
            if r.get("status") == "ok":
                rows[(r["arm"], r["window"], r["ref"])] = r
            else:
                bad += 1
    serving, flush, rules = {}, {}, {}
    for p in sorted(glob.glob(str(Path(d) / "serving_*.jsonl"))):
        rs = [json.loads(x) for x in open(p) if x.strip()]
        if rs:
            serving[rs[0]["arm"]] = sorted(rs, key=lambda r: (r["window"], r["pos"]))
    for p in sorted(glob.glob(str(Path(d) / "blocks_flush_*.jsonl"))):
        arm = Path(p).stem[len("blocks_flush_"):].rsplit("_r", 1)[0]
        flush[arm] = [json.loads(x) for x in open(p) if x.strip()]
    for p in sorted(glob.glob(str(Path(d) / "rules_*" / "rulebook.json"))):
        arm = Path(p).parent.name[len("rules_"):].rsplit("_r", 1)[0]
        book = json.loads(Path(p).read_text())
        hist = [json.loads(x) for x in open(Path(p).parent / "history.jsonl")] if (Path(p).parent / "history.jsonl").exists() else []
        st = [r.get("status") for r in (book.get("rules") or {}).values()]
        rules[arm] = {"rules": len(st), **{k: st.count(k) for k in ("settled", "tentative", "contradicted")},
                      "auto_demotions": sum(1 for h in hist if h.get("op") == "auto" and h.get("to") == "contradicted"),
                      "auto_settled": sum(1 for h in hist if h.get("op") == "auto" and h.get("to") == "settled"),
                      "writes": sum(1 for h in hist if h.get("op") in ("add", "replace")),
                      "retired": sum(1 for h in hist if h.get("op") == "retire")}
    return {"label": label, "dir": d, "windows": plan["windows"], "rows": rows, "bad": bad, "serving": serving,
            "flush": flush, "rules": rules, "plan_sha256": plan.get("sha256")}


def cell(rs: list[dict]) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(rs)}
    for c in CATS:
        xs = [100.0 * r["score"] for r in rs if r["category"] == c]
        out[c], out[f"n_{c}"] = rnd(mean(xs)), len(xs)
    out["all"] = rnd(mean([100.0 * r["score"] for r in rs]))
    for k in ("own_actions", "exec_tool_calls", "env_actions", "exec_turns", "exec_prompt_tokens",
              "exec_completion_tokens"):
        out[k] = rnd(mean([M[k](r) for r in rs]))
    out["env_steps"] = rnd(mean([float(r["env_steps"]) for r in rs if r.get("env_steps") is not None]))
    out["exec_cost_usd"] = rnd(mean([M["exec_cost_usd"](r) for r in rs]), 6)
    out["skill_actions"] = rnd(mean([float(r.get("skill_actions") or 0) for r in rs]))
    out["rules_tokens"] = rnd(mean([float(r.get("rules_tokens") or 0) for r in rs]), 1)
    out["guard_fired"] = sum(int(r.get("rules_guard_fired") or 0) for r in rs)
    out["finished"] = rnd(mean([float(bool(r.get("finished"))) for r in rs]), 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--block", type=int, default=12)
    ap.add_argument("--resamples", type=int, default=10000)
    a = ap.parse_args()
    runs = [load(s) for s in a.dirs]
    all_w = sorted({w for r in runs for w in r["windows"]})
    full = [r for r in runs if r["windows"] == all_w]
    arms = sorted({k[0] for r in runs for k in r["rows"]})
    rep: dict[str, Any] = {"runs": [{k: r[k] for k in ("label", "dir", "windows", "bad", "plan_sha256")} for r in runs],
                           "full_streams": [r["label"] for r in full], "seed": SEED, "resamples": a.resamples}
    # ---- per arm, stream, window
    per: dict[str, Any] = {}
    for r in runs:
        for arm in arms:
            rs = [x for k, x in r["rows"].items() if k[0] == arm]
            if not rs:
                continue
            e = per.setdefault(arm, {}).setdefault(r["label"], {})
            for w in r["windows"]:
                e[f"w{w}"] = cell([x for x in rs if x["window"] == w])
            e["overall"] = cell(rs)
            sv = r["serving"].get(arm) or []
            if sv:
                fl = r["flush"].get(arm) or []
                lc = sum(cost(x, learner=True) for x in sv) + sum(cost(x, learner=True) for x in fl)
                curve = []
                for w in r["windows"]:
                    ws = [x for x in sv if x["window"] == w]
                    for b in range(0, len(ws), a.block):
                        blk = ws[b:b + a.block]
                        curve.append({"window": w, "block": b // a.block + 1, "n": len(blk),
                                      **{c: rnd(mean([x["score"] for x in blk if x["category"] == c]), 3) for c in CATS},
                                      **{f"n_{c}": sum(1 for x in blk if x["category"] == c) for c in CATS},
                                      "own_actions": rnd(mean([M["own_actions"](x) for x in blk]))})
                e["serving"] = {"n": len(sv),
                                "per_window": {f"w{w}": {**{c: rnd(mean([x["score"] for x in sv if x["window"] == w and x["category"] == c]), 3) for c in CATS},
                                                         "own_actions": rnd(mean([M["own_actions"](x) for x in sv if x["window"] == w]))}
                                               for w in r["windows"]},
                                "executor_cost_usd": rnd(sum(cost(x, "executor") for x in sv), 4),
                                "learner_cost_usd": rnd(lc, 4), "learner_cost_per_task_usd": rnd(lc / len(sv), 6),
                                "block_learner_cost_usd": rnd(sum(cost(x, "learner_L2B") for x in sv) + sum(cost(x, "learner_L2B") for x in fl), 4),
                                "demotions_in_stream": sum(1 for x in sv for c in (x.get("rules_recheck") or []) if c.get("to") == "contradicted"),
                                "guard_fired": sum(int(x.get("rules_guard_fired") or 0) for x in sv),
                                "curve": curve}
            if arm in r["rules"]:
                e["rulebook"] = r["rules"][arm]
    rep["per_arm"] = per

    # ---- paired, task-clustered
    def values(scope_runs: list[dict], arm: str, ws: list[int], f: Any) -> dict[tuple[int, str], float]:
        acc: dict[tuple[int, str], list[float]] = {}
        for r in scope_runs:
            for (x, w, ref), row in r["rows"].items():
                if x == arm and w in ws:
                    acc.setdefault((w, ref), []).append(f(row))
        return {k: sum(v) / len(v) for k, v in acc.items()}

    def cats(scope_runs: list[dict]) -> dict[tuple[int, str], str]:
        return {(w, ref): row["category"] for r in scope_runs for (_, w, ref), row in r["rows"].items()}

    paired: dict[str, Any] = {}
    scopes = {"full": (full, all_w), "w0": (runs, [0])}
    for w in all_w:
        scopes[f"full_w{w}"] = (full, [w])
    for sname, (sruns, ws) in scopes.items():
        if not sruns:
            continue
        cat = cats(sruns)
        for x, y in PAIRS:
            vx, vy = values(sruns, x, ws, M["score"]), values(sruns, y, ws, M["score"])
            common = sorted(set(vx) & set(vy))
            if not common:
                continue
            e = paired.setdefault(sname, {}).setdefault(f"{x}-{y}", {})
            for c in (*CATS, "all"):
                ks = [k for k in common if c == "all" or cat[k] == c]
                e[f"score_{c}"] = boot([vx[k] - vy[k] for k in ks], a.resamples)
            for m in ("own_actions", "exec_tool_calls", "env_actions", "exec_turns", "exec_prompt_tokens",
                      "exec_cost_usd"):
                mx, my = values(sruns, x, ws, M[m]), values(sruns, y, ws, M[m])
                e[m] = boot([mx[k] - my[k] for k in common], a.resamples)
                if m in ("own_actions", "exec_tool_calls", "env_actions", "exec_cost_usd", "exec_prompt_tokens"):
                    e[m + "_rel"] = boot_ratio([(mx[k], my[k]) for k in common], a.resamples)
    rep["paired_ci95"] = paired

    # ---- stream-level spread
    spread: dict[str, Any] = {}
    for arm, by in per.items():
        for scope, key in (("w0", "w0"), ("overall_full", "overall")):
            labels = [l for l in by if key in by[l] and (scope == "w0" or l in rep["full_streams"])]
            for m in ("hidden", "fully_specified", "all", "own_actions"):
                xs = [by[l][key][m] for l in labels if by[l][key].get(m) is not None]
                if xs:
                    spread.setdefault(arm, {}).setdefault(scope, {})[m] = {
                        "by_stream": dict(zip(labels, xs)), "mean": rnd(mean(xs)), "min": min(xs), "max": max(xs),
                        "sd": rnd(statistics.stdev(xs)) if len(xs) > 1 else None}
    rep["stream_spread"] = spread

    # ---- pooled arm means in the full scope (task value = mean over streams) and the criteria
    crit: dict[str, Any] = {}
    if full:
        cat = cats(full)
        pooled = {}
        for arm in arms:
            v = values(full, arm, all_w, M["score"])
            if v:
                pooled[arm] = {"all": rnd(mean(list(v.values()))), "n": len(v),
                               **{c: rnd(mean([x for k, x in v.items() if cat[k] == c])) for c in CATS},
                               "own_actions": rnd(mean(list(values(full, arm, all_w, M["own_actions"]).values()))),
                               "exec_tool_calls": rnd(mean(list(values(full, arm, all_w, M["exec_tool_calls"]).values()))),
                               "env_actions": rnd(mean(list(values(full, arm, all_w, M["env_actions"]).values()))),
                               "exec_turns": rnd(mean(list(values(full, arm, all_w, M["exec_turns"]).values()))),
                               "exec_prompt_tokens": rnd(mean(list(values(full, arm, all_w, M["exec_prompt_tokens"]).values()))),
                               "exec_cost_usd": rnd(mean(list(values(full, arm, all_w, M["exec_cost_usd"]).values())), 6)}
        rep["pooled_full"] = pooled
        p = paired.get("full", {})
        d1, d2 = p.get("R2BS-R2B", {}), p.get("R2BS-R1", {})
        if d1 and d2 and "R2BS" in pooled:
            crit = {"K1_score_R2BS_minus_R2B_ci_lo_ge_-5": {"value": d1["score_all"], "pass": d1["score_all"][1] >= -5.0},
                    "K2_own_actions_rel_le_-0.50": {"value": d1["own_actions_rel"], "pass": d1["own_actions_rel"][0] <= -0.50},
                    "K3_R2BS_hidden_ge_85": {"value": pooled["R2BS"]["hidden"], "pass": pooled["R2BS"]["hidden"] >= 85.0},
                    "K4_R2BS_minus_R1_gt_0_ci_excl_0": {"value": d2["score_all"], "pass": d2["score_all"][1] > 0.0}}
    rep["criteria"] = crit
    Path(a.out).write_text(json.dumps(rep, indent=1))

    # ---- text
    def line(tag: str, c: dict) -> str:
        return (f"  {tag:16} n={c['n']:3d} Hidden {c['hidden']!s:>6} ({c['n_hidden']:2d})  FS {c['fully_specified']!s:>6} "
                f"({c['n_fully_specified']:2d})  all {c['all']!s:>6} | own {c['own_actions']!s:>5} calls {c['exec_tool_calls']!s:>5} "
                f"env {c['env_actions']!s:>5} skill {c['skill_actions']!s:>5} "
                f"turns {c['exec_turns']!s:>5} prompt {c['exec_prompt_tokens']!s:>8} $exec {c['exec_cost_usd']!s:>9} "
                f"rules {c['rules_tokens']!s:>6} guard {c['guard_fired']}")
    for arm, by in per.items():
        print(f"== {arm}")
        for label, e in by.items():
            for k, c in e.items():
                if k.startswith("w") or k == "overall":
                    print(line(f"{label} {k}", c))
            if "serving" in e:
                s = e["serving"]
                print(f"  {label} serving: n={s['n']} exec ${s['executor_cost_usd']} learner ${s['learner_cost_usd']} "
                      f"(${s['learner_cost_per_task_usd']}/task; block learner ${s['block_learner_cost_usd']}) "
                      f"demotions {s['demotions_in_stream']} guard {s['guard_fired']} per window {json.dumps(s['per_window'])}")
                for w in sorted({c['window'] for c in s["curve"]}):
                    cs = [c for c in s["curve"] if c["window"] == w]
                    print(f"     w{w} hidden: " + " ".join(f"{c['hidden']}({c['n_hidden']})" for c in cs))
                    print(f"     w{w} FS    : " + " ".join(f"{c['fully_specified']}({c['n_fully_specified']})" for c in cs))
                    print(f"     w{w} own   : " + " ".join(f"{c['own_actions']}" for c in cs))
            if "rulebook" in e:
                print(f"  {label} rulebook: {json.dumps(e['rulebook'])}")
    print("== pooled over full streams:", json.dumps(rep.get("pooled_full")))
    print("== paired differences [mean, lo, hi, n tasks]")
    for sname, ps in paired.items():
        for pair, e in ps.items():
            print(f"  {sname:8} {pair:11} all {e['score_all']} hidden {e['score_hidden']} FS {e['score_fully_specified']} "
                  f"own_rel {e['own_actions_rel']} calls_rel {e['exec_tool_calls_rel']} env_rel {e['env_actions_rel']} "
                  f"turns {e['exec_turns']} prompt_rel {e['exec_prompt_tokens_rel']} cost_rel {e['exec_cost_usd_rel']}")
    print("== stream spread:", json.dumps(spread))
    print("== criteria:", json.dumps(crit, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
