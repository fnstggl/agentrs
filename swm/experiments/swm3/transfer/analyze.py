"""Paired analysis of matched frozen arms (PREREG section 2). Reads run directories under $CARC_WORK (task content
stays there); prints and writes COUNT-ONLY results: families appear as ordinals of the pre-registered selection.

    analyze.py --arm A=tA_r1_p0,tA_r1_p1,... --arm B=... [--pair B:A ...] [--out results/swm3/transfer/x.json]

Per instance: solved, charge (budget used = charge / 16), first submission correct, examples bought, wrong answers,
Haiku calls (derive / forced / post-hoc), tokens, Opus calls and USD, sandbox runs, USD, wall seconds, live
consistent programs at the end, uses of prior knowledge (exact transfer, mechanism members, prompt sections shown,
consistent programs that CALL a helper / mechanism). Per family: mean over replicates. Paired over families:
mean difference, bootstrap 95% interval (10,000 resamples of families), exact two-sided sign test, wins / losses / ties.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

WORK = Path(os.environ["CARC_WORK"])


def instances(run: str) -> list[dict]:
    d = WORK / run
    recs = [json.loads(x) for x in (d / "records.jsonl").read_text().splitlines() if x.strip()] \
        if (d / "records.jsonl").exists() else []
    trace = {}
    if (d / "trace.jsonl").exists():
        for x in (d / "trace.jsonl").read_text().splitlines():
            if x.strip():
                ev = json.loads(x)
                trace[ev["step"]] = ev
    calls = defaultdict(list)
    if (d / "calls.jsonl").exists():
        # calls are not tagged with a step; they are attributed by time window of each instance (serial runs)
        allc = [json.loads(x) for x in (d / "calls.jsonl").read_text().splitlines() if x.strip()]
    else:
        allc = []
    out = []
    for r in recs:
        res = r.get("resources") or {}
        ev = trace.get(r["step"], {})
        subs = ev.get("submits") or []
        path = ev.get("path") or []
        out.append({
            "run": run, "task": r["task_id"], "step": r["step"], "solved": int(bool(r["solved"])),
            "charge": float(r["cost"]), "demos": r["demo_requests"], "wrong": r["wrong_attempts"],
            "demo_cap": (r.get("metadata") or {}).get("demo_cap"),
            "first_correct": int(bool(subs and subs[0].get("correct"))),
            "first_kind": subs[0]["kind"] if subs else None,
            "calls": int(res.get("llm_calls", 0)), "posthoc": int(res.get("posthoc_calls", 0)),
            "forced": int(res.get("forced", 0)), "tokens": int(res.get("tokens", 0)),
            "prompt_tokens": int(res.get("prompt_tokens", 0)), "completion_tokens": int(res.get("completion_tokens", 0)),
            "strong_calls": int(res.get("strong_calls", 0)), "strong_usd": float(res.get("strong_cost_usd", 0.0)),
            "usd": float(res.get("cost_usd", 0.0)) + float(res.get("strong_cost_usd", 0.0)),
            "sandbox": int(res.get("sandbox_runs", 0)), "wall": float(res.get("wall_seconds", 0.0)),
            "escalated": int(bool(ev.get("esc_used"))), "esc_trigger": ev.get("esc_trigger"),
            "live_end": sum(1 for m in ev.get("members", []) if m[2]),
            "transfer": int("transfer" in path), "mechanism_member": int("mechanism" in path),
            "gml_shown": int(bool((ev.get("gml") or {}).get("shown"))),
            "gml_top": ((ev.get("gml") or {}).get("groundings") or [{}])[0].get("top"),
            "submit_origin": None})
    _knowledge_use(out, allc)
    return out


def _knowledge_use(rows: list[dict], calls: list[dict]) -> None:
    """From the full call log: which knowledge sections the first messages carried, and whether replies CALL a
    helper or a mechanism function (in the reply's program, not merely a name in the prompt). Calls are attributed
    to instances by their ``ctx.step`` tag; untagged logs (older driver) by serial order (the record's calls)."""
    helper_names = set()
    for c in calls:
        for m in c.get("messages") or []:
            if m.get("role") == "user" and "HELPERS --" in (m.get("content") or ""):
                helper_names |= set(re.findall(r"^- (\w+)\(", m["content"], re.M))
    for c in calls:
        users = [m.get("content") or "" for m in c.get("messages") or [] if m.get("role") == "user"]
        first = users[0] if users else ""
        code = "\n".join(re.findall(r"```(?:python)?\s*\n(.*?)```", c.get("reply") or "", re.S))
        c["_kn"] = int(len(users) == 1 and ("KINDS OF RULE" in first or "HELPERS --" in first))
        c["_rel"] = int(len(users) == 1 and "VERIFIED PROGRAMS of earlier" in first)
        c["_mech"] = int(len(users) == 1 and first.startswith("MECHANISMS learned"))
        c["_calls_helper"] = int(any(re.search(rf"\b{re.escape(h)}\s*\(", code) for h in helper_names))
        c["_calls_mech"] = int(bool(re.search(r"\bmech\d+_(?:apply|infer)\s*\(", code)))
    tagged = all("step" in (c.get("ctx") or {}) for c in calls)
    blocks: dict[int, list[dict]] = defaultdict(list)
    if tagged:
        for c in calls:
            blocks[c["ctx"]["step"]].append(c)
    else:
        i = 0
        for r in sorted(rows, key=lambda x: x["step"]):
            n = r["calls"] + r["strong_calls"]
            blocks[r["step"]] = calls[i:i + n]
            i += n
    for r in rows:
        blk = blocks.get(r["step"], [])
        r["attributed_calls"] = len(blk)
        for k in ("kn", "rel", "mech", "calls_helper", "calls_mech"):
            r[("prompt_" if k in ("kn", "rel", "mech") else "reply_") + k] = sum(c["_" + k] for c in blk)


def family_means(rows: list[dict]) -> dict[str, dict]:
    by = defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    keys = [k for k, v in rows[0].items() if isinstance(v, (int, float)) and not isinstance(v, bool)] if rows else []
    return {t: {**{k: sum(x.get(k, 0) or 0 for x in v) / len(v) for k in keys}, "reps": len(v)} for t, v in by.items()}


def boot_ci(d: list[float], n: int = 10000, seed: int = 0) -> list[float]:
    if not d:
        return [float("nan")] * 2
    rnd = random.Random(seed)
    ms = sorted(sum(rnd.choice(d) for _ in d) / len(d) for _ in range(n))
    return [round(ms[int(0.025 * n)], 4), round(ms[int(0.975 * n) - 1], 4)]


def sign_test(d: list[float]) -> float:
    pos, neg = sum(1 for x in d if x > 0), sum(1 for x in d if x < 0)
    n, k = pos + neg, min(pos, neg)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


METRICS = ["solved", "charge", "first_correct", "demos", "wrong", "calls", "tokens", "strong_calls", "strong_usd",
           "usd", "sandbox", "wall", "escalated", "live_end", "transfer", "mechanism_member", "prompt_kn",
           "prompt_rel", "prompt_mech", "reply_calls_helper", "reply_calls_mech"]


def summary(fam: dict[str, dict]) -> dict:
    n = len(fam)
    out = {"families": n, "instances": int(sum(v["reps"] for v in fam.values()))}
    for k in METRICS:
        vals = [v.get(k, 0) for v in fam.values()]
        out[k] = round(sum(vals) / n, 4) if n else None
    out["budget_used_pct"] = round(100 * out["charge"] / 16, 2) if n else None
    return out


def load_arm(spec: str) -> tuple[str, list[dict]]:
    label, runs = spec.split("=", 1)
    rows = []
    for run in runs.split(","):
        rows += instances(run.strip())
    return label, rows


def paired(fx: dict[str, dict], fy: dict[str, dict], metrics: list[str]) -> dict:
    common_t = sorted(set(fx) & set(fy))
    out = {"families": len(common_t)}
    for k in metrics:
        d = [fx[t].get(k, 0) - fy[t].get(k, 0) for t in common_t]
        out[k] = {"diff": round(sum(d) / len(d), 4) if d else None, "ci95": boot_ci(d), "sign_p": round(sign_test(d), 4),
                  "wins": sum(1 for x in d if x > 0), "losses": sum(1 for x in d if x < 0),
                  "ties": sum(1 for x in d if x == 0)}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--arm", action="append", required=True, help="LABEL=run1,run2,...")
    p.add_argument("--pair", action="append", default=[], help="X:Y  (difference X - Y over common families)")
    p.add_argument("--select", default="D24")
    p.add_argument("--out", default="")
    a = p.parse_args()
    from frozen_eval import selection
    order = {t: i for i, t in enumerate(selection(a.select))}
    arms = dict(load_arm(s) for s in a.arm)
    fams = {k: family_means(v) for k, v in arms.items()}
    res = {"select": a.select, "arms": {k: summary(f) for k, f in fams.items()},
           "per_family": {k: {str(order.get(t, -1)): {m: round(v.get(m, 0), 3) for m in ("solved", "charge", "calls",
                                                                                         "usd", "reps")}
                              for t, v in sorted(f.items(), key=lambda kv: order.get(kv[0], 99))}
                          for k, f in fams.items()},
           "pairs": {}}
    for pr in a.pair:
        x, y = pr.split(":")
        res["pairs"][pr] = paired(fams[x], fams[y], ["solved", "charge", "first_correct", "calls", "tokens", "usd",
                                                    "strong_calls", "escalated", "wall"])
    print(json.dumps({"arms": res["arms"], "pairs": res["pairs"]}, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
