"""experiments/swm3/fair/analyze.py s1=DIR [s2=DIR] --ledger FILE --out FILE.json

The pre-registered tables of results/swm3/slb/p3x_slb_fair_PREREG.md. Each LABEL=DIR is one result directory of
experiments/swm3/slb/run.py holding ONE fresh learning stream per arm (R1B, R1BS, R2B, R2BS) and that stream's test
rows on the frozen per-window snapshots.

Per test task and arm, the value of a metric is the MEAN over the arm's streams that have an ok row for the task;
paired differences are per test task (tasks both arms have), percentile bootstrap over tasks, 10,000 resamples,
seed 20261212 (the functions are those of experiments/swm3/full/analyze.py). The bootstrap resamples TASKS only:
with two streams per arm the between-stream variance is not in the intervals; the per-stream values are printed
next to every interval (same-label differences s1-s1, s2-s2 and the two cross differences; stream labels are
arbitrary, so the four numbers are four equally valid single-stream contrasts).

Cost per task: executor cost of the test task + the stream's learner cost / its number of served tasks (learner cost
= all `learner*` usage of the serving rows and block flushes; the ledger rows of the learn run id with a purpose
other than "act" are printed as a cross-check). The learner term is a per-stream constant, so the task bootstrap of
a total-cost difference carries only the executor part of the uncertainty.
Category labels are evaluator-side: read here from the rows, never by a system.
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import re
from pathlib import Path
from typing import Any

CATS = ("hidden", "fully_specified")
SEED = 20261212
ARMS = ("R1B", "R1BS", "R2B", "R2BS")
QUESTIONS = (("Q1", "R2B", "R1B"), ("Q2a", "R2BS", "R2B"), ("Q2b", "R1BS", "R1B"), ("Q3", "R2BS", "R1B"))
EFFORT = ("exec_tool_calls", "env_actions", "exec_turns", "exec_prompt_tokens", "exec_cost_usd")


def cost(r: dict, role: str | None = None, learner: bool = False) -> float:
    tot = 0.0
    for k, u in (r.get("usage") or r.get("usage_delta") or {}).items():
        if k == "learner_total" or (role is not None and k != role) or (learner and not k.startswith("learner")):
            continue
        tot += float(u.get("cost_usd", 0.0))
    return tot


M = {"score": lambda r: 100.0 * float(r["score"]),
     "exec_tool_calls": lambda r: float(r["exec_tool_calls"]),
     "env_actions": lambda r: float(r["env_actions"]),
     "own_actions": lambda r: float(r.get("own_actions") or 0),
     "exec_turns": lambda r: float(r.get("exec_turns") or 0),
     "exec_prompt_tokens": lambda r: float(r.get("exec_prompt_tokens") or 0),
     "exec_cost_usd": lambda r: cost(r, "executor")}


def mean(xs: list[float]) -> float | None:
    return sum(xs) / len(xs) if xs else None


def rnd(x: float | None, n: int = 2) -> float | None:
    return None if x is None else round(x, n)


def boot(diffs: list[float], n: int, nd: int = 3) -> list[float] | None:
    if not diffs:
        return None
    rng = random.Random(SEED)
    m = len(diffs)
    bs = sorted(sum(diffs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return [round(sum(diffs) / m, nd), round(bs[int(0.025 * n)], nd), round(bs[int(0.975 * n) - 1], nd), m]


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


def jl(p: str) -> list[dict]:
    return [json.loads(x) for x in open(p) if x.strip()]


def load(spec: str, ledger: dict[str, dict[str, float]]) -> dict[str, Any]:
    label, _, d = spec.partition("=")
    plan = json.loads(Path(d, "plan.json").read_text())
    rows, status = {}, {}
    for p in sorted(glob.glob(str(Path(d) / "rows_shard*.jsonl"))):
        for r in jl(p):
            status[r.get("status")] = status.get(r.get("status"), 0) + 1
            if r.get("status") == "ok":
                rows[(r["arm"], r["window"], r["ref"])] = r
    name = Path(d).name
    streams: dict[str, Any] = {}
    for p in sorted(glob.glob(str(Path(d) / "serving_*.jsonl"))):
        sv = sorted(jl(p), key=lambda r: (r["window"], r["pos"]))
        if not sv:
            continue
        arm = sv[0]["arm"]
        tag = Path(p).stem[len("serving_"):]
        fl = jl(str(Path(d) / f"blocks_flush_{tag}.jsonl")) if (Path(d) / f"blocks_flush_{tag}.jsonl").exists() else []
        lc = sum(cost(x, learner=True) for x in sv) + sum(float(u.get("cost_usd", 0.0)) for x in fl for u in (x.get("usage_attempts") or []))
        led = ledger.get(f"{name}_{tag}_learn", {})
        e: dict[str, Any] = {
            "n_serving": len(sv), "serving_by_window": {f"w{w}": sum(1 for x in sv if x["window"] == w) for w in plan["windows"]},
            "serving_score": {f"w{w}": {c: rnd(mean([100.0 * x["score"] for x in sv if x["window"] == w and x["category"] == c]), 1) for c in CATS}
                              for w in plan["windows"]},
            "serving_stopped": _count(x.get("stopped") for x in sv), "serving_finished": rnd(mean([float(bool(x.get("finished"))) for x in sv]), 3),
            "serving_exec_cost_usd": rnd(sum(cost(x, "executor") for x in sv), 4), "learner_cost_usd": rnd(lc, 4),
            "learner_cost_per_serving_task_usd": rnd(lc / len(sv), 6),
            "serving_total_cost_per_task_usd": rnd((lc + sum(cost(x, "executor") for x in sv)) / len(sv), 6),
            "ledger_learn_run_usd": rnd(sum(led.values()), 4), "ledger_non_act_usd": rnd(sum(v for k, v in led.items() if k != "act"), 4),
            "ledger_by_purpose": {k: rnd(v, 4) for k, v in sorted(led.items())},
            "serving_guard_fired": sum(int(x.get("rules_guard_fired") or 0) for x in sv),
            "serving_guard_overridden": sum(int(x.get("rules_guard_overridden") or 0) for x in sv),
            "recheck_demotions": sum(1 for x in sv for c in (x.get("rules_recheck") or []) if c.get("to") == "contradicted"),
            "recheck_demotions_of_settled": sum(1 for x in sv for c in (x.get("rules_recheck") or []) if c.get("to") == "contradicted" and c.get("from") == "settled"),
            "recheck_settled": sum(1 for x in sv for c in (x.get("rules_recheck") or []) if c.get("to") == "settled"),
            "skill_calls_serving": sum(int(x.get("skill_calls") or 0) for x in sv),
            "skills_library_last": ((sv[-1].get("skills_auto") or {}).get("library")),
            "complete": len(sv) == sum(len(plan["serving"][str(w)]) for w in plan["windows"])}
        rd = Path(d) / f"rules_{tag}"
        e["learner"] = learner_sessions(rd)
        streams[arm] = e
    return {"label": label, "dir": d, "windows": plan["windows"], "rows": rows, "row_status": status, "streams": streams,
            "plan_sha256": plan.get("sha256"), "n_tests": {f"w{w}": len(plan["tests"][str(w)]) for w in plan["windows"]}}


def _count(xs: Any) -> dict[str, int]:
    out: dict[str, int] = {}
    for x in xs:
        out[str(x)] = out.get(str(x), 0) + 1
    return dict(sorted(out.items()))


def refusal_class(text: str) -> str:
    t = text.lower()
    if "since_t=" in t and "not accepted" in t:
        return "since_t_not_accepted"
    if "would take" in t and "budget" in t:
        return "token_budget"
    if "write budget" in t:
        return "session_write_budget"
    if "not written" in t:
        return "not_written_check"
    return "other_tool_error"


def learner_sessions(rd: Path) -> dict[str, Any]:
    """Block sessions of one stream: refused writes by class, since_t requests / acceptances, session ends, final
    rulebook classes (rulebook arms) or the notes document (notes arms)."""
    out: dict[str, Any] = {"blocks": 0}
    refused: dict[str, int] = {}
    stopped: dict[str, int] = {}
    since_req = since_acc = since_ref = erased = no_write = retried = tool_calls = ok_calls = 0
    since_events = []
    for p in sorted(glob.glob(str(rd / "blocks" / "b*.json"))):
        b = json.loads(Path(p).read_text())
        s = b.get("summary") or {}
        out["blocks"] += 1
        stopped[str(s.get("stopped"))] = stopped.get(str(s.get("stopped")), 0) + 1
        no_write += int(not s.get("writes"))
        retried += int((s.get("attempts") or 1) > 1)
        for e in b.get("log") or []:
            if e.get("kind") != "tool":
                continue
            tool_calls += 1
            ok_calls += int(bool(e.get("ok")))
            args = e.get("args") or {}
            st = 0
            try:
                st = int(args.get("since_t") or 0)
            except (TypeError, ValueError):
                pass
            res = str(e.get("result"))
            if st > 0:
                since_req += 1
            if not e.get("ok"):
                c = refusal_class(res)
                refused[c] = refused.get(c, 0) + 1
                since_ref += int(c == "since_t_not_accepted")
            elif st > 0 and re.search(r"since_t=\d+ accepted", res):
                since_acc += 1
                m = re.search(r"NOT COUNTED: (\d+)", res)
                erased += int(m.group(1)) if m else 0
                since_events.append({"block": s.get("block"), "rule": args.get("rule_id") or "(new)", "since_t": st,
                                     "erased": int(m.group(1)) if m else None})
    out.update(session_stopped=dict(sorted(stopped.items())), sessions_without_write=no_write, sessions_retried=retried,
               tool_calls=tool_calls, ok_tool_calls=ok_calls, refused_writes=sum(refused.values()),
               refused_by_class=dict(sorted(refused.items())), since_t_requested=since_req, since_t_accepted=since_acc,
               since_t_refused=since_ref, since_t_requests_dropped_as_no_op=since_req - since_acc - since_ref,
               since_t_erased_requests=erased, since_t_events=since_events)
    if (rd / "rulebook.json").exists():
        book = json.loads((rd / "rulebook.json").read_text())
        rules = book.get("rules") or {}
        st = [r.get("status") for r in rules.values()]
        hist = jl(str(rd / "history.jsonl")) if (rd / "history.jsonl").exists() else []
        out["rulebook"] = {"rules": len(st), **{k: st.count(k) for k in ("settled", "tentative", "contradicted")},
                           "with_valid_from": sum(1 for r in rules.values() if int(r.get("valid_from") or 0) > 0),
                           "writes": sum(1 for h in hist if h.get("op") in ("add", "replace")),
                           "retired": sum(1 for h in hist if h.get("op") == "retire"),
                           "auto_demotions": sum(1 for h in hist if h.get("op") == "auto" and h.get("to") == "contradicted"),
                           "auto_demotions_of_settled": sum(1 for h in hist if h.get("op") == "auto" and h.get("to") == "contradicted" and h.get("from") == "settled"),
                           "auto_settled": sum(1 for h in hist if h.get("op") == "auto" and h.get("to") == "settled")}
    if (rd / "notes.json").exists():
        n = json.loads((rd / "notes.json").read_text())
        out["notes"] = {"chars": len(str(n.get("text") or "")), **{k: v for k, v in n.items() if k != "text" and not isinstance(v, (dict, list))}}
    return out


def cell(rs: list[dict], learner_per_task: float | None) -> dict[str, Any]:
    out: dict[str, Any] = {"n": len(rs)}
    for c in CATS:
        xs = [100.0 * r["score"] for r in rs if r["category"] == c]
        out[c], out[f"n_{c}"] = rnd(mean(xs)), len(xs)
    out["all"] = rnd(mean([100.0 * r["score"] for r in rs]))
    for k in ("exec_tool_calls", "env_actions", "own_actions", "exec_turns", "exec_prompt_tokens"):
        out[k] = rnd(mean([M[k](r) for r in rs]))
    ec = mean([M["exec_cost_usd"](r) for r in rs])
    out["exec_cost_usd"] = rnd(ec, 6)
    out["learner_cost_per_serving_task_usd"] = rnd(learner_per_task, 6)
    out["total_cost_per_task_usd"] = rnd(ec + learner_per_task, 6) if ec is not None and learner_per_task is not None else None
    out["guard_fired"] = sum(int(r.get("rules_guard_fired") or 0) for r in rs)
    out["guard_overridden"] = sum(int(r.get("rules_guard_overridden") or 0) for r in rs)
    out["finished"] = rnd(mean([float(bool(r.get("finished"))) for r in rs]), 3)
    out["stopped"] = _count(r.get("stopped") for r in rs)
    out["rules_tokens"] = rnd(mean([float(r.get("rules_tokens") or 0) for r in rs]), 1)
    out["skill_calls"] = rnd(mean([float(r.get("skill_calls") or 0) for r in rs]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--ledger", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resamples", type=int, default=10000)
    a = ap.parse_args()
    ledger: dict[str, dict[str, float]] = {}
    if a.ledger:
        for line in open(a.ledger):
            if "p3x_slb_fair_" not in line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            e = ledger.setdefault(str(r.get("run_id")), {})
            e[str(r.get("purpose"))] = e.get(str(r.get("purpose")), 0.0) + float(r.get("cost_usd", 0.0))
    runs = [load(s, ledger) for s in a.dirs]
    N = a.resamples
    all_w = sorted({w for r in runs for w in r["windows"]})
    rep: dict[str, Any] = {"runs": [{k: r[k] for k in ("label", "dir", "windows", "row_status", "plan_sha256", "n_tests")} for r in runs],
                           "seed": SEED, "resamples": N,
                           "ledger_usd": {k: rnd(sum(v.values()), 4) for k, v in sorted(ledger.items())},
                           "ledger_total_usd": rnd(sum(sum(v.values()) for v in ledger.values()), 4)}

    # the exact (unrounded) learner cost per served task of a stream
    exact: dict[tuple[str, str], float] = {}
    for r in runs:
        for arm, s in r["streams"].items():
            exact[(r["label"], arm)] = float(s["learner_cost_usd"]) / s["n_serving"]

    def f_total(label: str, arm: str) -> Any:
        return lambda row: cost(row, "executor") + exact[(label, arm)]

    # ---- per arm, stream, window
    per: dict[str, Any] = {}
    for r in runs:
        for arm in ARMS:
            rs = [x for k, x in r["rows"].items() if k[0] == arm]
            if not rs and arm not in r["streams"]:
                continue
            e = per.setdefault(arm, {}).setdefault(r["label"], {})
            lp = exact.get((r["label"], arm))
            for w in r["windows"]:
                e[f"w{w}"] = cell([x for x in rs if x["window"] == w], lp)
            e["overall"] = cell(rs, lp)
            if arm in r["streams"]:
                e["stream"] = r["streams"][arm]
    rep["per_arm_stream"] = per

    # ---- task values: mean over streams
    def values(arm: str, ws: list[int], metric: str, labels: list[str] | None = None) -> dict[tuple[int, str], float]:
        acc: dict[tuple[int, str], list[float]] = {}
        for r in runs:
            if labels is not None and r["label"] not in labels:
                continue
            f = f_total(r["label"], arm) if metric == "total_cost_usd" and (r["label"], arm) in exact else M.get(metric)
            if f is None:
                continue
            for (x, w, ref), row in r["rows"].items():
                if x == arm and w in ws:
                    acc.setdefault((w, ref), []).append(f(row))
        return {k: sum(v) / len(v) for k, v in acc.items()}

    cat = {(w, ref): row["category"] for r in runs for (_, w, ref), row in r["rows"].items()}
    pooled: dict[str, Any] = {}
    for arm in ARMS:
        v = values(arm, all_w, "score")
        if not v:
            continue
        e = {"n_tasks": len(v), "all": rnd(mean(list(v.values()))),
             **{c: rnd(mean([x for k, x in v.items() if cat[k] == c])) for c in CATS}}
        for m in (*EFFORT, "own_actions", "total_cost_usd"):
            e[m] = rnd(mean(list(values(arm, all_w, m).values())), 6 if "cost" in m else 2)
        ls = [exact[(r["label"], arm)] for r in runs if (r["label"], arm) in exact]
        e["learner_cost_per_serving_task_usd"] = rnd(mean(ls), 6)
        e["per_window"] = {f"w{w}": {c: rnd(mean([x for k, x in v.items() if k[0] == w and cat[k] == c])) for c in CATS} | {
            "all": rnd(mean([x for k, x in v.items() if k[0] == w])), "n": sum(1 for k in v if k[0] == w)} for w in all_w}
        pooled[arm] = e
    rep["pooled"] = pooled

    # ---- paired differences
    def paired(x: str, y: str, ws: list[int], lx: list[str] | None = None, ly: list[str] | None = None, ci: bool = True) -> dict[str, Any]:
        e: dict[str, Any] = {}
        vx, vy = values(x, ws, "score", lx), values(y, ws, "score", ly)
        common = sorted(set(vx) & set(vy))
        e["n_tasks"] = len(common)
        if not common:
            return e
        for c in (*CATS, "all"):
            ks = [k for k in common if c == "all" or cat[k] == c]
            d = [vx[k] - vy[k] for k in ks]
            e[f"score_{c}"] = boot(d, N) if ci else rnd(mean(d), 3)
        for m in (*EFFORT, "total_cost_usd"):
            mx, my = values(x, ws, m, lx), values(y, ws, m, ly)
            ks = [k for k in common if k in mx and k in my]
            d = [mx[k] - my[k] for k in ks]
            nd = 7 if "cost" in m else 3
            e[m] = boot(d, N, nd) if ci else rnd(mean(d), nd)
            if ci:
                e[m + "_rel"] = boot_ratio([(mx[k], my[k]) for k in ks], N)
            elif sum(my[k] for k in ks):
                e[m + "_rel"] = round(sum(mx[k] for k in ks) / sum(my[k] for k in ks) - 1.0, 4)
        return e

    labels = [r["label"] for r in runs]
    qs: dict[str, Any] = {}
    for q, x, y in QUESTIONS:
        e = {"contrast": f"{x} - {y}", "pooled": paired(x, y, all_w),
             "per_window": {f"w{w}": {k: v for k, v in paired(x, y, [w]).items() if k.startswith("score") or k == "n_tasks"} for w in all_w},
             "per_stream": {f"{x}.{lx} - {y}.{ly}": paired(x, y, all_w, [lx], [ly], ci=False) for lx in labels for ly in labels}}
        qs[q] = e
    rep["questions"] = qs
    Path(a.out).write_text(json.dumps(rep, indent=1))

    # ---- text
    print("== runs")
    for r in rep["runs"]:
        print(f"  {r['label']} {r['dir']} windows {r['windows']} test tasks {r['n_tests']} row status {r['row_status']} plan {str(r['plan_sha256'])[:16]}")
    print(f"== ledger p3x_slb_fair_*: total {rep['ledger_total_usd']} USD")
    for k, v in rep["ledger_usd"].items():
        print(f"  {k:40} {v}")

    def line(tag: str, c: dict) -> str:
        return (f"  {tag:12} n={c['n']:3d} Hidden {c['hidden']!s:>6} ({c['n_hidden']:2d}) FS {c['fully_specified']!s:>6} ({c['n_fully_specified']:2d}) "
                f"all {c['all']!s:>6} | calls {c['exec_tool_calls']!s:>5} env {c['env_actions']!s:>5} turns {c['exec_turns']!s:>5} "
                f"prompt {c['exec_prompt_tokens']!s:>8} $exec {c['exec_cost_usd']!s:>8} $learn/serv {c['learner_cost_per_serving_task_usd']!s:>8} "
                f"$total {c['total_cost_per_task_usd']!s:>8} | guard {c['guard_fired']}/{c['guard_overridden']} fin {c['finished']} stopped {c['stopped']}")
    print("== per arm and stream (test tasks; guard = fired/overridden)")
    for arm, by in per.items():
        print(f"-- {arm}")
        for label, e in by.items():
            for k, c in e.items():
                if k != "stream" and c["n"]:
                    print(line(f"{label} {k}", c))
            if "stream" in e:
                s = e["stream"]
                print(f"  {label} stream: served {s['n_serving']} {s['serving_by_window']} complete={s['complete']} stopped {s['serving_stopped']} "
                      f"finished {s['serving_finished']}")
                print(f"     serving score per window {json.dumps(s['serving_score'])}")
                print(f"     cost: serving executor {s['serving_exec_cost_usd']} learner {s['learner_cost_usd']} "
                      f"({s['learner_cost_per_serving_task_usd']}/served task; serving total {s['serving_total_cost_per_task_usd']}/served task); "
                      f"ledger learn run {s['ledger_learn_run_usd']} of which not 'act' {s['ledger_non_act_usd']} {s['ledger_by_purpose']}")
                print(f"     serving guard fired/overridden {s['serving_guard_fired']}/{s['serving_guard_overridden']}; recheck demotions "
                      f"{s['recheck_demotions']} (of settled {s['recheck_demotions_of_settled']}), auto settled {s['recheck_settled']}; "
                      f"skill calls in serving {s['skill_calls_serving']}; skill library {s['skills_library_last']}")
                print(f"     learner sessions: {json.dumps(s['learner'])}")
    print("== pooled (task value = mean over the arm's streams)")
    for arm, e in pooled.items():
        print(f"  {arm:5} n={e['n_tasks']} Hidden {e['hidden']} FS {e['fully_specified']} all {e['all']} | calls {e['exec_tool_calls']} "
              f"env {e['env_actions']} turns {e['exec_turns']} prompt {e['exec_prompt_tokens']} $exec {e['exec_cost_usd']} "
              f"$learn/serv {e['learner_cost_per_serving_task_usd']} $total {e['total_cost_usd']}")
        print("        per window: " + "  ".join(f"{w} H {c['hidden']} FS {c['fully_specified']} all {c['all']} (n={c['n']})" for w, c in e["per_window"].items()))
    print("== questions: paired differences [mean, lo, hi, n tasks], bootstrap over tasks; *_rel = ratio of means - 1")
    for q, e in qs.items():
        p = e["pooled"]
        print(f"-- {q}: {e['contrast']} (n tasks {p.get('n_tasks')})")
        if not p.get("n_tasks"):
            continue
        print(f"   score all {p['score_all']} hidden {p['score_hidden']} FS {p['score_fully_specified']}")
        for m in (*EFFORT, "total_cost_usd"):
            print(f"   {m:20} {p[m]} rel {p[m + '_rel']}")
        print("   per window score all: " + "  ".join(f"{w} {c.get('score_all')}" for w, c in e["per_window"].items()))
        print("   per window score hidden: " + "  ".join(f"{w} {c.get('score_hidden')}" for w, c in e["per_window"].items()))
        print("   per window score FS: " + "  ".join(f"{w} {c.get('score_fully_specified')}" for w, c in e["per_window"].items()))
        for k, s in e["per_stream"].items():
            if s.get("n_tasks"):
                print(f"   {k:22} n={s['n_tasks']} score all {s['score_all']} hidden {s['score_hidden']} FS {s['score_fully_specified']} | "
                      + " ".join(f"{m} {s[m]} ({s.get(m + '_rel')})" for m in (*EFFORT, "total_cost_usd")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
