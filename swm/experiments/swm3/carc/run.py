"""SWM3 on Continual-ARC (github.com/unifyai/continual-arc @ 1abf1eb, arXiv 2611.14505): shake-down driver.

    stream  --name N --arm ours|reset --config arc2-smoke --seed 0 --rounds R --cap USD [--fake] [--resume]
            ours:  the stateful learner (skills + knowledge stores) over the first R rounds of the stream.
            reset: the SAME learner on the benchmark's own reference schedule (``Schedule.reset_each()``: the learner
                   is wiped before every instance; ``continual-arc schedule make --reset-each``).
    test    --name N --from STREAM --test held-out|seen --arm ours|reset --cap USD [--limit K] [--fake]
            ours:  one round, every instance from the stream's final state, frozen (nothing learnt on one instance
                   reaches another; nothing is written). reset: width 1, the learner wiped before each instance.
            A seen test after a CUT stream serves only the tasks the cut stream met (the rest were never seen).
    report  --names N1 N2 ...     count-only table of the summaries.

Runs ONLY inside the Colima VM (experiments/swm3/carc/vm.sh). The benchmark's run directory (records with real task
ids, the schedule, the learner's state, our trace) stays on the VM's own disk under $CARC_WORK/<name>/; what is written
to the repository (results/swm3/carc/<name>/summary.json) holds counts and per-position costs only: tasks appear as
ordinals in order of first appearance, never by id, and no grid or program text is written there.

Seeds 1-2 and the task blocks of users 1-3 of ``arc2`` are sealed: this driver refuses any seed but 0 and any
configuration but the smoke ones unless --unsealed is passed (it is not, in the shake-down).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve()
TRACK = HERE.parents[3]
sys.path.insert(0, str(TRACK / "src"))
RESULTS = TRACK / "results" / "swm3" / "carc"
RUN_PREFIX = "p3x_carc_"


# ------------------------------------------------------------------------------------------------ memory watchdog
def _meminfo() -> dict[str, int]:
    out = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":", 1)
        out[k] = int(v.split()[0]) // 1024
    return out


def _rss_mb() -> int:
    for line in open("/proc/self/status"):
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) // 1024
    return 0


def wait_for_memory(min_mb: int = 120, patience_s: int = 900) -> None:
    """The VM is shared (4 GB, other live jobs): do not start work while it is nearly out of memory."""
    t0 = time.time()
    while _meminfo().get("MemAvailable", 10 ** 6) < min_mb and time.time() - t0 < patience_s:
        time.sleep(10)


def watchdog(limit_mb: int = 900) -> None:
    def loop() -> None:
        while True:
            if _rss_mb() > limit_mb:
                sys.stderr.write(f"carc watchdog: own RSS above {limit_mb} MB; stopping (the run is resumable)\n")
                os._exit(75)
            time.sleep(5)
    threading.Thread(target=loop, daemon=True).start()


# ------------------------------------------------------------------------------------------------ schedules
def sealed_check(a: argparse.Namespace) -> None:
    if a.seed != 0:
        sys.exit("sealed: only seed 0 is open (seeds 1 and 2 are kept for the final test)")
    if a.unsealed:
        return
    if not a.config.endswith("-smoke"):
        sys.exit("sealed: only the smoke configurations are open in the shake-down")


def stream_schedule(config: str, seed: int, rounds: int, reset: bool):
    from continual_arc.configs import build_schedule
    s = build_schedule(config, seed, epilogue=False)
    if rounds and rounds < len(s.slots):
        s = s.first_rounds(rounds)
    return s.reset_each() if reset else s


def test_schedule_for(config: str, seed: int, test: str, tasks_met: set[str] | None, limit: int, width1: bool,
                      offset: int = 0):
    from continual_arc.configs import test_schedule
    from continual_arc.schedule import Schedule, Slot
    s = test_schedule(config, seed, test)
    slots = [x for x in s.slots if tasks_met is None or test != "seen" or x.task_id in tasks_met]
    slots = slots[offset:]                               # (frozen instances are independent: a test may run in parts)
    if limit:
        slots = slots[:limit]
    slots = [Slot(x.task_id, x.instance_seed, x.phase, reset_before=width1, user=0 if width1 else i)
             for i, x in enumerate(slots)]
    meta = {**s.meta, "width": 1 if width1 else len(slots), "shakedown_subset": len(slots) != len(s.slots)}
    return Schedule(name=s.name + ("-w1" if width1 else ""), seed=s.seed, slots=slots,
                    sources={t: src for t, src in s.sources.items() if any(x.task_id == t for x in slots)},
                    meta=meta, users=1 if width1 else len(slots))


# ------------------------------------------------------------------------------------------------ run + summary
def make_llm(a: argparse.Namespace):
    """The proposer. ``claude-*``: Anthropic Messages API (ANTHROPIC_API_KEY from the environment); anything else:
    the OpenAI-compatible client (``ds-flash``: DeepSeek, DEEPSEEK_API_KEY). Both book to the track's cost ledger."""
    run_id = RUN_PREFIX + a.name
    if a.model.startswith("claude-"):
        from swm2.llm_anthropic import AnthropicChat
        llm = AnthropicChat(a.model, run_id=run_id, run_cap_usd=float(a.cap), effort=a.effort or None,
                            timeout_s=900.0)
        llm._fallbacks = False   # no server-side model fallback on a refusal: the same model or nothing
        llm.spend()      # the first read of the ledger is the whole file: once, here, not once per thread of a wave
        return llm
    from swm.llm import LLMClient
    think = None if a.learner == "ens" else False     # ens: the model's default reasoning, bounded by max_tokens
    return LLMClient(a.model, run_id=run_id, run_cap_usd=float(a.cap), thinking=think, effort=a.effort or None,
                     timeout_s=900.0)


def make_learner(a: argparse.Namespace, *, arm: str, state: dict | None, frozen: bool, trace: Path):
    from swm2.carc.learner import FakeLLM, SWMCarcLearner
    fh = trace.open("a")

    def log(ev: dict) -> None:
        fh.write(json.dumps(ev) + "\n")
        fh.flush()

    if a.learner == "ens":
        from swm2.carc.ensemble import EnsembleCarcLearner
        learn = arm == "ours" and not frozen
        strong = None
        if a.strong_model and not a.fake:
            import copy
            b = copy.copy(a)
            b.model, b.name, b.cap, b.effort = a.strong_model, a.name + "_strong", a.strong_cap, ""
            strong = make_llm(b)
        return EnsembleCarcLearner(
            FakeLLM() if a.fake else make_llm(a), k=a.k, min_agree=a.min_agree, max_calls=a.max_calls,
            max_buy=a.max_buy, first_demos=a.first_demos, max_tokens=a.max_tokens, posthoc_calls=a.posthoc_calls,
            parallel=1 if a.fake else a.parallel, learn=learn, escalate_effort=a.escalate_effort, split_rule=a.split_rule,
            strong_llm=strong, esc_after=a.esc_after, esc_calls=a.esc_calls, strong_max_tokens=a.strong_max_tokens, learn_knowledge=learn and not a.no_knowledge,
            use_knowledge=not a.no_knowledge, state=state, restore_on_reset=frozen, log=log)
    kw = dict(run_id=RUN_PREFIX + a.name, cap_usd=a.cap, plan=a.plan, max_tokens=a.max_tokens,
              think_max_tokens=a.think_max_tokens, first_demos=a.first_demos, max_buy=a.max_buy, frozen=frozen,
              state=state,
              learn_knowledge=(arm == "ours" and not frozen and not a.no_knowledge), log=log)
    return SWMCarcLearner(FakeLLM() if a.fake else None, model=a.model, **kw)


def summarize(name: str, work: Path, extra: dict) -> dict:
    """Counts only. Tasks are ordinals in order of first appearance in THIS run."""
    recs = [json.loads(x) for x in (work / "records.jsonl").read_text().splitlines() if x.strip()]
    open_round = 0
    if not recs and (work / "round.jsonl").exists():
        # a frozen test that was cut: only the instances that had ENDED are known (the cheap ones end first, so
        # this is not a sample of the test); the count is carried in the summary as ``ended_of_cut_round``
        recs = sorted((json.loads(x) for x in (work / "round.jsonl").read_text().splitlines() if x.strip()),
                      key=lambda r: r["step"])
        open_round = len(recs)
    extra = {**extra, "ended_of_cut_round": open_round}
    cfg = json.loads((work / "config.json").read_text())
    max_cost = cfg["attempt_cap"] + cfg["demo_cost"] * cfg["demo_cap"]
    order: dict[str, int] = {}
    rows = []
    for r in recs:
        res = r.get("resources") or {}
        rows.append({"step": r["step"], "task": order.setdefault(r["task_id"], len(order)),
                     "exposure": r["exposure_index"], "gap": r["gap"], "phase": r["phase"], "cost": r["cost"],
                     "solved": bool(r["solved"]), "demos": r["demo_requests"], "wrong": r["wrong_attempts"],
                     "gave_up": bool(r["gave_up"]), "llm_calls": int(res.get("llm_calls", 0)),
                     "usd": round(float(res.get("cost_usd", 0.0)), 5), "reuse_hit": int(res.get("reuse_hits", 0)),
                     "reuse_miss": int(res.get("reuse_misses", 0))})
    n = len(rows)
    # the learner's own trace (ensemble learner): counts only, joined by stream position
    trace = {}
    if (work / "trace.jsonl").exists():
        for line in (work / "trace.jsonl").read_text().splitlines():
            if line.strip():
                ev = json.loads(line)
                trace[ev["step"]] = ev
    agreement: dict[str, dict[str, int]] = {}
    for x in rows:
        ev = trace.get(x["step"])
        if ev is None or "submits" not in ev:
            continue
        subs = ev["submits"]
        x.update(calls=ev["calls"], waves=ev["waves"], forced=ev["forced"], splits=ev["splits"],
                 stored_at_open=ev["stored_at_open"], live_at_open=ev["live_at_open"], n_pos_open=ev["n_pos_open"],
                 members_ok=sum(1 for m in ev.get("members", []) if m[2]), submits=len(subs),
                 first_submit=(subs[0]["kind"] if subs else None),
                 first_correct=(bool(subs[0]["correct"]) if subs else None),
                 zero_cost_reuse=bool(subs and subs[0]["correct"] and not ev["calls"] and not ev["bought"]),
                 posthoc=ev.get("posthoc"), stored=ev.get("stored"), esc_used=ev.get("esc_used", 0),
                 esc_live=bool(ev.get("esc_live")), esc_trigger=ev.get("esc_trigger"))
        for i, sb in enumerate(subs):
            kind = sb["kind"] + (f"_{min(sb['live'], 3)}{'+' if sb['live'] >= 3 else ''}" if sb["kind"] == "unanimous" else "")
            for label in (kind, "first:" + kind) if i == 0 else (kind,):
                d = agreement.setdefault(label, {"n": 0, "correct": 0})
                d["n"] += 1
                d["correct"] += int(bool(sb["correct"]))
    extra = {**extra, "agreement": agreement}

    def agg(sel: list[dict]) -> dict:
        if not sel:
            return {"n": 0}
        return {"n": len(sel), "budget_used_pct": round(100 * sum(x["cost"] for x in sel) / (max_cost * len(sel)), 2),
                "mean_cost": round(sum(x["cost"] for x in sel) / len(sel), 3),
                "solve_rate": round(sum(x["solved"] for x in sel) / len(sel), 3),
                "mean_demos": round(sum(x["demos"] for x in sel) / len(sel), 2),
                "mean_wrong": round(sum(x["wrong"] for x in sel) / len(sel), 2),
                "llm_calls": sum(x["llm_calls"] for x in sel), "usd": round(sum(x["usd"] for x in sel), 4),
                **({"mean_calls": round(sum(x["calls"] for x in sel) / len(sel), 2),
                    "mean_waves": round(sum(x["waves"] for x in sel) / len(sel), 2),
                    "mean_splits": round(sum(x["splits"] for x in sel) / len(sel), 2),
                    "zero_cost_reuse": sum(x["zero_cost_reuse"] for x in sel),
                    "first_submit_correct": sum(1 for x in sel if x["first_correct"]),
                    "derived": sum(1 for x in sel if x["waves"] > 0),
                    "derived_mean_calls": round(sum(x["calls"] for x in sel if x["waves"] > 0)
                                                / max(1, sum(1 for x in sel if x["waves"] > 0)), 2)}
                   if all("waves" in x for x in sel) else {})}

    by_exposure = {}
    for lo, hi, label in ((0, 0, "first"), (1, 2, "2nd-3rd"), (3, 5, "4th-6th"), (6, 10 ** 6, "7th+")):
        by_exposure[label] = agg([x for x in rows if lo <= x["exposure"] <= hi])
    thirds = {f"third_{k + 1}": agg(rows[k * n // 3:(k + 1) * n // 3]) for k in range(3)} if n >= 6 else {}
    out = {"name": name, "benchmark": "unifyai/continual-arc@1abf1eb", "max_cost": max_cost, "all": agg(rows),
           "by_exposure": by_exposure, "by_stream_third": thirds, "n_tasks": len(order), "rows": rows, **extra}
    d = RESULTS / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "summary.json").write_text(json.dumps(out, indent=1))
    return out


def run_one(a: argparse.Namespace, schedule, *, arm: str, state: dict | None, frozen: bool, salt_from: Path | None,
            extra: dict) -> dict:
    from continual_arc.runner import run
    work = Path(os.environ.get("CARC_WORK", Path.home() / "swm" / "runs" / "carc")) / a.name
    if work.exists() and not a.resume:
        if (work / "records.jsonl").exists() and not a.force:
            sys.exit(f"{work} holds a run; pass --resume or --force")
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    if salt_from is not None and not (work / "alias-salt").exists():
        shutil.copy(salt_from / "alias-salt", work / "alias-salt")     # the names the stream gave its tasks
    learner = make_learner(a, arm=arm, state=state, frozen=frozen, trace=work / "trace.jsonl")
    t0 = time.time()

    def progress(rec, _n) -> None:
        wait_for_memory()
        c = learner.c
        print(f"[{a.name}] step {rec.step:3d} cost {rec.cost:4.1f} solved {int(rec.solved)} demos {rec.demo_requests} "
              f"wrong {rec.wrong_attempts} | calls {int(c['llm_calls'])}(T{int(c.get('think_calls', 0))})+{int(c['learner_calls'])} "
              f"${c['cost_usd']:.4f} skills {len(learner.stores.state['skills'])} "
              f"reuse {int(c['reuse_hits'])}/{int(c['reuse_tries'])} cut {int(c['truncated'])} {time.time() - t0:.0f}s", flush=True)

    stopped = None
    try:
        run(learner, schedule, out_dir=work, progress=progress, learner_name=f"swm-carc-{arm}", resume=a.resume)
    except Exception as e:  # noqa: BLE001 -- a spend cap or provider failure: keep what whole rounds were played
        stopped = f"{type(e).__name__}: {str(e)[:200]}"
        print(f"[{a.name}] STOPPED: {stopped}", flush=True)
    final = learner.state()
    if not frozen and arm == "ours":
        (work / "final-state.json").write_text(json.dumps(final))
    counters = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in learner.c.items()}
    extra = {**extra, "strong_off": getattr(learner, "strong_off", None)}
    return summarize(a.name, work, {**extra, "arm": arm, "frozen": frozen, "stopped": stopped, "counters": counters,
                                    "stores": learner.stores.counts(), "model": "fake" if a.fake else a.model,
                                    "settings": {
                                        "plan": a.plan, "first_demos": a.first_demos, "max_buy": a.max_buy,
                                        "max_tokens": a.max_tokens, "think_max_tokens": a.think_max_tokens,
                                        "cap_usd": a.cap, "learner": a.learner, "k": a.k, "min_agree": a.min_agree,
                                        "max_calls": a.max_calls, "posthoc_calls": a.posthoc_calls,
                                        "effort": a.effort, "escalate_effort": a.escalate_effort, "parallel": a.parallel, "split_rule": a.split_rule, "strong_model": a.strong_model, "strong_cap": a.strong_cap,
                                        "esc_after": a.esc_after, "esc_calls": a.esc_calls, "no_knowledge": a.no_knowledge},
                                    "wall_s": round(time.time() - t0)})


def cmd_stream(a: argparse.Namespace) -> None:
    sealed_check(a)
    s = stream_schedule(a.config, a.seed, a.rounds, reset=(a.arm == "reset"))
    out = run_one(a, s, arm=a.arm, state=None, frozen=False, salt_from=None,
                  extra={"kind": "stream", "config": a.config, "seed": a.seed, "rounds": len(s.slots)})
    print(json.dumps({k: out[k] for k in ("all", "by_exposure", "by_stream_third", "counters", "stores", "stopped")},
                     indent=1))


def cmd_test(a: argparse.Namespace) -> None:
    sealed_check(a)
    base = Path(os.environ.get("CARC_WORK", Path.home() / "swm" / "runs" / "carc"))
    src = base / a.from_
    sched = json.loads((src / "schedule.json").read_text())
    met = {x["task_id"] for x in sched["slots"]}
    reset = a.arm == "reset"
    s = test_schedule_for(a.config, a.seed, a.test, met, a.limit, width1=reset, offset=a.offset)
    state = None if reset else json.loads((src / "final-state.json").read_text())["stores"]
    out = run_one(a, s, arm=a.arm, state=state, frozen=not reset, salt_from=src,
                  extra={"kind": f"test:{a.test}", "config": a.config, "seed": a.seed, "from": a.from_,
                         "instances": len(s.slots)})
    print(json.dumps({k: out[k] for k in ("all", "counters", "stores", "stopped")}, indent=1))


def cmd_report(a: argparse.Namespace) -> None:
    print(f"{'run':28s} {'n':>3s} {'budget%':>8s} {'solve':>6s} {'demos':>6s} {'wrong':>6s} {'calls':>6s} {'usd':>7s}")
    for name in a.names:
        s = json.loads((RESULTS / name / "summary.json").read_text())
        x = s["all"]
        print(f"{name:28s} {x['n']:3d} {x['budget_used_pct']:8.2f} {x['solve_rate']:6.3f} {x['mean_demos']:6.2f} "
              f"{x['mean_wrong']:6.2f} {x['llm_calls']:6d} {x['usd']:7.4f}")
        for label, e in s.get("by_exposure", {}).items():
            if e.get("n"):
                print(f"    exposure {label:8s} n={e['n']:3d} budget {e['budget_used_pct']:6.2f}% solve {e['solve_rate']:.3f}")


def cmd_curve(a: argparse.Namespace) -> None:
    """Two runs of the same instances side by side (position, task ordinal, exposure, charge of each)."""
    A, B = (json.loads((RESULTS / n / "summary.json").read_text()) for n in a.names[:2])
    rb = {r["step"]: r for r in B["rows"]}
    print(f"step task exp | {a.names[0]:>12s} | {a.names[1]:>12s}")
    for r in A["rows"]:
        o = rb.get(r["step"])
        print(f"{r['step']:4d} {r['task']:4d} {r['exposure']:3d} | {r['cost']:5.1f} {'ok ' if r['solved'] else 'FAIL'} "
              f"{'reuse' if r['reuse_hit'] else '     '} | " + (f"{o['cost']:5.1f} {'ok ' if o['solved'] else 'FAIL'}" if o else "   -"))
    both = [r["step"] for r in A["rows"] if r["step"] in rb]
    for label, lo, hi in (("first", 0, 0), ("2nd-3rd", 1, 2), ("4th-6th", 3, 5), ("7th+", 6, 10 ** 6), ("all", 0, 10 ** 6)):
        sel = [r for r in A["rows"] if r["step"] in rb and lo <= r["exposure"] <= hi]
        if sel:
            m = A["max_cost"] * len(sel)
            print(f"exposure {label:8s} n={len(sel):3d}  {a.names[0]} budget {100 * sum(r['cost'] for r in sel) / m:5.1f}% "
                  f"solve {sum(r['solved'] for r in sel) / len(sel):.2f} | {a.names[1]} budget "
                  f"{100 * sum(rb[r['step']]['cost'] for r in sel) / m:5.1f}% "
                  f"solve {sum(rb[r['step']]['solved'] for r in sel) / len(sel):.2f}")
    print(f"paired on {len(both)} instances")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(q: argparse.ArgumentParser) -> None:
        q.add_argument("--name", required=True)
        q.add_argument("--arm", choices=("ours", "reset"), required=True)
        q.add_argument("--config", default="arc2-smoke")
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--cap", type=float, required=True, help="USD cap of this run id in the cost ledger")
        q.add_argument("--model", default="ds-flash")
        q.add_argument("--plan", default="fffTff", help="model calls per instance: f = no reasoning, T = reasoning")
        q.add_argument("--think-max-tokens", type=int, default=28000)
        q.add_argument("--no-knowledge", action="store_true")
        q.add_argument("--max-tokens", type=int, default=6000)
        q.add_argument("--first-demos", type=int, default=2)
        q.add_argument("--max-buy", type=int, default=4)
        q.add_argument("--learner", choices=("v1", "ens"), default="v1",
                       help="v1: one program per task (the shake-down); ens: suite + ensemble (swm2.carc.ensemble)")
        q.add_argument("--k", type=int, default=5, help="ens: programs per task")
        q.add_argument("--min-agree", type=int, default=3, help="ens: consistent programs that must agree")
        q.add_argument("--max-calls", type=int, default=24, help="ens: model calls per instance (the per-instance cap)")
        q.add_argument("--posthoc-calls", type=int, default=10)
        q.add_argument("--parallel", type=int, default=5, help="ens: concurrent model calls of one wave (threads)")
        q.add_argument("--effort", default="")
        q.add_argument("--escalate-effort", default="", help="ens: effort of the waves after a wave with no "
                       "consistent program (e.g. high)")
        q.add_argument("--split-rule", choices=("buy", "majority"), default="buy")
        q.add_argument("--strong-model", default="", help="ens: proposer a task is escalated to (e.g. claude-opus-5-5)")
        q.add_argument("--strong-cap", type=float, default=1.0, help="USD cap of the strong proposer in this run")
        q.add_argument("--esc-after", type=int, default=2, help="waves without a consistent program before escalation")
        q.add_argument("--esc-calls", type=int, default=3)
        q.add_argument("--strong-max-tokens", type=int, default=12000)
        q.add_argument("--fake", action="store_true")
        q.add_argument("--resume", action="store_true")
        q.add_argument("--force", action="store_true")
        q.add_argument("--unsealed", action="store_true")

    q = sub.add_parser("stream"); common(q); q.add_argument("--rounds", type=int, default=0); q.set_defaults(f=cmd_stream)
    q = sub.add_parser("test"); common(q); q.add_argument("--from", dest="from_", required=True)
    q.add_argument("--test", choices=("held-out", "seen"), required=True); q.add_argument("--limit", type=int, default=0)
    q.add_argument("--offset", type=int, default=0)
    q.set_defaults(f=cmd_test)
    q = sub.add_parser("report"); q.add_argument("--names", nargs="+", required=True); q.set_defaults(f=cmd_report)
    q = sub.add_parser("curve"); q.add_argument("--names", nargs=2, required=True); q.set_defaults(f=cmd_curve)
    a = p.parse_args()
    if a.cmd not in ("report", "curve"):
        if sys.platform != "linux":
            sys.exit("run.py: runs only inside the Colima VM (experiments/swm3/carc/vm.sh)")
        watchdog()
    a.f(a)


if __name__ == "__main__":
    main()
