"""Criterion-A task-score ablation (separately pre-registered; results/p2_dev/acceptance/PREREG_live_A_taskablation.md).

Arms, per probe (each probe starts from a fresh copy; nothing learned during the probes is kept):
  * ``learned``: criterion A's final system (knowledge repository + world model, ``A/ab_live/system`` at t=52);
  * ``fresh``:   a new SWMv2 (empty repository, fresh world model), state t set to 52 like the learned arm.
Both: A's stored SWMConfig with L1, L2 and L3 off (``l1=False, l2=False, l3_every=0``, no learner LLM,
``learn=False``); L0 in-task observation and notes stay on (no LLM). Same executor: ds-flash, thinking off.

Probes: the 35 sales development tasks A never saw, ``S[52:87]`` with ``S`` = sorted sales dev names shuffled by
``random.Random(0)`` (the order every live acceptance run used); 3 repetitions per arm; repetition-major order; task
order within a repetition shuffled by ``random.Random(SEED + rep)``; which arm runs first in a pair by the same RNG.

    plan                      print the run list and its sha256 (no calls)
    run --shard I --nshards N execute this shard's pairs (live: needs SWM_COST_LEDGER = the track ledger)
    analyze                   write summary.json and RESULTS_live_A_taskablation.md from the rows

Run with the AutomationBench venv and ``SWM_SRC=<frozen snapshot>/src`` (the code that produced A's system).
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import gzip
import hashlib
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

SRC = os.environ.get("SWM_SRC")
if SRC:
    sys.path.insert(0, SRC)

SEED = 20261210
REPS = 3
ARMS = ("learned", "fresh")
T_A = 52  # criterion A's final logical time (ckpt state t)
DEFAULT_BASE = "/home/user/agentrs/swm/results/p2_dev/acceptance/A/ab_live/system"
DEFAULT_OUT = "/home/user/agentrs/swm/results/p2_dev/acceptance/A_taskablation"
DEFAULT_WORK = "/home/user/swm_ext/p2_ablation_work"
TRACK_LEDGER = "/home/user/agentrs/swm/results/cost_ledger.jsonl"


# ------------------------------------------------------------------------------------------------ plan
def sales_order() -> list[str]:
    from swm2.envs.ab import dev_task_names
    names = [x for x in dev_task_names() if x.startswith("sales.")]
    random.Random(0).shuffle(names)
    return names


def probes() -> list[str]:
    s = sales_order()
    if len(s) != 87:
        raise SystemExit(f"expected 87 sales dev tasks, found {len(s)}")
    return s[52:87]


def plan(reps: int = REPS) -> list[dict[str, Any]]:
    """Pairs in execution order: repetition-major; within a repetition a seeded task order and arm order."""
    out = []
    for rep in range(1, reps + 1):
        rng = random.Random(SEED + rep)
        tasks = probes()
        rng.shuffle(tasks)
        for pos, ref in enumerate(tasks):
            first = "learned" if rng.random() < 0.5 else "fresh"
            out.append({"pair": len(out), "rep": rep, "pos": pos, "ref": ref,
                        "order": [first, "fresh" if first == "learned" else "learned"]})
    return out


def plan_sha(p: list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ guard
class Guard:
    """Wraps the executor client: refuses a call once the ledger spend of the run id reaches the cap (all
    processes); in DeepSeek peak hours (swm.llm._deepseek_is_peak) it waits for off-peak instead of calling."""

    def __init__(self, llm: Any, run_id: str, cap: float, ledger: Path, log: Any) -> None:
        self.llm, self.run_id, self.cap, self.ledger, self.log = llm, run_id, cap, ledger, log
        self.calls = 0

    def spend(self) -> float:
        tot = 0.0
        with open(self.ledger) as f:
            for line in f:
                if self.run_id in line:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if r.get("run_id") == self.run_id:
                        tot += float(r.get("cost_usd", 0.0))
        return tot

    def chat(self, messages: Any, **kw: Any) -> Any:
        from swm.llm import BudgetExceeded, _deepseek_is_peak
        while _deepseek_is_peak():
            self.log(f"peak hour: waiting ({dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')})")
            time.sleep(60)
        s = self.spend()
        if s >= self.cap:
            raise BudgetExceeded(f"run {self.run_id} reached cap ${self.cap:.2f} (ledger ${s:.4f})")
        self.calls += 1
        return self.llm.chat(messages, **kw)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.llm, name)


# ------------------------------------------------------------------------------------------------ run
def frozen_config(base: Path) -> Any:
    from swm2.core import SWMConfig
    st = json.loads((base / "ckpt" / "state.json").read_text())
    names = {f.name for f in dataclasses.fields(SWMConfig)}
    cfg = SWMConfig(**{k: v for k, v in st["config"].items() if k in names})
    return dataclasses.replace(cfg, l1=False, l2=False, l3_every=0)


def make_system(arm: str, base: Path, root: Path, cfg: Any, executor: Any) -> Any:
    from swm2.core import SWMv2
    if root.exists():
        shutil.rmtree(root)
    if arm == "learned":
        root.mkdir(parents=True)
        shutil.copytree(base / "knowledge", root / "knowledge", symlinks=True)
        shutil.copytree(base / "ckpt", root / "ckpt", symlinks=True)
        swm = SWMv2.load(root, config=cfg, executor_llm=executor, skills=None)
        if swm.repo.head != json.loads((base / "ckpt" / "state.json").read_text())["repo_head"]:
            raise RuntimeError("learned copy does not start at A's checkpoint head")
    else:
        swm = SWMv2(root, cfg, executor_llm=executor, skills=None)
        swm.state["t"] = T_A  # same logical time as the learned arm
    if swm.l1 is not None or swm.l2 is not None:
        raise RuntimeError("learner must be frozen (L1 and L2 off)")
    return swm


def run_one(item: dict[str, Any], arm: str, a: argparse.Namespace, executor: Any, cfg: Any) -> dict[str, Any]:
    from swm2.envs.ab import ABDev
    base, work, out = Path(a.base), Path(a.work), Path(a.out)
    root = work / f"s{a.shard}_{arm}_r{item['rep']}_p{item['pos']:02d}"
    t0 = time.time()
    row: dict[str, Any] = {"pair": item["pair"], "rep": item["rep"], "pos": item["pos"], "ref": item["ref"],
                           "arm": arm, "shard": a.shard, "started": dt.datetime.now(dt.timezone.utc).isoformat()}
    swm = make_system(arm, base, root, cfg, executor)
    head0 = swm.repo.head
    dev = ABDev([item["ref"]])
    rec = swm.step(dev, item["ref"], learn=False)
    tr = json.loads(Path(rec["trace_path"]).read_text())
    kn, wm = tr.get("knowledge", {}), tr.get("wm", {})
    row.update(status="ok", score=float(rec["feedback"]["score"]), success=bool(rec["feedback"]["success"]),
               stopped=tr.get("stopped"), actions=len(tr.get("transitions", [])),
               knowledge_pulls=len(kn.get("pulls", [])), briefing_tokens=(kn.get("package") or {}).get("tokens"),
               briefing_catalog=len((kn.get("package") or {}).get("catalog_ids", [])),
               wm_predict_calls=len(wm.get("predict_calls", [])), l0_notes=len(tr.get("notes", [])),
               wm_steps=len(wm.get("steps", [])), repo_head_start=head0,
               usage=rec.get("usage_delta"), seconds=round(time.time() - t0, 1))
    tdir = out / "traces" / arm
    tdir.mkdir(parents=True, exist_ok=True)
    with gzip.open(tdir / f"r{item['rep']}_{item['ref']}.json.gz", "wt") as f:
        json.dump(tr, f, default=str)
    shutil.rmtree(root, ignore_errors=True)
    return row


def cmd_run(a: argparse.Namespace) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows_p = out / f"rows_shard{a.shard}.jsonl"
    logf = open(out / f"shard{a.shard}.log", "a")

    def log(msg: str) -> None:
        logf.write(f"{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')} {msg}\n")
        logf.flush()

    done = set()
    if rows_p.exists():  # resume: skip (pair, arm) already finished
        for line in rows_p.read_text().splitlines():
            r = json.loads(line)
            if r.get("status") == "ok":
                done.add((r["pair"], r["arm"]))
    cfg = frozen_config(Path(a.base))
    if a.fake:
        from swm2.core.fakes import ScriptedABExecutor
        executor = None  # a fresh scripted executor per run (it keeps a script position)
    else:
        from swm.llm import DEFAULT_LEDGER, LLMClient
        ledger = Path(os.environ.get("SWM_COST_LEDGER", ""))
        if not ledger.is_file() or DEFAULT_LEDGER != ledger or str(ledger) != TRACK_LEDGER:
            raise SystemExit(f"refused: SWM_COST_LEDGER must be the track ledger {TRACK_LEDGER} (swm.llm books to "
                             f"{DEFAULT_LEDGER})")
        if not a.run_id.startswith("p2acc_live_Aabl_"):
            raise SystemExit("refused: run id must be p2acc_live_Aabl_<date>")
        executor = Guard(LLMClient("ds-flash", run_id=a.run_id, run_cap_usd=a.cap, thinking=False), a.run_id,
                         a.cap, ledger, log)
    items = [p for p in plan(a.reps) if p["pair"] % a.nshards == a.shard]
    if a.limit:
        items = items[: a.limit]
    log(f"start shard {a.shard}/{a.nshards}: {len(items)} pairs, fake={a.fake}, run_id={a.run_id}, cap={a.cap}")
    from swm.llm import BudgetExceeded
    for it in items:
        for arm in it["order"]:
            if (it["pair"], arm) in done:
                continue
            try:
                row = run_one(it, arm, a, executor if executor is not None else ScriptedABExecutor(), cfg)
            except BudgetExceeded as e:
                row = {"pair": it["pair"], "rep": it["rep"], "pos": it["pos"], "ref": it["ref"], "arm": arm,
                       "shard": a.shard, "status": "aborted_cap", "error": str(e)[:300]}
                with open(rows_p, "a") as f:
                    f.write(json.dumps(row, default=str) + "\n")
                log(f"cap reached: stop ({e})")
                return 0
            except Exception as e:  # noqa: BLE001 -- recorded; the pair is then incomplete
                row = {"pair": it["pair"], "rep": it["rep"], "pos": it["pos"], "ref": it["ref"], "arm": arm,
                       "shard": a.shard, "status": "error", "error": f"{type(e).__name__}: {str(e)[:300]}"}
                log(f"error pair {it['pair']} {arm}: {row['error']}")
            with open(rows_p, "a") as f:
                f.write(json.dumps(row, default=str) + "\n")
            log(f"pair {it['pair']} rep {it['rep']} {it['ref']} {arm}: {row.get('status')} "
                f"score={row.get('score')} ({row.get('seconds')}s)")
    log("shard done")
    return 0


# ------------------------------------------------------------------------------------------------ analyze
def boot(xs: list[float], n: int = 2000, seed: int = 0) -> list[float] | None:
    if not xs:
        return None
    rng = random.Random(seed)
    m = sum(xs) / len(xs)
    bs = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return [round(m, 4), round(bs[int(0.025 * n)], 4), round(bs[int(0.975 * n) - 1], 4)]


def ledger_totals(run_id: str) -> dict[str, Any]:
    rows = [json.loads(x) for x in open(TRACK_LEDGER) if run_id in x]
    rows = [r for r in rows if r.get("run_id") == run_id]
    from swm.llm import _deepseek_is_peak
    peak = sum(int(r.get("calls", 1)) for r in rows
               if _deepseek_is_peak(dt.datetime.fromisoformat(r["ts"]).astimezone(dt.timezone.utc)))
    return {"calls": sum(int(r.get("calls", 1)) for r in rows), "usd": round(sum(float(r["cost_usd"]) for r in rows), 6),
            "peak_calls": peak, "first": rows[0]["ts"] if rows else None, "last": rows[-1]["ts"] if rows else None}


def cmd_analyze(a: argparse.Namespace) -> int:
    out = Path(a.out)
    rows = [json.loads(x) for p in sorted(out.glob("rows_shard*.jsonl")) for x in p.read_text().splitlines()]
    ok = {(r["pair"], r["arm"]): r for r in rows if r.get("status") == "ok"}
    pl = plan(a.reps)
    pairs = []
    for p in pl:
        L, F = ok.get((p["pair"], "learned")), ok.get((p["pair"], "fresh"))
        if L and F:
            pairs.append({"pair": p["pair"], "rep": p["rep"], "ref": p["ref"], "learned": L, "fresh": F})
    by_task: dict[str, list[dict[str, Any]]] = {}
    for x in pairs:
        by_task.setdefault(x["ref"], []).append(x)

    def task_means(key: str, pick=lambda x: True) -> list[float]:
        out_ = []
        for ref, xs in sorted(by_task.items()):
            xs = [x for x in xs if pick(x)]
            if xs:
                out_.append(sum(float(x["learned"][key]) - float(x["fresh"][key]) for x in xs) / len(xs))
        return out_

    def arm_mean(arm: str, key: str) -> float | None:
        v = [float(x[arm][key]) for x in pairs]
        return round(sum(v) / len(v), 4) if v else None

    n_err = sum(1 for r in rows if r.get("status") == "error")
    api_err = sum(1 for r in rows if r.get("status") == "ok" and "error" in str(r.get("stopped", "")).lower())
    pulled = {x["ref"] for x in pairs if x["learned"].get("knowledge_pulls", 0) > 0}
    meas = {
        "pairs_complete": len(pairs), "pairs_planned": len(pl), "tasks_with_pairs": len(by_task),
        "reps_complete": sorted({x["rep"] for x in pairs}),
        "mean_score": {"learned": arm_mean("learned", "score"), "fresh": arm_mean("fresh", "score")},
        "mean_success": {"learned": arm_mean("learned", "success"), "fresh": arm_mean("fresh", "success")},
        "primary_score_diff_cluster_ci95": boot(task_means("score")),
        "secondary_success_diff_cluster_ci95": boot(task_means("success")),
        "sensitivity_score_diff_pair_ci95": boot([float(x["learned"]["score"]) - float(x["fresh"]["score"]) for x in pairs]),
        "exploratory": {
            "tasks_where_learned_arm_pulled_knowledge": len(pulled),
            "score_diff_tasks_with_pulls": boot(task_means("score", lambda x: x["ref"] in pulled)),
            "score_diff_tasks_without_pulls": boot(task_means("score", lambda x: x["ref"] not in pulled)),
            "mean_knowledge_pulls": {"learned": arm_mean("learned", "knowledge_pulls"), "fresh": arm_mean("fresh", "knowledge_pulls")},
            "mean_wm_predict_calls": {"learned": arm_mean("learned", "wm_predict_calls"), "fresh": arm_mean("fresh", "wm_predict_calls")},
            "mean_l0_notes": {"learned": arm_mean("learned", "l0_notes"), "fresh": arm_mean("fresh", "l0_notes")},
            "mean_briefing_tokens": {"learned": arm_mean("learned", "briefing_tokens"), "fresh": arm_mean("fresh", "briefing_tokens")},
            "mean_actions": {"learned": arm_mean("learned", "actions"), "fresh": arm_mean("fresh", "actions")},
        },
        "runs": {"ok": sum(1 for r in rows if r.get("status") == "ok"), "error": n_err,
                 "aborted_cap": sum(1 for r in rows if r.get("status") == "aborted_cap"),
                 "stopped": dict(sorted({str(r.get("stopped")): 0 for r in rows}.items()))},
        "invalid_rule": {"api_error_episodes": api_err, "share": round(api_err / max(1, len(ok)), 4),
                         "invalid": api_err / max(1, len(ok)) > 0.20},
    }
    for r in rows:
        if r.get("status") == "ok":
            meas["runs"]["stopped"][str(r.get("stopped"))] = meas["runs"]["stopped"].get(str(r.get("stopped")), 0) + 1
    summary = {"analysis": "A task-score ablation (PREREG_live_A_taskablation.md)", "run_id": a.run_id,
               "plan_sha256": plan_sha(pl), "measured": meas,
               "ledger": ledger_totals(a.run_id) if not a.fake else None,
               "per_task": {ref: [{"rep": x["rep"], "learned": x["learned"]["score"], "fresh": x["fresh"]["score"]}
                                  for x in xs] for ref, xs in sorted(by_task.items())}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({k: meas[k] for k in ("pairs_complete", "mean_score", "primary_score_diff_cluster_ci95",
                                           "secondary_success_diff_cluster_ci95")}, default=str))
    print(json.dumps(summary["ledger"]))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "analyze"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--run-id", default="")
    ap.add_argument("--cap", type=float, default=1.40)
    ap.add_argument("--base", default=DEFAULT_BASE)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--work", default=DEFAULT_WORK)
    ap.add_argument("--fake", action="store_true", help="scripted executor, no paid calls (plumbing check)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N pairs of this shard (dry runs)")
    a = ap.parse_args(argv)
    if a.cmd == "plan":
        p = plan(a.reps)
        print(json.dumps({"probes": probes(), "n_pairs": len(p), "plan_sha256": plan_sha(p), "plan": p}, indent=1))
        return 0
    if a.cmd == "run":
        return cmd_run(a)
    return cmd_analyze(a)


if __name__ == "__main__":
    raise SystemExit(main())
