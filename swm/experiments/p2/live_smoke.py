"""Live end-to-end smoke of SWMv2 on 2-4 AutomationBench DEVELOPMENT tasks (L0-L2 live, L1 able to fire).

Run in the AB venv, off-peak only (DeepSeek peak = 01-04 and 06-10 UTC):

    cd /home/user/agentrs/swm && PYTHONPATH=src /home/user/swm_ext/venvs/automationbench/bin/python \
        experiments/p2/live_smoke.py --tasks sales.create_contact_for_account sales.advance_opportunity_stage

Spend guard: every paid call goes through ``swm.llm.LLMClient`` with run ids starting ``p2dev_integ_`` and an explicit
``run_cap_usd``; in addition ``Guarded`` refuses a call once the ledger total of all ``p2dev_integ_*`` run ids reaches
``--total-cap`` (default $0.17, leaving room for one call's overshoot under the team's $0.20 allowance).
Output: ``results/p2_dev/live_smoke/<stamp>/`` (the system root: knowledge repo, checkpoints, journal, per-episode
traces) plus ``summary.json`` with exact ledger spend.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "src"))
# pin the cost ledger to this track's file before swm is imported (under a frozen snapshot swm.llm would otherwise
# book to the snapshot's directory); an explicit SWM_COST_LEDGER wins. Paid runs refuse unless it exists (main()).
LEDGER = Path(os.environ.setdefault("SWM_COST_LEDGER", str(HERE.parents[2] / "results" / "cost_ledger.jsonl")))

from swm.llm import DEFAULT_LEDGER, BudgetExceeded, LLMClient  # noqa: E402
from swm2.core import SWMConfig, SWMv2  # noqa: E402
from swm2.envs.ab import ABDev  # noqa: E402

PREFIX = "p2dev_integ_"
PEAK_HOURS = set(range(1, 4)) | set(range(6, 10))  # UTC, every day (stricter than llm.py's Mon-Fri check)


def prefix_spend(ledger: Path = DEFAULT_LEDGER, prefix: str = PREFIX) -> tuple[float, dict[str, float]]:
    by: dict[str, float] = {}
    if ledger.exists():
        for line in ledger.open():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = str(r.get("run_id", ""))
            if rid.startswith(prefix):
                by[rid] = by.get(rid, 0.0) + float(r.get("cost_usd", 0.0))
    return sum(by.values()), by


class Guarded:
    """LLMClient wrapper: refuse a call when the p2dev_integ_* ledger total reaches the cap or the hour is peak."""

    def __init__(self, llm: LLMClient, total_cap: float) -> None:
        self.llm = llm
        self.total_cap = total_cap
        self.alias = llm.alias

    def chat(self, messages, **kw):
        h = dt.datetime.now(dt.timezone.utc).hour
        if h in PEAK_HOURS:
            raise BudgetExceeded(f"DeepSeek peak hour {h:02d} UTC: refusing paid call")
        spent, _ = prefix_spend()
        if spent >= self.total_cap:
            raise BudgetExceeded(f"{PREFIX}* total ${spent:.4f} reached the cap ${self.total_cap:.2f}")
        return self.llm.chat(messages, **kw)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--model", default="ds-flash")
    ap.add_argument("--exec-cap", type=float, default=0.11)
    ap.add_argument("--learn-cap", type=float, default=0.05)
    ap.add_argument("--total-cap", type=float, default=0.17)
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--tag", default="smoke")
    ap.add_argument("--fake", action="store_true", help="scripted fakes instead of the API (plumbing check, $0)")
    ap.add_argument("--out", default=str(HERE.parents[2] / "results" / "p2_dev" / "live_smoke"))
    a = ap.parse_args(argv)
    if not 2 <= len(a.tasks) <= 4:
        raise SystemExit("2-4 tasks")
    if not a.fake and (DEFAULT_LEDGER != LEDGER or not DEFAULT_LEDGER.is_file()):
        raise SystemExit(f"refused: swm.llm books to {DEFAULT_LEDGER}, not the track's existing ledger file {LEDGER} "
                         "(set SWM_COST_LEDGER); paid calls would go unbooked")
    now = dt.datetime.now(dt.timezone.utc)
    if now.hour in PEAK_HOURS:
        raise SystemExit(f"{now:%H:%M} UTC is DeepSeek peak; run off-peak only")
    spent0, by0 = prefix_spend()
    dev = ABDev(a.tasks)  # refuses anything that is not a development task
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    root = Path(a.out) / stamp
    rid_exec, rid_learn = f"{PREFIX}{a.tag}_exec_{stamp}", f"{PREFIX}{a.tag}_learn_{stamp}"
    if a.fake:
        from swm2.core.fakes import ScriptedABExecutor, ScriptedL1, ScriptedL2
        ex, le, l1 = ScriptedABExecutor(), ScriptedL2(), ScriptedL1()
        root = Path(a.out) / f"fake_{stamp}"
    else:
        ex = Guarded(LLMClient(a.model, run_id=rid_exec, run_cap_usd=a.exec_cap, thinking=False), a.total_cap)
        le = l1 = Guarded(LLMClient(a.model, run_id=rid_learn, run_cap_usd=a.learn_cap, thinking=False), a.total_cap)
    cfg = SWMConfig(engine="E4", l3_every=len(a.tasks), max_turns=a.max_turns, max_actions=40, l2_max_turns=8,
                    l2_max_tool_calls=20, l2_max_tokens=2500, l2_max_writes=12, l1_max_calls=2, exec_max_tokens=3000)
    from swm2.envs.ab import ab_is_read
    swm = SWMv2(root, cfg, executor_llm=ex, learner_llm=le, l1_llm=l1, is_read=ab_is_read)
    t0 = time.time()
    recs, errors = [], []
    for ref in a.tasks:
        try:
            recs.append(swm.step(dev, ref))
        except BudgetExceeded as e:
            errors.append({"ref": ref, "error": str(e)})
            break
        print(json.dumps({"ref": ref, "feedback": recs[-1]["feedback"], "l1_chains": recs[-1]["l1_chains"],
                          "l2_commits": len(recs[-1].get("l2", {}).get("commits", []))}), flush=True)
    spent1, by1 = prefix_spend()
    summary = {
        "label": "live smoke (2-4 AB dev tasks; integration check, not evidence of learning)",
        "started": now.isoformat(), "seconds": round(time.time() - t0, 1), "model": a.model,
        "run_ids": {"executor": rid_exec, "learner": rid_learn}, "caps": {"exec": a.exec_cap, "learn": a.learn_cap,
                                                                          "total": a.total_cap},
        "spend_usd": {"this_run": round(spent1 - spent0, 6), "by_run_id": {k: round(v - by0.get(k, 0.0), 6)
                                                                         for k, v in by1.items()},
                      "p2dev_integ_total_after": round(spent1, 6)},
        "usage_by_role": swm.usage.as_dict(), "errors": errors,
        "episodes": [{k: r.get(k) for k in ("episode", "ref", "feedback", "summary", "l1_chains", "l2", "l3",
                                             "usage_delta", "trace_path")} for r in recs],
        "digests": swm.digests(),
    }
    summary["repo_history"] = swm.export_repo_history(root)  # committable bundle; live repo stays in place
    (root / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary["spend_usd"]), root)
    swm.close()  # stop the world model's program sandbox worker, if one was started
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
