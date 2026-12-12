"""Paid smoke: frozen executor baseline on AppWorld DEV tasks (no plugins), DeepSeek Flash, off-peak only.

    PYTHONPATH=src /home/user/swm_ext/venvs/appworld_f2/bin/python -m swm2.appworld.smoke --n 4 --cap 0.30

* every call through ``swm.llm.LLMClient`` (run_id ``p2dev_appworld_smoke``, ``run_cap_usd``, thinking off);
* refuses to start in DeepSeek peak hours (01-04 and 06-10 UTC, Mon-Fri; ``swm.llm._deepseek_is_peak``) and stops
  between tasks if peak begins;
* tasks: the first variant of dev-split scenarios in the order of ``sha256("swm-p2-aw-smoke|" + scenario)`` (no
  ground truth or task text is used to choose);
* trajectories, conversations and the per-task summary go to ``OUT_ROOT/smoke/<run_id>/`` (outside the repository);
  stdout prints aggregates only (ids, counts, costs, error classes), never task text.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import re
import time

from swm.llm import LLMClient, _deepseek_is_peak, ledger_spend

from .env import AppWorldDev
from .splits import OUT_ROOT, assert_outside_repo, dev_ids, scenario


def pick_tasks(n: int) -> list[str]:
    scen = sorted({scenario(t) for t in dev_ids("dev")},
                  key=lambda s: hashlib.sha256(f"swm-p2-aw-smoke|{s}".encode()).hexdigest())
    return [f"{s}_1" for s in scen[:n]]


def failure_modes(ep, completed: bool) -> dict[str, int]:
    """Aggregate classes of what went wrong (no task text)."""
    c: collections.Counter = collections.Counter()
    for tr in ep.transitions:
        if tr.ok:
            continue
        m = re.match(r"Error: Response status code is (\d+)", tr.observation)
        if m:
            msg = tr.observation.lower()
            kind = ("auth" if m.group(1) == "401" else "validation" if "validation" in msg else
                    "not-found" if "not exist" in msg or "not found" in msg else f"http-{m.group(1)}")
            c[f"api_error:{kind}"] += 1
        elif "No API named" in tr.observation or "No app named" in tr.observation:
            c["unknown_api"] += 1
        else:
            c["other_error"] += 1
    keys = [f"{(tr.args.get('app') or '')}.{tr.args.get('api') or ''}" if tr.action == "call_api" else tr.action
            for tr in ep.transitions]
    c["doc_lookups"] = sum(1 for tr in ep.transitions if tr.action in ("show_api_doc", "list_apis", "list_apps"))
    c["logins"] = sum(1 for k in keys if k.endswith(".login"))
    c["completed_task"] = int(completed)
    c[f"stopped:{ep.stopped}"] = 1
    return dict(c)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--cap", type=float, default=0.30)
    ap.add_argument("--run-id", default="p2dev_appworld_smoke")
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--max-actions", type=int, default=80)
    ap.add_argument("--tasks", default="")
    a = ap.parse_args()
    if _deepseek_is_peak():
        raise SystemExit(f"DeepSeek peak hours now ({dt.datetime.now(dt.timezone.utc):%H:%M} UTC): not starting")
    out = assert_outside_repo(OUT_ROOT / "smoke" / a.run_id)
    out.mkdir(parents=True, exist_ok=True)
    tasks = a.tasks.split(",") if a.tasks else pick_tasks(a.n)
    llm = LLMClient("ds-flash", run_id=a.run_id, run_cap_usd=a.cap, thinking=False)
    dev = AppWorldDev(tasks, keep_outputs=True, audit_path=OUT_ROOT / "audit" / f"{a.run_id}.jsonl")
    from swm2.runtime import run_task
    rows = []
    for ref in tasks:
        if _deepseek_is_peak():
            print("peak hours began: stopping before", ref)
            break
        spent = ledger_spend(run_id=a.run_id)
        if spent >= a.cap:
            print(f"run cap reached (${spent:.4f}); stopping before {ref}")
            break
        env, task = dev.make(ref)
        t0 = time.time()
        try:
            ep, _ctx = run_task(llm, env, task, [], env_name="appworld", max_turns=a.max_turns,
                                max_actions=a.max_actions, obs_limit=3000, max_tokens=2048)
            fb = dev.evaluate(ref, env, ep)
            completed = env.completed
        finally:
            env.close()
        row = {"task": ref, "success": fb.success, "score": fb.score, "cost_usd": round(ep.usage.cost_usd, 6),
               "llm_calls": ep.usage.calls, "prompt_tokens": ep.usage.prompt_tokens,
               "cached_tokens": ep.usage.cached_tokens, "completion_tokens": ep.usage.completion_tokens,
               "turns": ep.n_turns, "actions": len(ep.transitions),
               "failed_actions": sum(1 for t in ep.transitions if not t.ok), "stopped": ep.stopped,
               "modes": failure_modes(ep, completed), "wall_s": round(time.time() - t0, 1)}
        rows.append(row)
        (out / f"{ref}.json").write_text(json.dumps({**ep.as_dict(), "feedback": fb.as_dict(),
                                                     "messages": ep.messages}, default=str, indent=1))
        print(json.dumps(row))
    summary = {"run_id": a.run_id, "model": "ds-flash", "tasks": len(rows),
               "success": sum(r["success"] for r in rows), "mean_score": round(sum(r["score"] for r in rows) /
                                                                              max(1, len(rows)), 4),
               "cost_usd": round(sum(r["cost_usd"] for r in rows), 6),
               "ledger_run_spend_usd": round(ledger_spend(run_id=a.run_id), 6), "rows": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}))


if __name__ == "__main__":
    main()
