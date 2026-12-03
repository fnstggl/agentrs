"""RF section 13: replay the adaptive budget reviews logged by live runs under the consequence rule (read-only).

    python cam_live/docs/evidence/RF/replay_budget_reviews.py /workspace/agentrs/runs/cam_live/live > out.json

For every review the run logged (budget_review / budget_extended / budget_review_stalled) the logged evidence is
re-decided with runtime.budget's consequence rule: verified gain, confirmed effects and observed consequences (positive
answers to the environment's own non-goal questions, from the run's outcome events) are progress; new read-only
content counts for at most one review in a row; open consequence questions defer a stall at most twice. The
replay ignores feedback effects (the learner would have seen a stall observation earlier and might have acted
differently): it says when the review would have stopped the run, not what the run would then have done.
"""
import glob
import json
import os
import sys

MAX_INFO, MAX_AWAIT, PROBATION = 1, 2, 1


def replay(run_dir):
    evs = []
    with open(os.path.join(run_dir, "events.jsonl")) as f:
        for line in f:
            try:
                evs.append(json.loads(line))
            except ValueError:
                pass
    reviews, info, wait, stalled, stop_at, out = 0, 0, 0, 0, None, []
    cons = 0
    open_q = 0
    logged_stop = None
    for e in evs:
        t, d = e.get("type"), e.get("data") or {}
        if t == "outcome":
            o, q = d.get("observation") or {}, d.get("query") or {}
            if d.get("query_origin", "environment") == "environment" and not q.get("goal_relevant") \
                    and o.get("status") == "observed" and (o.get("value") or 0) > 0:
                cons += 1
        if t not in ("budget_review", "budget_extended", "budget_review_stalled", "budget_review_awaiting"):
            continue
        ev = d.get("evidence") or {}
        reviews += 1
        gain, eff, new = float(ev.get("verifier_gain") or 0), int(ev.get("verified_effects") or 0), \
            int(ev.get("new_results") or 0)
        n = int(ev.get("environment_actions") or 0)
        novel = n > 0 and ev.get("new_share", 0) >= 0.25 and ev.get("repeat_share", 0) <= 0.5
        if gain > 0 or eff > 0 or cons > 0:
            kind, info, wait, stalled = "progress", 0, 0, 0
        elif novel and info < MAX_INFO:
            kind, info = "information", info + 1
            stalled = 0
        elif open_q > 0 and wait < MAX_AWAIT:
            kind, wait = "awaiting", wait + 1
        else:
            kind, stalled = "stalled", stalled + 1
        cons = 0
        if t == "budget_review_stalled" and (d.get("action") == "stop") and logged_stop is None:
            logged_stop = reviews
        row = {"review": reviews, "logged": t, "logged_progress": bool(ev.get("progress")), "new_results": new,
               "verified_effects": eff, "verifier_gain": gain, "environment_actions": n,
               "operations": ev.get("operations"), "rf": kind}
        out.append(row)
        if kind == "stalled" and stalled > PROBATION and stop_at is None:
            stop_at = reviews
    return {"run": os.path.basename(run_dir.rstrip("/")), "reviews": reviews,
            "logged_progress_reviews": sum(r["logged_progress"] for r in out),
            "logged_stop_review": logged_stop, "rf_progress_reviews": sum(r["rf"] == "progress" for r in out),
            "rf_information_reviews": sum(r["rf"] == "information" for r in out),
            "rf_stop_review": stop_at, "rows": out}


if __name__ == "__main__":
    root = sys.argv[1]
    runs = sorted(d for d in glob.glob(os.path.join(root, "discord-100-live-*")) if os.path.isdir(d))
    res = [replay(r) for r in runs if os.path.exists(os.path.join(r, "events.jsonl"))]
    res = [r for r in res if r["reviews"]]
    json.dump({"rule": {"max_information_reviews": MAX_INFO, "max_awaiting_reviews": MAX_AWAIT,
                        "probation_reviews": PROBATION}, "runs": res}, sys.stdout, indent=1)
