"""R2.0 cost estimate ($0): per-task paid cost of the AB executor under the official 50-turn protocol, extrapolated
from live A's per-call ledger rows (run p2acc_live_A_20261209, 20 turns / 40 actions, off-peak prices).

Method: per executor turn index, mean ``act`` cost over the episodes that reached that turn; a least-squares line
over turns 0..19 extrapolates turns 20..49 (the prompt grows with every turn; cache discounts included as booked).
Episodes that stopped at the cap (turn or action cap) are extended to 30, 40 or 50 turns (scenarios); episodes that
finished on their own keep their cost. Learner (L1/L2/L3) cost per episode is carried over unchanged.
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

TRACK = Path(__file__).resolve().parents[2]
RUN = "p2acc_live_A_20261209"
EPS = TRACK / "results/p2_dev/acceptance/A/ab_live/system/episodes"


def main() -> int:
    rows = [json.loads(x) for x in (TRACK / "results/cost_ledger.jsonl").read_text().splitlines() if RUN in x]
    rows = [r for r in rows if r.get("run_id") == RUN]
    act = defaultdict(dict)
    other = defaultdict(float)
    ptok = defaultdict(list)
    for r in rows:
        m = r.get("meta") or {}
        ep = m.get("task")
        if r.get("purpose") == "act" and ep is not None:
            act[ep][int(m.get("turn", 0))] = act[ep].get(int(m.get("turn", 0)), 0.0) + float(r["cost_usd"])
            ptok[int(m.get("turn", 0))].append(int(r.get("prompt_tokens", 0)))
        else:
            other[ep or "?"] += float(r["cost_usd"])
    stop = {}
    for p in sorted(EPS.glob("ep*.json")):
        tr = json.loads(p.read_text())
        n_act = len(tr.get("transitions", []))
        stop[tr["episode"]] = "cap" if (tr["stopped"] == "max_turns" or n_act >= 40) else tr["stopped"]
    by_turn = defaultdict(list)
    for ep, d in act.items():
        for t, c in d.items():
            by_turn[t].append(c)
    xs = sorted(t for t in by_turn if t < 20)
    ys = [statistics.mean(by_turn[t]) for t in xs]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    a = my - b * mx
    turn_cost = lambda t: max(0.0, a + b * t)  # noqa: E731
    eps = sorted(act)
    n = len(eps)
    exec_now = sum(sum(act[e].values()) for e in eps)
    learn = sum(other.values())
    capped = [e for e in eps if stop.get(e) == "cap"]
    out = {"run": RUN, "episodes": n, "capped_episodes": len(capped), "fit": {"a": a, "b_per_turn": b},
           "mean_act_cost_per_turn_0_19": [round(y, 6) for y in ys],
           "mean_prompt_tokens_turn": {t: round(statistics.mean(ptok[t])) for t in (0, 5, 10, 15, 19) if ptok[t]},
           "executor_per_task_now": exec_now / n, "learner_per_task": learn / n, "scenarios": {}}
    for T in (30, 40, 50):
        extra = sum(sum(turn_cost(t) for t in range(max(act[e]) + 1, T)) for e in capped)
        out["scenarios"][T] = {"executor_per_task": (exec_now + extra) / n,
                               "total_per_task_with_learning": (exec_now + extra + learn) / n,
                               "executor_only_per_task": (exec_now + extra) / n,
                               "extrapolated_prompt_tokens_at_last_turn": None}
    pt = sorted(ptok)
    if len(pt) > 2:
        px = [t for t in pt if t < 20]
        py = [statistics.mean(ptok[t]) for t in px]
        pmx, pmy = statistics.mean(px), statistics.mean(py)
        pb = sum((x - pmx) * (y - pmy) for x, y in zip(px, py)) / sum((x - pmx) ** 2 for x in px)
        for T in (30, 40, 50):
            out["scenarios"][T]["extrapolated_prompt_tokens_at_last_turn"] = round(pmy + pb * (T - 1 - pmx))
    print(json.dumps(out, indent=1))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
