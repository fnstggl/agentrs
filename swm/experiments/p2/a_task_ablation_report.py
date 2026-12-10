"""Render RESULTS_live_A_taskablation.md from the ablation's summary.json, shard rows and launch log ($0).

Applies the reading rules of PREREG_live_A_taskablation.md verbatim; adds the cap-hit counts per arm (the R2.0
protocol finding) as a descriptive line.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

TRACK = Path(__file__).resolve().parents[2]
OUT = TRACK / "results/p2_dev/acceptance/A_taskablation"
DEST = TRACK / "results/p2_dev/acceptance/RESULTS_live_A_taskablation.md"


def reading(ci: list[float] | None) -> str:
    if not ci:
        return "no complete pairs"
    m, lo, hi = ci
    if lo > 0:
        return "what A acquired raises task scores on unseen in-scope tasks"
    if hi < 0:
        return "it lowers task scores"
    return f"no detectable effect at this precision (CI half-width {round((hi - lo) / 2, 3)})"


def fmt(ci: list[float] | None) -> str:
    return "n/a" if not ci else f"{ci[0]:+.4f} [{ci[1]:+.4f}, {ci[2]:+.4f}]"


def main() -> int:
    s = json.loads((OUT / "summary.json").read_text())
    m = s["measured"]
    led = s.get("ledger") or {}
    rows = [json.loads(x) for p in sorted(OUT.glob("rows_shard*.jsonl")) for x in p.read_text().splitlines()]
    ok = [r for r in rows if r.get("status") == "ok"]
    stops = {a: Counter(str(r.get("stopped")) for r in ok if r["arm"] == a) for a in ("learned", "fresh")}
    acts = {a: [r.get("actions", 0) for r in ok if r["arm"] == a] for a in ("learned", "fresh")}
    capped = {a: sum(1 for r in ok if r["arm"] == a and (r.get("stopped") == "max_turns" or r.get("actions", 0) >= 40))
              for a in ("learned", "fresh")}
    n_arm = {a: sum(1 for r in ok if r["arm"] == a) for a in ("learned", "fresh")}
    launch = (OUT / "launch.log").read_text().strip().splitlines()
    ex = m["exploratory"]
    trunc = m["pairs_complete"] < m["pairs_planned"]
    lines = [
        "# Results: A task-score ablation, live (AB dev sales), learned vs fresh system",
        "",
        "Pre-registration: `PREREG_live_A_taskablation.md` (committed 065d7be before any call). Run id "
        f"`{s['run_id']}`. Plan sha256 `{s['plan_sha256']}`. This is a separate analysis; criterion A's verdict "
        "(FAIL) is unchanged.",
        "",
        "## Result",
        "",
        "| measure | learned − fresh, mean [CI95] | reading |",
        "|---|---|---|",
        f"| **primary: score** (cluster bootstrap over tasks) | {fmt(m['primary_score_diff_cluster_ci95'])} | "
        f"{reading(m['primary_score_diff_cluster_ci95'])} |",
        f"| secondary: success (cluster) | {fmt(m['secondary_success_diff_cluster_ci95'])} | "
        f"{reading(m['secondary_success_diff_cluster_ci95'])} |",
        f"| sensitivity: score, pair bootstrap | {fmt(m['sensitivity_score_diff_pair_ci95'])} | not primary |",
        "",
        f"- Mean score: learned {m['mean_score']['learned']}, fresh {m['mean_score']['fresh']}. Mean success: "
        f"learned {m['mean_success']['learned']}, fresh {m['mean_success']['fresh']}.",
        f"- Complete pairs {m['pairs_complete']} of {m['pairs_planned']} planned, over {m['tasks_with_pairs']} tasks; "
        f"repetitions complete: {m['reps_complete']}. {'**Truncated.**' if trunc else 'Not truncated.'}",
        f"- Runs: {m['runs']['ok']} ok, {m['runs']['error']} error, {m['runs']['aborted_cap']} stopped by the cap. "
        f"Invalid rule (> 20% API-error episodes): {m['invalid_rule']['api_error_episodes']} episodes "
        f"({m['invalid_rule']['share']}), invalid = {m['invalid_rule']['invalid']}.",
        "- Flagged tasks (unsatisfiable Slack check): none of the 4 is in `S[52:87]`.",
        "",
        "## Spend",
        "",
        f"- Ledger, run id `{s['run_id']}`: **${led.get('usd')}** over {led.get('calls')} calls; peak-hour calls "
        f"{led.get('peak_calls')}; first call {led.get('first')}, last {led.get('last')}. Cap $1.40.",
        "",
        "## Exploratory (pre-registered as descriptive, non-causal)",
        "",
        f"- Tasks where the learned arm pulled knowledge (`wm` tool) in any repetition: "
        f"{ex['tasks_where_learned_arm_pulled_knowledge']}. Score difference on those tasks "
        f"{fmt(ex['score_diff_tasks_with_pulls'])}; on the others {fmt(ex['score_diff_tasks_without_pulls'])}.",
        f"- Per-arm means (learned / fresh): knowledge pulls {ex['mean_knowledge_pulls']['learned']} / "
        f"{ex['mean_knowledge_pulls']['fresh']}; `wm_predict` calls {ex['mean_wm_predict_calls']['learned']} / "
        f"{ex['mean_wm_predict_calls']['fresh']}; L0 notes {ex['mean_l0_notes']['learned']} / "
        f"{ex['mean_l0_notes']['fresh']}; briefing tokens {ex['mean_briefing_tokens']['learned']} / "
        f"{ex['mean_briefing_tokens']['fresh']}; actions {ex['mean_actions']['learned']} / "
        f"{ex['mean_actions']['fresh']}.",
        "",
        "## Protocol note (R2.0, added 2026-12-10 as instructed; descriptive)",
        "",
        f"- This run used the round-1 executor budget (20 turns, 40 actions), under which A's repository was learned. "
        f"AutomationBench's own protocol is 50 turns with no action cap (`automationbench/scripts/eval.py`). Probe "
        f"episodes that hit the 20-turn or 40-action cap: learned {capped['learned']} of {n_arm['learned']}, fresh "
        f"{capped['fresh']} of {n_arm['fresh']} (stop reasons: learned {dict(stops['learned'])}, fresh "
        f"{dict(stops['fresh'])}). The estimate holds for the 20-turn budget only; Round 2 re-runs A under R2.0.",
        "",
        "## Launch log",
        "",
        "```",
        *launch,
        "```",
        "",
        "Files: `A_taskablation/summary.json` (per-task scores), `rows_shard*.jsonl`, `shard*.log`, `traces/`, "
        "`analyze.stdout`.",
        "",
    ]
    DEST.write_text("\n".join(lines))
    print(DEST)
    return 0


if __name__ == "__main__":
    sys.exit(main())
