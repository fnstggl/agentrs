"""MECHANICS ONLY ($0): replay a v1 run's served episodes through ``SWMv2Method`` with the scripted learner
(``swm2.core.fakes.ScriptedL2``) to exercise L0/L2/L3, restore digests and the criterion-F measurement on the real
drift windows of a development scenario. This is not a v2 result: the executor's records are v1's, and the learner is
a deterministic script, not an LLM. What it does show is real: the world model's surprise at each window boundary on
these records (L0 is LLM-free).

Only the agent-visible fields of v1's serving rows are passed in (``instruction, timestamp, reward, record``), in
the runner's block layout (blocks of 12 restarting at each window); the window index is used only to cut blocks the
way the runner does, and by the F measurement (protocol field). Test rows are not used (no v1 test score is reported
as if it were v2's).

Usage (servelearn venv):
  PYTHONPATH=<swm/src or a snapshot> python swm/experiments/p2/slb/replay_mech.py --src slb_b1eq_swm_s0
Output: memory under /home/user/swm_ext/p2_slb_replay/<src>/ ; ``f_measure.json`` + ``summary.json`` under
``swm/results/p2_slb/replay_mech/<src>/``.
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

TRACK = Path(__file__).resolve().parents[3]
DEV = ("banking_l1", "banking_l2", "retail_l1")


def main(argv: list[str] | None = None) -> dict:
    from swm2.core.fakes import ScriptedL2
    from swm2.slb import fmeasure, push
    from swm2.slb.method import SWMv2Method

    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="v1 run directory name under results/slb")
    p.add_argument("--work", default="/home/user/swm_ext/p2_slb_replay")
    p.add_argument("--out", default=str(TRACK / "results" / "p2_slb" / "replay_mech"))
    p.add_argument("--l3-every-blocks", type=int, default=4)
    a = p.parse_args(argv)
    src = TRACK / "results" / "slb" / a.src
    lines = [json.loads(x) for x in (src / "rows.jsonl").read_text().splitlines() if x.strip()]
    rows = [r for r in lines[1:] if r.get("phase") == "serving"]
    scenario = rows[0]["scenario"]
    if scenario not in DEV:
        raise SystemExit(f"refused: {scenario} is not a development scenario")
    by_w: dict[int, list] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["timestamp"]):
        by_w[int(r["window"])].append(SimpleNamespace(instruction=r["instruction"], timestamp=r["timestamp"],
                                                      reward=r["reward"], record=r["record"]))
    blocks = [ws[i:i + 12] for w in sorted(by_w) for ws in [by_w[w]] for i in range(0, len(ws), 12)]
    work = Path(a.work) / a.src
    shutil.rmtree(work, ignore_errors=True)

    class FakeL2(ScriptedL2):
        alias = "fake-scripted-l2"
    m = SWMv2Method(FakeL2(), work / "memory", l3_every_blocks=a.l3_every_blocks,
                    briefing_tokens=push.v1_budget(scenario))
    m.setup({"meta": {"domain": scenario.split("_")[0]}, "tools": []})
    t0 = time.time()
    for b in blocks:
        m.update(b)
    elapsed = time.time() - t0
    f = fmeasure.measure(work / "memory", fmeasure.read_rows(src / "rows.jsonl"), label=f"replay_mech {a.src}")
    f["boundaries"] = [dict(b, test=None) for b in f["boundaries"]]  # v1's test scores are not v2's
    f.pop("test_by_window", None)
    logs = [json.loads(x) for x in (work / "memory" / "learning_log.jsonl").read_text().splitlines()]
    summ = {"label": "MECHANICS ONLY: v1 records replayed through SWMv2Method with a scripted learner ($0)",
            "src": a.src, "scenario": scenario, "n_blocks": len(logs), "elapsed_s": round(elapsed, 1),
            "briefing_budget": m.briefing_tokens,
            "context_tokens_canonical": [r["context_tokens"] for r in logs],
            "max_probe_tokens": max(max(r["briefing"]["probe_tokens"] or [0]) for r in logs),
            "l2_writes": [r["l2"]["writes"] for r in logs], "size_final": logs[-1]["size"],
            "per_block_l0": [{"block": r["block"], "t_max": r["t_max"],
                              **{tg: r["l0"].get(tg, {}).get("surprise_rate") for tg in ("reward", "status", "shape")},
                              "drift_suspected": len(r["l0"].get("drift_suspected", []))} for r in logs],
            "f_pass_mechanics": f["f_pass"],
            "boundaries": [{k: b[k] for k in ("window", "t", "dip", "n_drift_revisions", "supersessions_in_window",
                                              "contradictions_post_b", "drift_suspected_events", "f_boundary_pass")}
                           | {"surprise_reward": b["surprise"]["reward"],
                              "wm_recovery": b["wm_reward_recovery"]} for b in f["boundaries"]],
            "memory": str(work / "memory")}
    out = Path(a.out) / a.src
    out.mkdir(parents=True, exist_ok=True)
    (out / "f_measure.json").write_text(json.dumps(f, indent=1, default=str))
    (out / "summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps({k: summ[k] for k in ("src", "n_blocks", "elapsed_s", "max_probe_tokens", "f_pass_mechanics")}
                     | {"boundaries": [{k: b[k] for k in ("t", "dip", "n_drift_revisions", "surprise_reward")}
                                       for b in summ["boundaries"]]}, indent=1, default=str))
    return summ


if __name__ == "__main__":
    main()
