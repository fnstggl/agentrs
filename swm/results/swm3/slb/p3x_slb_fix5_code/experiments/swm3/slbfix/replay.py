"""Offline replay of the block learner over RECORDED serving episodes (no executor call, no environment).

    replay.py --episodes <dir> --rows <serving jsonl> --out <dir> [--n 100] [--ahead 100] [--mode rules|notes]
              [--fake] [--model ds-flash] [--max-tokens 32000] [--cap 0.4] [--run-id p3x_slb_fix2_replay_x]

``--episodes``: a directory of recorded episodes -- either a system's ``episodes/epNNNN.json`` (transitions and
feedback) or a block learner's ``rules/records/*.json``. The first ``--n`` episodes are fed to the learner in the
recorded order, one session per block of 12 (focus mode), exactly as ``SWMv2.run_task`` does it; the executor is
NOT re-run, so the recorded decisions do not react to the rules (no exploration happens: this measures whether the
sessions write and what the rulebook says, not the closed loop).

Proxy "would the rulebook have decided this recorded request correctly" (only recorded facts, decisions and scalar
scores; the task category from the serving rows is used ONLY to split the report into Hidden / Fully Specified):
for a recorded case the rulebook's decision is that of the most specific live (settled or tentative) rule whose
conditions hold on the facts the recorded agent looked up; with no such rule the rulebook says "follow the
documents" and the recorded outcome stands. Then
    right    the rule's decision is the recorded one and it scored 100, or no rule and the record scored 100;
    wrong    the rule's decision is the recorded one and it scored below 100, or the record scored 100 with another
             decision than the rule's, or no rule and the record scored below 100;
    unknown  the rule prescribes a decision the record did not take and the record scored below 100 (the only
             cases in which a rule can gain over the record; whether it does is not observable offline).
Reported on the replayed episodes (in-sample) and on the next ``--ahead`` recorded episodes (not shown to the
learner).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[3] / "src"))

from swm2.learner import block as B  # noqa: E402
from swm2.learner import notes_block as NB  # noqa: E402
from swm2.learner import rulecheck as rc  # noqa: E402

READ_PREFIX = ("get_", "read_", "find_", "list_", "search", "lookup", "calculate", "think")


def load(d: Path) -> list[dict]:
    out = []
    for f in sorted(d.glob("*.json")):
        x = json.loads(f.read_text())
        if "steps" in x:
            out.append(x)
        else:
            out.append(B.episode_record(evidence_id=x["evidence_id"], t=x["t"], instruction=x["instruction"],
                                        transitions=x["transitions"], score=float(x["feedback"]["score"]),
                                        is_read=lambda n, a: n.startswith(READ_PREFIX)))
    return sorted(out, key=lambda r: r["t"])


def advice(st: dict, case: dict) -> dict | None:
    live = [r for r in (st.get("rules") or {}).values() if r.get("when")
            and r.get("status") in ("settled", "tentative") and rc.matches(r["when"], case["facts"])]
    if not live:
        return None
    return max(live, key=lambda r: (len(r["when"]), r["status"] == "settled", int(r["id"][1:])))


def judge(st: dict, cases: list[dict]) -> dict:
    out = {"right": 0, "wrong": 0, "unknown": 0, "with_rule": 0, "n": len(cases)}
    for c in cases:
        r = advice(st, c)
        full = c["score"] >= 1.0
        if r is None:
            out["right" if full else "wrong"] += 1
            continue
        out["with_rule"] += 1
        ag = rc.agrees(c, r["decision_action"], r.get("decision_args") or {})
        out["right" if ag and full else "wrong" if ag or full else "unknown"] += 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--ahead", type=int, default=100)
    ap.add_argument("--block", type=int, default=12)
    ap.add_argument("--mode", default="rules")
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--no-focus", action="store_true")
    ap.add_argument("--model", default="ds-flash")
    ap.add_argument("--max-tokens", type=int, default=32000)
    ap.add_argument("--tokens", type=int, default=1400)
    ap.add_argument("--cap", type=float, default=0.4)
    ap.add_argument("--run-id", default="")
    a = ap.parse_args()
    recs = load(Path(a.episodes))
    cat = {}
    for line in open(a.rows):
        r = json.loads(line)
        cat[int(r["timestamp"])] = r["category"]
    root = Path(a.out)
    root.mkdir(parents=True, exist_ok=True)
    if a.fake:
        llm = None
    else:
        from swm.llm import LLMClient
        assert a.run_id.startswith("p3x_slb_fix2_"), "run id must start with p3x_slb_fix2_"
        llm = LLMClient(a.model, run_id=a.run_id, run_cap_usd=a.cap, thinking=True, effort="high", timeout_s=900.0)
    state: dict = {}
    mod = NB if a.mode == "notes" else B
    focus = not a.no_focus
    blocks = []
    t0 = time.time()
    for i, rec in enumerate(recs[: a.n]):
        pending = B.add_episode(root, state, rec, focus=focus)
        if pending >= a.block or i == min(a.n, len(recs)) - 1:
            s = mod.run_block(root, state, llm, domain="operations", budget_tokens=a.tokens, max_turns=8,
                              max_tool_calls=30, max_tokens=a.max_tokens, max_writes=12, focus=focus)
            blocks.append({k: v for k, v in s.items() if k not in ("episodes", "final")})
            print(f"block {s['block']} stopped={s.get('stopped')} sessions={len(s.get('sessions') or [])} "
                  f"writes={s.get('writes')} exhausted={s.get('exhausted')} forced={s.get('forced')} "
                  f"rules={s.get('rules')} settled={s.get('settled')} tentative={s.get('tentative')} "
                  f"contradicted={s.get('contradicted')} ({time.time() - t0:.0f}s)", flush=True)
    st = state[B.STATE_KEY]
    seen = B.cases_of(root, st)
    ahead = B.with_kinds(st, [rc.case_of(r) for r in recs[a.n: a.n + a.ahead]])
    rep = {"mode": a.mode, "focus": focus, "n": len(seen), "blocks": blocks, "kind_spec": st.get("kind_spec"),
           "rules": {k: sum(1 for r in st["rules"].values() if r["status"] == k)
                     for k in ("settled", "tentative", "contradicted")},
           "explore": st.get("explore") or []}
    for name, cs in (("in_sample", seen), ("ahead", ahead)):
        for c_name in ("hidden", "fully_specified"):
            sub = [c for c in cs if cat.get(c["t"]) == c_name]
            rep[f"{name}_{c_name}"] = {**judge(st, sub), "recorded_mean": round(
                sum(c["score"] for c in sub) / max(1, len(sub)), 4)}
    ses = [o for b in blocks for o in (b.get("sessions") or [])]
    rep["sessions"] = {"n": len(ses), "writing": sum(1 for o in ses if o["writes"]),
                       "exhausted": sum(o["exhausted"] for o in ses),
                       "forced_with_calls": sum(o["forced_with_calls"] for o in ses),
                       "stopped": {k: sum(1 for o in ses if o["stopped"] == k) for k in {o["stopped"] for o in ses}},
                       "cost_usd": round(sum(o["usage"]["cost_usd"] for o in ses), 4),
                       "reasoning_tokens": sum(o["usage"].get("reasoning_tokens", 0) for o in ses)}
    rep["briefing"] = (B.render(st["rules"], a.tokens, st, True) if a.mode != "notes" else NB.render(st))
    (root / "replay_report.json").write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k not in ("blocks", "briefing", "explore")}, indent=1))
    print(rep["briefing"])


if __name__ == "__main__":
    main()
