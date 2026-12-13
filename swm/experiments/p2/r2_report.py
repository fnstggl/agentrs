"""Render RESULTS_live_round2.md from the round-2 bundles and the ledger ($0, no LLM).

Reads ``results/p2_dev/acceptance/round2/<crit>/ab_live/summary.json`` (or ``--env/--llm`` for dry runs) and sums the
ledger by run id ``p2acc_live_<crit>R2_<date>``. Applies the reading rules of PREREG_round2.md; adds nothing else.
Not part of the frozen snapshot (it runs no criterion).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

TRACK = Path(__file__).resolve().parents[2]
PEAK = set(range(1, 4)) | set(range(6, 10))
CAPS = {"A": 4.65, "B": 0.27, "E": 3.15, "G": 1.32, "H": 2.51, "I": 0.20}


def ledger(path: Path, date: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in path.open():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        rid = str(r.get("run_id", ""))
        if not (rid.startswith("p2acc_live_") and rid.endswith(f"R2_{date}")):
            continue
        s = out.setdefault(rid, {"usd": 0.0, "calls": 0, "peak_calls": 0, "first": r["ts"], "last": r["ts"]})
        s["usd"] += float(r.get("cost_usd", 0.0))
        s["calls"] += int(r.get("calls", 1))
        s["peak_calls"] += int(dt.datetime.fromisoformat(r["ts"]).hour in PEAK)
        s["last"] = r["ts"]
    return out


def ci(x: dict | list | None) -> str:
    if isinstance(x, dict):
        x = x.get("ci95")
    if not x or any(v != v for v in x):
        return "n/a"
    return f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"


def reading(x: dict | None) -> str:
    c = (x or {}).get("ci95")
    if not c:
        return "n/a"
    return "helps" if c[1] > 0 else "hurts" if c[2] < 0 else "inconclusive"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d"))
    ap.add_argument("--out", default=str(TRACK / "results/p2_dev/acceptance/round2"))
    ap.add_argument("--tag", default="ab_live")
    ap.add_argument("--dest", default=str(TRACK / "results/p2_dev/acceptance/RESULTS_live_round2.md"))
    a = ap.parse_args()
    out = Path(a.out)
    spend = ledger(TRACK / "results/cost_ledger.jsonl", a.date)

    def summ(c: str) -> dict | None:
        p = out / c / a.tag / "summary.json"
        return json.loads(p.read_text()) if p.exists() else None

    def sp(letter: str) -> str:
        s = spend.get(f"p2acc_live_{letter}R2_{a.date}")
        if not s:
            return "$0 (no paid call)"
        return (f"${s['usd']:.4f} over {s['calls']} calls (cap ${CAPS[letter]:.2f}); peak-hour calls "
                f"{s['peak_calls']}; {s['first'][11:19]}–{s['last'][11:19]} UTC")

    L = ["# Results: Round-2 acceptance runs, live (AB dev), under the R2.0 protocol", "",
         "Pre-registration: `PREREG_round2.md` and `PREREG_live_H2.md`, committed in 4ee6ede before any round-2 paid "
         "call. Snapshot `r2_940c21a3f880` (files sha256 `5d976277…`). Write policy enforced in every arm. "
         "Rendered by `experiments/p2/r2_report.py` ($0).", ""]
    rows = []
    s = summ("A")
    if s:
        m = s["measured"]
        L += ["## A-R2: knowledge acquisition, and learned vs fresh vs plain on 35 unseen probes × 3", "",
              f"- Verdict (round-1 A conditions): **{s['status'].upper()}**. Spend: {sp('A')}.",
              f"- Mean probe score: learned {m['mean_score_by_arm']['learned']}, fresh "
              f"{m['mean_score_by_arm']['fresh']}, plain {m['mean_score_by_arm']['plain']}.", "",
              "| contrast | mean [cluster CI95] | reading |", "|---|---|---|"]
        for k in ("learned_minus_fresh", "learned_minus_plain", "fresh_minus_plain"):
            L.append(f"| {k.replace('_minus_', ' − ')} | {ci(m[k])} | {reading(m[k])} |")
        L += ["", f"- Kinds {m['kinds']}; missing {m['missing_kinds']}; learner provenance "
              f"{m['learner_provenance_share']}; evidence resolves {m['evidence_resolves_share']}; no human content "
              f"{m['authorship']['no_human_content']}.",
              f"- Predictive ablation: {json.dumps(m['ablation_predictive'])}.",
              f"- Stream success rate {round(m['success_rate'], 4)}; probe units complete "
              f"{m['probe_units_complete']}.", ""]
        rows.append(("A", s["status"], ci(m["learned_minus_fresh"]) + " (learned − fresh)", sp("A")))
    s = summ("B")
    if s:
        m = s["measured"]
        pt = m["probe_transitions"]
        L += ["## B-R2: predictive world model", "", f"- Verdict: **{s['status'].upper()}**. Spend: {sp('B')}.",
              f"- Prequential (stream): {json.dumps(m['prequential'])}.",
              f"- Probe transitions: WM accuracy {pt['wm_accuracy']} vs LLM {pt['llm_accuracy']} "
              f"(answered {pt['llm_answered']} of {pt['sampled']}, unparsed {pt['llm_unparsed']}); log-loss bits WM "
              f"{pt['wm_logloss_bits']} vs LLM {pt['llm_logloss_bits']}; WM − LLM accuracy CI95 "
              f"{ci(pt['diff_wm_minus_llm_ci95'])}.",
              f"- Counterfactual: {m['counterfactual']['correct']} of {m['counterfactual']['checked']} correct.", ""]
        rows.append(("B", s["status"], ci(pt["diff_wm_minus_llm_ci95"]) + " (WM − LLM accuracy)", sp("B")))
    s = summ("E")
    if s:
        m = s["measured"]
        L += ["## E-R2: in-task learning, ON vs OFF, 30 tasks × 3 pairs", "",
              f"- Verdict (≥ 1 chain resolved): **{s['status'].upper()}**. Spend: {sp('E')}.",
              f"- Score ON {m['score_on']}, OFF {m['score_off']}; ON − OFF cluster CI95 "
              f"{ci(m['on_minus_off_cluster'])} ({reading(m['on_minus_off_cluster'])}).",
              f"- Chain outcomes: {json.dumps(m.get('chain_outcomes'))[:600]}.", ""]
        rows.append(("E", s["status"], ci(m["on_minus_off_cluster"]) + " (ON − OFF)", sp("E")))
    s = summ("G")
    if s:
        m = s["measured"]
        L += ["## G-R2: compression at system level (deployed vs raw-accumulation replay)", "",
              f"- Verdict: **{s['status'].upper()}**. Spend (raw-arm probes only): {sp('G')}.",
              f"- Entries {m['raw']['entries']} → {m['deployed']['entries']} (drop {m['entries_drop']}); tokens "
              f"{m['raw']['tokens']} → {m['deployed']['tokens']} (drop {m['tokens_drop']}); required ≥ "
              f"{m['size_drop_min']}.",
              f"- Probe score deployed {m['mean_score']['deployed']} vs raw {m['mean_score']['raw']}; deployed − raw "
              f"cluster CI95 {ci(m['deployed_minus_raw'])}; margin {m['equivalence_margin']}.",
              f"- Removed from deployed: {json.dumps({k: v for k, v in m['removed_from_deployed'].items()})}.",
              f"- Replay: {json.dumps(m['replay'].get('calls'))}.", ""]
        rows.append(("G-R2", s["status"], ci(m["deployed_minus_raw"]) + " (deployed − raw)", sp("G")))
    s = summ("H2")
    if s:
        m = s["measured"]
        L += ["## H2: scalable retrieval on hr", "", f"- Verdict: **{s['status'].upper()}**. Spend: {sp('H')}.",
              f"- Large repository {m['entries_large']} entries; largest briefing {m['max_briefing_tokens_large']} "
              f"tokens; mean recall {m['mean_recall']} (per probe {m['recall']}).",
              f"- Score small {m['score_small']}, large {m['score_large']}; large − small cluster CI95 "
              f"{ci(m['large_minus_small'])}.",
              f"- Secondary: {json.dumps({k: v.get('mean_recall') for k, v in m['secondary'].items()})}.",
              f"- Authorship (large): {json.dumps(m['authorship_large'])[:400]}.", ""]
        rows.append(("H2", s["status"], ci(m["large_minus_small"]) + " (large − small)", sp("H")))
    s = summ("I")
    if s:
        m = s["measured"]
        L += ["## I-R2: persistence (SIGKILL inside L2, resume)", "",
              f"- Verdict: **{s['status'].upper()}**. Spend: {sp('I')}.",
              f"- Killed in the L2 session of {m.get('killed_in_l2_of')}; resumed at position {m.get('restart_pos')}; "
              f"final position {m.get('final_pos')} of {len(m['refs'])}; equal at restart "
              f"{m.get('equal_at_restart')}.", ""]
        rows.append(("I", s["status"], "n/a (single run)", sp("I")))
    wr = []
    for c in ("A", "E", "H2", "I"):
        s = summ(c)
        if s and s.get("write_refusals"):
            w = s["write_refusals"]
            wr.append(f"| {c} | {w['write_calls']} | {w['refused']} ({w['refusal_rate']}) | {w['merged_at_write']} | "
                      f"{w['by_tag']} |")
    if wr:
        L += ["## Write-policy diagnostic (reported, not a criterion)", "",
              "| crit | learner write calls | refused (rate) | merged at write | by tag |", "|---|---|---|---|---|",
              *wr, ""]
    tot = sum(v["usd"] for v in spend.values())
    L = L[:4] + ["## Summary", "", "| crit | verdict | primary contrast, mean [CI95] | spend |", "|---|---|---|---|",
                 *[f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows], "",
                 f"Total round-2 spend: **${tot:.4f}** of the $12.00 total cap.", ""] + L[4:]
    Path(a.dest).write_text("\n".join(L))
    print(a.dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
