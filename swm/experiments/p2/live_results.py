"""Write one results file per live acceptance criterion (E, A, H) from the harness bundles.

    python experiments/p2/live_results.py [--crit E A H]

Reads ``results/p2_dev/acceptance/<X>/ab_live/summary.json`` (+ system checkpoints for usage by role, episode
traces for per-task rows) and writes ``results/p2_dev/acceptance/RESULTS_live_<X>.md``. Numbers only; the
interpretation section is appended by hand under "Reading".
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ACC = Path(__file__).resolve().parents[2] / "results" / "p2_dev" / "acceptance"


def usage(root: Path) -> dict:
    st = root / "ckpt" / "state.json"
    return json.loads(st.read_text()).get("usage", {}) if st.exists() else {}


def episodes(root: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((root / "episodes").glob("*.json"))]


def fmt_ci(x) -> str:
    return "n/a" if not x else f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"


LEDGER = Path(__file__).resolve().parents[2] / "results" / "cost_ledger.jsonl"
PEAK_HOURS_UTC = (1, 2, 3)  # DeepSeek peak 01:00-04:00 UTC


def ledger_totals(run_id: str) -> dict:
    """All ledger rows of one run id (every process that used it, e.g. a run and its resume)."""
    rows = [r for r in map(json.loads, LEDGER.read_text().splitlines()) if r.get("run_id") == run_id] \
        if LEDGER.exists() else []
    by: dict = {}
    for r in rows:
        k = r.get("purpose", "?")
        c, u = by.get(k, (0, 0.0))
        by[k] = (c + int(r.get("calls", 1)), u + float(r.get("cost_usd", 0.0)))
    return {"rows": len(rows), "calls": sum(int(r.get("calls", 1)) for r in rows),
            "usd": round(sum(float(r.get("cost_usd", 0.0)) for r in rows), 6),
            "peak_calls": sum(int(r.get("calls", 1)) for r in rows if int(r["ts"][11:13]) in PEAK_HOURS_UTC),
            "first": rows[0]["ts"] if rows else None, "last": rows[-1]["ts"] if rows else None,
            "by_purpose": {k: [c, round(u, 6)] for k, u in sorted(((k, v) for k, v in by.items()))
                           for c, u in [u]}}


def head(s: dict) -> list[str]:
    live = s.get("live", {})
    lt = ledger_totals(live.get("run_id", ""))
    return [f"- status: **{s['status']}** (thresholds as coded at 51b3429: `{json.dumps(s['thresholds'])}`)",
            f"- run id `{live.get('run_id')}`, model {live.get('model')}; spend ${live.get('spend_usd')} "
            f"(run cap ${live.get('run_cap')}); paid calls of the process that wrote the bundle "
            f"{live.get('paid_calls')}, of which in peak hours {live.get('peak_hour_calls')}; stopped by guard: "
            f"{live.get('stopped_by_guard')}",
            f"- ledger, all processes of this run id: {lt['calls']} calls, ${lt['usd']}, peak-hour calls "
            f"{lt['peak_calls']}, first {lt['first']}, last {lt['last']}; by purpose (calls, $): "
            f"`{json.dumps(lt['by_purpose'])}`",
            f"- time window (UTC): {s.get('time_window_utc')}", f"- code snapshot: `{live.get('snapshot')}`",
            f"- label: {s['label']}", ""]


def role_lines(roots: dict[str, Path]) -> list[str]:
    out = ["| system | executor $ | executor calls | learner L1 $ | L1 calls | learner L2 $ | L2 calls |",
           "|---|---|---|---|---|---|---|"]
    for name, r in roots.items():
        u = usage(r)
        g = lambda k, f: u.get(k, {}).get(f, 0)  # noqa: E731
        out.append(f"| {name} | {g('executor', 'cost_usd'):.4f} | {g('executor', 'calls')} | "
                   f"{g('learner_L1', 'cost_usd'):.4f} | {g('learner_L1', 'calls')} | "
                   f"{g('learner_L2', 'cost_usd'):.4f} | {g('learner_L2', 'calls')} |")
    return out + [""]


def results_E(d: Path, s: dict) -> list[str]:
    m = s["measured"]
    on, off = episodes(d / "system_on"), episodes(d / "system_off")
    L = [f"# Live acceptance E (in-task learning) on AB dev -- results", ""] + head(s)
    L += ["| measure | value |", "|---|---|",
          f"| task pairs completed | {m.get('pairs')} of {m['tasks']} |",
          f"| mean score ON / OFF | {m['score_on']:.3f} / {m['score_off']:.3f} |",
          f"| ON-OFF score, paired bootstrap CI95 | {fmt_ci(m['on_minus_off_ci95'])} |",
          f"| ON-OFF success, paired bootstrap CI95 | {fmt_ci(m.get('success_on_minus_off_ci95'))} |",
          f"| L1 calls (ON) | {m['l1_calls']} |",
          f"| causal-chain instances (primary; pass if >= 1) | {m['chain_instances']} |", ""]
    L += ["Per task (ref | ON score/success/actions/L1 chains | OFF score/success/actions):", "",
          "| ref | ON score | ON ok | ON actions | L1 | OFF score | OFF ok | OFF actions |", "|---|---|---|---|---|---|---|---|"]
    for a, b in zip(on, off):
        L.append(f"| {a['ref']} | {a['feedback']['score']:.2f} | {int(a['feedback']['success'])} | "
                 f"{len(a['transitions'])} | {len(a['wm']['l1'])} | {b['feedback']['score']:.2f} | "
                 f"{int(b['feedback']['success'])} | {len(b['transitions'])} |")
    inst = json.loads((d / "chain_instances.json").read_text()) if (d / "chain_instances.json").exists() else []
    L += ["", f"Chain instances ({len(inst)}; full records in `E/ab_live/chain_instances.json`):", ""]
    for x in inst[:10]:
        na = x.get("next_action") or {}
        L.append(f"- {x['episode']} {x['chain']}: trigger {x['surprise'].get('why')} on `{x['surprise'].get('observed')}`"
                 f"; hypotheses {x['hypotheses'][:3]} (L1-accepted {x['l1_accepted']}); note: \"{x['note'][:200]}\"; "
                 f"next action `{na.get('key')}` ok={na.get('ok')}")
    L += ["", "Usage by role:", ""] + role_lines({"ON": d / "system_on", "OFF": d / "system_off"})
    return L


def results_A(d: Path, s: dict) -> list[str]:
    m = s["measured"]
    g = m["ablation_predictive"]
    L = [f"# Live acceptance A (autonomous knowledge acquisition) on AB dev -- results", ""] + head(s)
    L += ["| measure | value | threshold |", "|---|---|---|",
          f"| tasks in stream | {m['tasks']} | |",
          f"| entries by kind | {json.dumps(m['kinds'])} | each of {s['thresholds']['kinds_required']} >= 1 |",
          f"| missing kinds | {m['missing_kinds']} | none |",
          f"| learner provenance share | {m['learner_provenance_share']} | 1.0 |",
          f"| evidence refs resolving | {m['evidence_resolves_share']} | 1.0 |",
          f"| non-learner authors | {m['non_learner_authors']} | none |",
          f"| predictive ablation on {g['n_probe_transitions']} unseen probe transitions: accuracy with / without "
          f"repository hypotheses ({g['repo_hypotheses']}) | {g['acc_with']} / {g['acc_without']} | |",
          f"| with-without, paired bootstrap CI95 | {fmt_ci(g['diff_ci95'])} | lower > 0 |",
          f"| stream success rate | {m['success_rate']:.3f} | (not a criterion) |", ""]
    eps = episodes(d / "system")
    L += [f"Episodes: {len(eps)} (stream + frozen probes); mean score stream "
          f"{sum(e['feedback']['score'] for e in eps[:m['tasks']]) / max(1, min(len(eps), m['tasks'])):.3f}, "
          f"probes {sum(e['feedback']['score'] for e in eps[m['tasks']:]) / max(1, len(eps[m['tasks']:])):.3f}", ""]
    L += ["Usage by role:", ""] + role_lines({"A": d / "system"})
    return L


def results_H(d: Path, s: dict) -> list[str]:
    m = s["measured"]
    L = [f"# Live acceptance H (scalable retrieval) on AB dev -- results", ""] + head(s)
    L += ["| measure | value | threshold |", "|---|---|---|",
          f"| entries small / large | {m['entries_small']} / {m['entries_large']} | large >= 2000 |",
          f"| max briefing tokens (large) | {m['max_briefing_tokens_large']} | <= 1500 |",
          f"| recall per recall-probe | {[round(x, 3) for x in m['recall']]} | |",
          f"| mean recall | {m['mean_recall']} | >= 0.8 |",
          f"| mean score small / large ({m['score_pairs']} paired probes) | {m['score_small']:.3f} / "
          f"{m['score_large']:.3f} | large >= small - 0.05 |",
          f"| large-small, paired bootstrap CI95 | {fmt_ci(m['large_minus_small_ci95'])} | (reported) |",
          f"| small repository | {m['small_repo_from']} | |", ""]
    L += ["Usage by role (systems after the probes):", ""] + role_lines({"small": d / "system_small",
                                                                        "large": d / "system_large"})
    return L


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crit", nargs="+", default=["E", "A", "H"])
    a = ap.parse_args()
    for c in a.crit:
        d = ACC / c / "ab_live"
        if not (d / "summary.json").exists():
            print(c, "no summary")
            continue
        s = json.loads((d / "summary.json").read_text())
        lines = {"E": results_E, "A": results_A, "H": results_H}[c](d, s)
        out = ACC / f"RESULTS_live_{c}.md"
        prev = out.read_text() if out.exists() else ""
        reading = prev[prev.index("\n## Reading"):] if "\n## Reading" in prev else "\n## Reading\n\n(to be written)\n"
        out.write_text("\n".join(lines) + "\n" + reading)
        print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
