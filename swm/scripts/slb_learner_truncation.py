"""Learner budget audit: how often a learner call used its whole token budget (reasoning ate the answer).

For every SLB run in results/slb and results/slb_chain, reads the cost ledger (completion tokens per learner call)
and the learner's own log (blocks whose update failed to parse, or notes blocks that added nothing).
Writes results/analysis/slb_learner_truncation.json. LLM-free.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAPS = {"learn_rules": None, "learn_notes": 6000, "consolidate_notes": 6000}  # learn_rules cap read from manifest


def main() -> None:
    ledger = [json.loads(x) for x in (ROOT / "results" / "cost_ledger.jsonl").open()]
    calls = collections.defaultdict(list)
    for x in ledger:
        if x.get("purpose") in ("learn_rules", "learn_notes", "consolidate", "consolidate_notes"):
            calls[(x["run_id"], x["purpose"])].append(x["completion_tokens"] / max(1, x.get("calls", 1)))
    out = {}
    for d in sorted([*(ROOT / "results" / "slb").glob("slb_*"), *(ROOT / "results" / "slb_chain").glob("slb_*")]):
        log = d / "memory" / "learning_log.jsonl"
        man = d / "manifest.json"
        if not log.exists() or not man.exists():
            continue
        m = json.loads(man.read_text())
        args = m.get("args", m)
        rid = args.get("run_id") or d.name
        method = args.get("method", "")
        recs = [json.loads(x) for x in log.open()]
        blocks = [r for r in recs if isinstance(r.get("block"), int)]
        if not blocks:
            continue
        argv = args.get("argv") or []
        given = args.get("learn_max_tokens") or (   # manifest field since 09:10; older runs: from argv
            int(argv[argv.index("--learn-max-tokens") + 1]) if "--learn-max-tokens" in argv else None)
        if method.startswith("swm"):
            purpose, cap = "learn_rules", int(given or 12000)
            failed = sum(1 for r in blocks if r.get("error") == "unparseable learner output")
        elif method.startswith("notes"):
            purpose, cap = "learn_notes", int(given or 6000)
            failed = sum(1 for r in blocks if not r.get("added"))
        else:
            continue
        c = calls.get((rid, purpose), [])
        out[d.name] = {"run_id": rid, "scenario": args.get("scenario", ""), "method": method,
                       "learner": args.get("learn_model", args.get("learn", "")), "token_cap": cap, "learner_calls": len(c),
                       "calls_at_cap": sum(1 for v in c if v >= cap - 1), "blocks": len(blocks),
                       "blocks_without_update": failed,
                       "share_without_update": round(failed / len(blocks), 3)}
    dst = ROOT / "results" / "analysis" / "slb_learner_truncation.json"
    dst.write_text(json.dumps(out, indent=1))
    print(f"{'run':42s} {'learner':10s} {'cap':>6s} {'calls@cap':>10s} {'no-update blocks':>17s}")
    for k, v in out.items():
        print(f"{k:42s} {v['learner']:10s} {v['token_cap']:6d} {v['calls_at_cap']:4d}/{v['learner_calls']:<5d} "
              f"{v['blocks_without_update']:6d}/{v['blocks']:<4d} ({100 * v['share_without_update']:.0f}%)")




def figure() -> None:
    """Bar chart of the share of learner blocks without an update, per run (needs matplotlib: swm venv)."""
    import csv

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    data = json.loads((ROOT / "results" / "analysis" / "slb_learner_truncation.json").read_text())
    colors = {"swm": "#257de0", "swm_v2": "#6a4ce2", "notes": "#f47230"}
    names = {"ds-flash": "DeepSeek-Flash", "ds-pro": "DeepSeek-Pro", "glm-flash": "GLM-Flash"}
    # pilots are not results; GLM banking_l2 failures are calls refused by the resume cap bug, not budget exhaustion
    keep = [(k, v) for k, v in data.items() if "pilot" not in k and not k.startswith("slb_b2_g_")]

    def fam(v):
        return "swm_v2" if v["method"] == "swm_v2" else ("swm" if v["method"].startswith("swm") else "notes")

    def setting(k, v):
        sc = "chain" if "chain" in k else v["scenario"]
        return f"{sc}, {names.get(v['learner'], v['learner'])}"
    keep.sort(key=lambda kv: (setting(*kv), fam(kv[1]), kv[0]))
    out = ROOT / "figures" / "slb_learner_budget"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "no_update_share.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "setting", "method", "learner", "token_cap", "blocks", "blocks_without_update", "share"])
        for k, v in keep:
            w.writerow([k, setting(k, v), v["method"], v["learner"], v["token_cap"], v["blocks"],
                        v["blocks_without_update"], v["share_without_update"]])
    fig, ax = plt.subplots(figsize=(8.5, 0.34 * len(keep) + 1.6))
    ys = list(range(len(keep)))[::-1]
    for y, (k, v) in zip(ys, keep):
        ax.barh(y, 100 * v["share_without_update"], height=0.68, color=colors[fam(v)], edgecolor="white",
                linewidth=1)
        ax.text(100 * v["share_without_update"] + 1.2, y,
                f"{v['blocks_without_update']}/{v['blocks']}  (cap {v['token_cap'] // 1000}k)",
                va="center", fontsize=8, color="#333333")
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{setting(k, v)} · {k.replace('slb_', '')}" for k, v in keep], fontsize=8)
    ax.set_xlim(0, 112)
    ax.set_xlabel("learner blocks with no memory update (%)")
    ax.set_title("Learner blocks with no memory update (token budget exhausted)", fontsize=10, loc="left")
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(handles=[Patch(color=colors["swm"], label="SWM"), Patch(color=colors["swm_v2"], label="SWM v2 (post hoc)"),
                       Patch(color=colors["notes"], label="consolidated notes")],
              loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "no_update_share.png", dpi=150)
    print(f"wrote {out / 'no_update_share.png'}")


if __name__ == "__main__":
    import sys
    main()
    if "--figure" in sys.argv:
        figure()
