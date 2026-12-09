"""Tables and figures for ServeLearnBench runs (results/slb/<run_id>/rows.jsonl from the official runner).

Usage: python scripts/slb_figures.py --scenario banking_l1 [--prefix slb_b1_] [--out figures/slb_banking_l1]

Only real rows are plotted. Truncated pilot runs are excluded unless --include-truncated is given.
Costs in the tables are re-priced from row tokens at DeepSeek's OFF-PEAK list price, so runs made at different
times are comparable. Actual metered spend (mixed tariffs) is in each run's summary.json and in cost_ledger.jsonl.
Paper reference points (DeepSeek V4.1 Flash, docs/leaderboard.csv in the upstream repo, full stream) are drawn as
hollow markers and labelled "paper".
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OFFPEAK = {"miss": 0.15, "hit": 0.003, "out": 0.60}  # deepseek-flash USD per 1M tokens

# Fixed colour per method (reference categorical palette, slots in fixed order; references are greys).
COLORS = {"swm": "#257de0", "notes_consolidated": "#f47230", "rag": "#00b894", "notes": "#f2a600",
          "swm_noexp": "#ee7fac", "swm_rules": "#008a17", "swm_map": "#6a4ce2", "blind": "#8c8c8c",
          "oracle": "#3d3d3d"}
ORDER = list(COLORS)
LABELS = {"swm": "SWM (ours)", "notes_consolidated": "notes, consolidated", "rag": "RAG (official)",
          "notes": "notes, append-only", "swm_noexp": "SWM without agenda", "swm_rules": "SWM without map",
          "swm_map": "map only", "blind": "Blind", "oracle": "Oracle"}
# Paper, DeepSeek V4.1 Flash, (Hidden, Fully Specified) per scenario. Source: upstream docs/leaderboard.csv
PAPER = {"banking_l1": {"blind": (0.0, 88.3), "rag": (52.4, 85.1), "CH": (83.3, 89.4), "Prime": (71.4, 97.9),
                        "oracle": (100.0, 100.0)},
         "banking_l2": {"blind": (19.4, 82.1), "rag": (48.4, 77.1), "CH": (61.8, 91.0), "Prime": (70.4, 89.1),
                        "oracle": (100.0, 100.0)},
         "retail_l1": {"blind": (1.2, 100.0), "rag": (51.2, 91.7), "CH": (50.0, 95.8), "Prime": (80.0, 95.1),
                       "oracle": (100.0, 100.0)}}


def tok_cost(t: dict | None) -> float:
    if not t:
        return 0.0
    inp, hit, out = t.get("input", 0), t.get("cache_input", 0), t.get("output", 0)
    return ((inp - hit) * OFFPEAK["miss"] + hit * OFFPEAK["hit"] + out * OFFPEAK["out"]) / 1e6


def load(scenario: str, prefix: str, include_truncated: bool) -> list[dict]:
    runs = []
    for d in sorted((ROOT / "results" / "slb").glob(f"{prefix}*")):
        mf, rf, rz = d / "manifest.json", d / "rows.jsonl", d / "rows.jsonl.gz"
        if not (mf.exists() and (rf.exists() or rz.exists())):
            continue
        man = json.loads(mf.read_text())
        if man.get("scenario") != scenario or (man.get("truncated") and not include_truncated):
            continue
        text = rf.read_text() if rf.exists() else gzip.decompress(rz.read_bytes()).decode()
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        rows = [r for r in rows if "config" not in r]
        summ = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
        log = []
        lp = d / "memory" / "learning_log.jsonl"
        if lp.exists():
            log = [json.loads(line) for line in lp.read_text().splitlines() if line.strip()]
            log = [x for x in log if "block" in x]
        runs.append({"id": d.name, "man": man, "rows": rows, "summ": summ, "log": log,
                     "method": man["method"], "learn": man.get("learn_model"), "exec": man["exec_model"]})
    return runs


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def scores(rows, window=None):
    acc = defaultdict(list)
    for r in rows:
        if r.get("phase") == "test" and (window is None or r["window"] == window):
            acc[r["category"]].append(r["reward"])
    return {k: 100 * mean(v) for k, v in acc.items() if v}, {k: len(v) for k, v in acc.items()}


def run_table(runs) -> list[dict]:
    out = []
    for r in runs:
        rows = r["rows"]
        sc, n = scores(rows)
        test = [x for x in rows if x["phase"] == "test"]
        serv = [x for x in rows if x["phase"] == "serving"]
        learn_cost = (r["summ"].get("learn") or {}).get("cost_usd", 0.0) if r["summ"] else 0.0
        windows = sorted({x["window"] for x in test})
        out.append({
            "run_id": r["id"], "method": r["method"], "exec": r["exec"], "learn": r["learn"] or "-",
            "status": r["summ"].get("status", "running?"),
            "hidden": sc.get("hidden"), "fully_specified": sc.get("fully_specified"),
            "n_hidden": n.get("hidden", 0), "n_fs": n.get("fully_specified", 0), "n_serving": len(serv),
            **{f"H_w{w}": scores(rows, w)[0].get("hidden") for w in windows},
            **{f"F_w{w}": scores(rows, w)[0].get("fully_specified") for w in windows},
            "test_usd_per_task_offpeak": mean([tok_cost(x.get("tokens")) for x in test]),
            "test_tokens_per_task": mean([(x.get("tokens") or {}).get("input", 0) for x in test]),
            "serving_usd_offpeak": sum(tok_cost(x.get("tokens")) for x in serv),
            "learn_usd_metered": learn_cost,
            "metered_total_usd": r["summ"].get("total_usd"),
            "final_context_tokens": (r["log"][-1].get("context_tokens") if r["log"] else 0),
        })
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def fig_by_window(runs, scenario, out: Path):
    by_m = defaultdict(list)
    for r in runs:
        by_m[r["method"]].append(r)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    csv_rows = []
    for ax, cat, title in ((axes[0], "hidden", "Hidden-dependent test tasks"),
                           (axes[1], "fully_specified", "Fully specified test tasks")):
        for m in [m for m in ORDER if m in by_m] + [m for m in by_m if m not in ORDER]:
            ws = sorted({x["window"] for r in by_m[m] for x in r["rows"] if x["phase"] == "test"})
            ys, lo, hi = [], [], []
            for w in ws:
                vals = [scores(r["rows"], w)[0].get(cat) for r in by_m[m]]
                vals = [v for v in vals if v is not None]
                ys.append(mean(vals))
                lo.append(min(vals) if vals else None)
                hi.append(max(vals) if vals else None)
                csv_rows.append({"category": cat, "method": m, "window": w, "mean": mean(vals), "min": lo[-1],
                                 "max": hi[-1], "n_runs": len(vals)})
            c = COLORS.get(m, "#000000")
            ax.plot(ws, ys, color=c, linewidth=2, marker="o", markersize=6, label=f"{LABELS.get(m, m)} (n={len(by_m[m])})")
            if len(by_m[m]) > 1:
                ax.vlines(ws, lo, hi, color=c, linewidth=1, alpha=0.6)
            if ws:
                ax.annotate(LABELS.get(m, m), (ws[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                            fontsize=8, color="#333333", va="center")
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_xlabel("environment window (test set at the end of each window)")
        ax.set_ylim(-3, 103)
        _style(ax)
    axes[0].set_ylabel("score (mean reward × 100)")
    paper = PAPER.get(scenario, {})
    for k, (h, f) in paper.items():
        for ax, v in ((axes[0], h), (axes[1], f)):
            ax.axhline(v, color="#bbbbbb", linewidth=0.8, linestyle=(0, (2, 3)))
            ax.text(ax.get_xlim()[0], v + 1, f"paper {k}", fontsize=7, color="#888888")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle(f"ServeLearnBench {scenario}: test score per window (executor DeepSeek-Flash; dotted = paper full-stream averages)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "by_window.png", dpi=150)
    plt.close(fig)
    write_csv(out / "by_window.csv", csv_rows)


def fig_serving_curve(runs, out: Path, k: int = 24):
    fig, ax = plt.subplots(figsize=(10, 4))
    csv_rows = []
    seen = set()
    for r in sorted(runs, key=lambda r: ORDER.index(r["method"]) if r["method"] in ORDER else 99):
        serv = sorted([x for x in r["rows"] if x["phase"] == "serving"], key=lambda x: x["timestamp"])
        if not serv:
            continue
        xs, ys = [], []
        for i in range(len(serv)):
            win = serv[max(0, i - k + 1): i + 1]
            xs.append(serv[i]["timestamp"])
            ys.append(100 * mean([x["reward"] for x in win]))
            csv_rows.append({"run_id": r["id"], "method": r["method"], "t": xs[-1], "rolling_reward": ys[-1]})
        m = r["method"]
        ax.plot(xs, ys, color=COLORS.get(m, "#000"), linewidth=1.5, alpha=0.9,
                label=LABELS.get(m, m) if m not in seen else None)
        seen.add(m)
    starts = sorted({min(x["timestamp"] for x in r["rows"] if x["phase"] == "serving" and x["window"] == w)
                     for r in runs for w in {x["window"] for x in r["rows"] if x["phase"] == "serving"}})
    for s in starts[1:]:
        ax.axvline(s - 0.5, color="#cccccc", linewidth=0.8, linestyle=(0, (2, 3)))
    ax.set_xlabel("serving stream position (window boundaries dotted; the learner is never told them)")
    ax.set_ylabel(f"served-task reward, rolling mean of {k}")
    ax.set_ylim(-3, 103)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "serving_curve.png", dpi=150)
    plt.close(fig)
    write_csv(out / "serving_curve.csv", csv_rows)


def fig_memory(runs, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    csv_rows = []
    seen = set()
    for r in runs:
        if not r["log"]:
            continue
        m = r["method"]
        xs = [x["block"] for x in r["log"]]
        ctx = [x.get("context_tokens", 0) for x in r["log"]]
        cum = []
        c = 0.0
        for x in r["log"]:
            c += x.get("learn_cost_usd", 0.0) or 0.0
            cum.append(c)
        for x, y, z in zip(xs, ctx, cum):
            csv_rows.append({"run_id": r["id"], "method": m, "block": x, "context_tokens": y, "cum_learn_usd": z})
        lab = LABELS.get(m, m) if m not in seen else None
        axes[0].plot(xs, ctx, color=COLORS.get(m, "#000"), linewidth=2, label=lab)
        axes[1].plot(xs, cum, color=COLORS.get(m, "#000"), linewidth=2, label=lab)
        seen.add(m)
    axes[0].set_ylabel("memory injected into every prompt (approx. tokens)")
    axes[1].set_ylabel("cumulative learning spend, USD (metered)")
    for ax in axes:
        ax.set_xlabel("learning blocks (12 served episodes each)")
        _style(ax)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "memory_and_learning_cost.png", dpi=150)
    plt.close(fig)
    write_csv(out / "memory_and_learning_cost.csv", csv_rows)


def fig_pareto(table, out: Path):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for t in table:
        if t["hidden"] is None:
            continue
        m = t["method"]
        x = t["test_usd_per_task_offpeak"] * 1000
        ax.scatter([x], [t["hidden"]], s=60, color=COLORS.get(m, "#000"), edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(LABELS.get(m, m), (x, t["hidden"]), xytext=(6, 4), textcoords="offset points", fontsize=8,
                    color="#333333")
    ax.set_xlabel("inference cost per test task, USD × 1000 (off-peak list price)")
    ax.set_ylabel("Hidden score (all windows)")
    ax.set_ylim(-3, 103)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "pareto_hidden_vs_cost.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="banking_l1")
    p.add_argument("--prefix", default="slb_")
    p.add_argument("--out", default="")
    p.add_argument("--include-truncated", action="store_true")
    a = p.parse_args()
    out = Path(a.out) if a.out else ROOT / "figures" / f"slb_{a.scenario}"
    out.mkdir(parents=True, exist_ok=True)
    runs = load(a.scenario, a.prefix, a.include_truncated)
    if not runs:
        raise SystemExit("no runs")
    table = run_table(runs)
    write_csv(out / "runs.csv", table)
    fig_by_window(runs, a.scenario, out)
    fig_serving_curve(runs, out)
    fig_memory(runs, out)
    fig_pareto(table, out)
    for t in table:
        h = f"{t['hidden']:.1f}" if t["hidden"] is not None else "-"
        f = f"{t['fully_specified']:.1f}" if t["fully_specified"] is not None else "-"
        print(f"{t['run_id']:<34} {t['method']:<20} H {h:>5} (n={t['n_hidden']}) F {f:>5} (n={t['n_fs']}) "
              f"serv={t['n_serving']} test$/task={t['test_usd_per_task_offpeak']:.5f} ctx={t['final_context_tokens']} "
              f"[{t['status']}]")


if __name__ == "__main__":
    main()
