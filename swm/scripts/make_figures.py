"""Make figures from results/<run_id>/ directories (real experiment outputs only).

Usage: python scripts/make_figures.py --group <prefix> [--out figures/<prefix>]
Every run whose run_id starts with <prefix> is loaded. Runs are grouped into series by
(condition name, exec model, learn model); seeds of the same series are averaged with 95% bootstrap CIs.

Figures (each saved as PNG + the plotted numbers as CSV next to it):
  learning_curve.png        test success vs number of learning experiences (checkpoints)
  learning_curve_cost.png   test success vs cumulative learning spend ($)
  inference_cost.png        test act-cost per task vs checkpoint
  learn_cost.png            learning cost per learning episode (running mean) vs episodes
  actions_vs_skills.png     reasoned actions vs skill calls per test task vs checkpoint (SWM conditions)
  memory_size.png           persistent memory size (tokens) vs episodes learned
  pareto.png                final success vs act-cost per task
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# one colour per memory type across every figure (colour-blind safe, Okabe-Ito)
COLORS = {"none": "#999999", "notes": "#E69F00", "notes_consolidated": "#D55E00", "rag": "#56B4E9",
          "swm": "#0072B2", "swm_rules": "#009E73", "swm_skills": "#CC79A7", "swm_map": "#F0E442"}


def load_runs(prefix: str) -> list[dict]:
    runs = []
    for d in sorted((ROOT / "results").glob(f"{prefix}*")):
        if not (d / "manifest.json").exists():
            continue
        man = json.loads((d / "manifest.json").read_text())
        eps = [json.loads(l) for l in (d / "episodes.jsonl").read_text().splitlines()] if (d / "episodes.jsonl").exists() else []
        runs.append({"dir": d, "man": man, "eps": eps})
    return runs


def series_key(man: dict) -> str:
    c = man["condition"]["name"]
    lm = man.get("learn_model") or "-"
    return f"{c} | exec={man['exec_model']} | learn={lm}"


def color_for(man: dict) -> str:
    n = man["condition"]["name"]
    for k in sorted(COLORS, key=len, reverse=True):
        if n.startswith(k):
            return COLORS[k]
    return "#000000"


def boot_ci(xs: list[float], n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    if not xs:
        return float("nan"), float("nan"), float("nan")
    m = sum(xs) / len(xs)
    if len(xs) == 1:
        return m, m, m
    r = random.Random(seed)
    bs = sorted(sum(r.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return m, bs[int(0.025 * n)], bs[int(0.975 * n)]


def per_ckpt(eps: list[dict], field: str) -> dict[int, list[float]]:
    out: dict[int, list[float]] = defaultdict(list)
    for e in eps:
        if e["phase"] == "test":
            v = e[field]
            out[e["ckpt"]].append(float(bool(v)) if field == "success" else float(v or 0))
    return out


def save_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True)
    ap.add_argument("--out")
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    out = Path(a.out) if a.out else ROOT / "figures" / a.group
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(a.group)
    if not runs:
        raise SystemExit(f"no runs with prefix {a.group}")
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        groups[series_key(r["man"])].append(r)

    def curve(field: str, fname: str, ylabel: str, xfield: str = "ckpt") -> None:
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        rows = []
        for key, rs in sorted(groups.items()):
            pooled: dict[int, list[float]] = defaultdict(list)
            for r in rs:  # per-seed means, then CI across tasks x seeds
                for c, xs in per_ckpt(r["eps"], field).items():
                    pooled[c].extend(xs)
            xs = sorted(pooled)
            if not xs:
                continue
            stats = [boot_ci(pooled[c]) for c in xs]
            ax.plot(xs, [s[0] for s in stats], marker="o", color=color_for(rs[0]["man"]), label=key)
            ax.fill_between(xs, [s[1] for s in stats], [s[2] for s in stats], color=color_for(rs[0]["man"]), alpha=0.12)
            rows += [[key, c, *s, len(pooled[c])] for c, s in zip(xs, stats)]
        ax.set_xlabel("learning experiences (tasks)")
        ax.set_ylabel(ylabel)
        ax.set_title(a.title or a.group, fontsize=9)
        ax.legend(fontsize=6, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / fname, dpi=160)
        plt.close(fig)
        save_csv(out / fname.replace(".png", ".csv"), ["series", "ckpt", "mean", "lo", "hi", "n"], rows)

    curve("success", "learning_curve.png", "test success rate (95% CI)")
    curve("act_cost", "inference_cost.png", "inference $ per test task")
    curve("n_actions", "reasoned_actions.png", "reasoned actions per test task")
    curve("n_skill_calls", "skill_calls.png", "skill calls per test task")
    curve("prompt_tokens", "prompt_tokens.png", "prompt tokens per test task")

    # success vs cumulative learning spend
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    rows = []
    for key, rs in sorted(groups.items()):
        for r in rs:
            learn = [e for e in r["eps"] if e["phase"] == "learn"]
            cum, spend = 0.0, {0: 0.0}
            for e in learn:
                cum += e["act_cost"] + e["learn_cost"]
                spend[e["ckpt"]] = cum
            pc = per_ckpt(r["eps"], "success")
            xs = sorted(c for c in pc if c in spend)
            ax.plot([spend[c] for c in xs], [sum(pc[c]) / len(pc[c]) for c in xs], marker="o",
                    color=color_for(r["man"]), label=key, alpha=0.8)
            rows += [[key, r["man"]["run_id"], c, spend[c], sum(pc[c]) / len(pc[c])] for c in xs]
    ax.set_xlabel("cumulative learning-phase spend, $ (acting + learning updates)")
    ax.set_ylabel("test success rate")
    ax.legend(fontsize=6, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "learning_curve_cost.png", dpi=160)
    plt.close(fig)
    save_csv(out / "learning_curve_cost.csv", ["series", "run", "ckpt", "cum_spend", "success"], rows)

    # learning cost per episode (running mean) and memory size
    for field, fname, ylabel in (("learn_cost", "learn_cost.png", "learning-update $ per episode (running mean)"),
                                 ("memory_tokens", "memory_size.png", "persistent memory size (approx tokens)")):
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        rows = []
        for key, rs in sorted(groups.items()):
            for r in rs:
                learn = [e for e in r["eps"] if e["phase"] == "learn"]
                if not learn:
                    continue
                ys, acc = [], 0.0
                for i, e in enumerate(learn, 1):
                    if field == "learn_cost":
                        acc += e["learn_cost"]
                        ys.append(acc / i)
                    else:
                        ys.append(e["memory_tokens"])
                ax.plot(range(1, len(ys) + 1), ys, color=color_for(r["man"]), label=key, alpha=0.8)
                rows += [[key, r["man"]["run_id"], i, y] for i, y in enumerate(ys, 1)]
        ax.set_xlabel("learning experiences (tasks)")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=6, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / fname, dpi=160)
        plt.close(fig)
        save_csv(out / fname.replace(".png", ".csv"), ["series", "run", "episode", "value"], rows)

    # pareto at final checkpoint
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    rows = []
    for key, rs in sorted(groups.items()):
        succ, cost = [], []
        for r in rs:
            tests = [e for e in r["eps"] if e["phase"] == "test"]
            if not tests:
                continue
            last = max(e["ckpt"] for e in tests)
            fin = [e for e in tests if e["ckpt"] == last]
            succ.append(sum(bool(e["success"]) for e in fin) / len(fin))
            cost.append(sum(e["act_cost"] for e in fin) / len(fin))
        if succ:
            x, y = sum(cost) / len(cost), sum(succ) / len(succ)
            ax.scatter([x], [y], color=color_for(rs[0]["man"]), s=40)
            ax.annotate(key.split(" | ")[0] + " / " + key.split("exec=")[1].split(" |")[0], (x, y), fontsize=6,
                        xytext=(3, 3), textcoords="offset points")
            rows.append([key, x, y, len(succ)])
    ax.set_xscale("log")
    ax.set_xlabel("inference $ per test task (log)")
    ax.set_ylabel("test success rate at final checkpoint")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "pareto.png", dpi=160)
    plt.close(fig)
    save_csv(out / "pareto.csv", ["series", "act_cost", "success", "n_runs"], rows)
    print(f"wrote figures for {len(runs)} runs to {out}")


if __name__ == "__main__":
    main()
