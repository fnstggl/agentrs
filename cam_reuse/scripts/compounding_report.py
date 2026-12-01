"""R9 compounding statistic (pre-registered in designs/R8_R9_strategic_rl.md): does experienced CAM learn an unfamiliar
family faster than fresh CAM, beyond its zero-shot head start?

Per test instance (mech seed), mean verified return of each arm over its repetitions; then, paired by instance:
  D0  = sw25   - frozen      head start of experience before any mech learning (k = 0)
  Dk  = expk   - freshk      difference after k mech iterations with identical tasks and budget
  Dk - D0 = (expk - sw25) - (freshk - frozen)   difference in what the k iterations of learning gained
"Experienced CAM learns faster" is supported only if Dk - D0 > 0 (CI excluding 0). Validation curves (mech validation
seeds, the runs' own val_it*.json) are reported descriptively.

    python compounding_report.py --episodes A/episodes.jsonl B/episodes.jsonl --runs exp=DIR fresh=DIR --md OUT.md
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
import cam_reuse  # noqa: E402,F401
from lc_report import boot_ci, signflip_p  # noqa: E402


def fmt(d):
    if not d:
        return "n/a"
    lo, hi = boot_ci(d)
    return f"{mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}] p={signflip_p(d):.3f} (n={len(d)})"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", nargs="+", required=True)
    ap.add_argument("--runs", nargs="+", default=[], help="NAME=GRPO_RUN_DIR (validation curves)")
    ap.add_argument("--family", default="mech")
    ap.add_argument("--ks", default="5,10")
    ap.add_argument("--suffixes", default="", help="training-seed arm suffixes, e.g. ',_s2,_s3' (R9r)")
    ap.add_argument("--md", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for p in a.episodes for l in open(p)]
    rows = [r for r in rows if r["family"] == a.family]
    cell = defaultdict(list)
    for r in rows:
        cell[(r["arm"], r["seed"])].append(r)
    seeds = sorted({r["seed"] for r in rows})

    def per(arm, key):
        return {s: mean(float(r[key]) for r in cell[(arm, s)]) for s in seeds if cell.get((arm, s))}

    L = [f"# R9 compounding test - {a.family} test instances", "",
         "Paired by instance; mean [95% cluster-bootstrap CI] sign-flip p.", "",
         "| quantity | return | achieved |", "|---|---|---|"]

    def diff(x, y, key):
        px, py = per(x, key), per(y, key)
        return [px[s] - py[s] for s in seeds if s in px and s in py]

    def dd(x1, y1, x0, y0, key):
        p = [per(n, key) for n in (x1, y1, x0, y0)]
        return [p[0][s] - p[1][s] - (p[2][s] - p[3][s]) for s in seeds if all(s in q for q in p)]

    for arm in sorted({r["arm"] for r in rows}):
        L.append(f"| mean `{arm}` | {mean(float(r['return']) for r in rows if r['arm'] == arm):.3f} | "
                 f"{mean(float(r['achieved']) for r in rows if r['arm'] == arm):.3f} |")
    L.append(f"| D0 = sw25 - frozen (head start) | {fmt(diff('sw25', 'frozen', 'return'))} | "
             f"{fmt(diff('sw25', 'frozen', 'achieved'))} |")
    for k in a.ks.split(","):
        L.append(f"| D{k} = exp{k} - fresh{k} | {fmt(diff(f'exp{k}', f'fresh{k}', 'return'))} | "
                 f"{fmt(diff(f'exp{k}', f'fresh{k}', 'achieved'))} |")
        L.append(f"| **D{k} - D0** (learning-rate difference) | {fmt(dd(f'exp{k}', f'fresh{k}', 'sw25', 'frozen', 'return'))} | "
                 f"{fmt(dd(f'exp{k}', f'fresh{k}', 'sw25', 'frozen', 'achieved'))} |")
        L.append(f"| gain exp{k} - sw25 | {fmt(diff(f'exp{k}', 'sw25', 'return'))} | "
                 f"{fmt(diff(f'exp{k}', 'sw25', 'achieved'))} |")
        L.append(f"| gain fresh{k} - frozen | {fmt(diff(f'fresh{k}', 'frozen', 'return'))} | "
                 f"{fmt(diff(f'fresh{k}', 'frozen', 'achieved'))} |")
    sfx = a.suffixes.split(",") if a.suffixes else []
    if len(sfx) > 1:
        L += ["", "## Over training seeds (arm suffixes " + ", ".join(repr(x) for x in sfx) + ")", "",
              "Per training seed, and the per-instance mean over seeds (CI and p over instances).", "",
              "| quantity | " + " | ".join(f"seed{x or ' 1'}" for x in sfx) + " | mean over seeds | seeds > 0 |",
              "|---|" + "---|" * (len(sfx) + 2)]
        for k in a.ks.split(","):
            for what, f in ((f"D{k} - D0 return", lambda x: dd(f"exp{k}{x}", f"fresh{k}{x}", "sw25", "frozen", "return")),
                            (f"D{k} - D0 achieved", lambda x: dd(f"exp{k}{x}", f"fresh{k}{x}", "sw25", "frozen", "achieved")),
                            (f"D{k} return", lambda x: diff(f"exp{k}{x}", f"fresh{k}{x}", "return")),
                            (f"gain exp{k} - sw25 return", lambda x: diff(f"exp{k}{x}", "sw25", "return")),
                            (f"gain fresh{k} - frozen return", lambda x: diff(f"fresh{k}{x}", "frozen", "return"))):
                per_seed = [f(x) for x in sfx]
                if not all(per_seed) or len({len(v) for v in per_seed}) != 1:
                    L.append(f"| {what} | " + " | ".join(f"{mean(v):+.3f}" if v else "n/a" for v in per_seed) + " | n/a | |")
                    continue
                pooled = [mean(v[i] for v in per_seed) for i in range(len(per_seed[0]))]
                L.append(f"| {what} | " + " | ".join(f"{mean(v):+.3f}" for v in per_seed) + f" | {fmt(pooled)} | "
                         f"{sum(mean(v) > 0 for v in per_seed)}/{len(sfx)} |")
    if a.runs:
        L += ["", "## Validation curves (mech validation seeds, descriptive)", "", "| run | k | return | achieved |",
              "|---|---|---|---|"]
        for spec in a.runs:
            name, d = spec.split("=", 1)
            for p in sorted(Path(d).glob("val_it*.json"), key=lambda q: int(q.stem[6:])):
                s = json.load(open(p))["summary"].get(a.family)
                if s:
                    L.append(f"| {name} | {p.stem[6:]} | {s['return']:.3f} | {s['achieved']:.3f} |")
    Path(a.md).write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
