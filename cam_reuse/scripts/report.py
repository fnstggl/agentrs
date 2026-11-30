"""Compare CAM Reuse arms (summaries.jsonl from run_servicelab.py / run_ornith_servicelab.py) with CAM Live LC's
statistics (``cam_live/scripts/lc_report.py``: per world the mean over objectives, then the mean over worlds with a
cluster bootstrap 95 % interval and an exact sign-flip p-value).

    python report.py NAME=PATH[,PATH...] ... [--pairs A:B,...] [--features test] [--from-obj 0] [--md OUT.md]

A PATH is a run directory or a glob; all summaries of an arm are pooled (e.g. one directory per world)."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "cam_live" / "scripts"))
from lc_report import boot_ci, mean, signflip_p  # noqa: E402  (CAM Live's statistics, reused)

MEASURES = [("achieved", "objectives achieved (share)"), ("verified_return", "discounted verified return (gamma .9)"),
            ("chose_good", "chosen action makes progress (oracle)"), ("decisions", "decisions used")]


def load(spec: str):
    rows = []
    for part in spec.split(","):
        for d in sorted(glob.glob(part)):
            p = os.path.join(d, "summaries.jsonl")
            if os.path.exists(p):
                rows += [json.loads(l) for l in open(p) if l.strip()]
    return rows


def per_world(rows, key, features=None, from_obj=0, to_obj=None):
    d = defaultdict(list)
    for r in rows:
        if features and r["feature"] not in features:
            continue
        if r["index"] < from_obj or (to_obj is not None and r["index"] > to_obj):
            continue
        v = r[key]
        d[int(r["world"])].append(float(v) if v is not None else 0.0)
    return {w: sum(v) / len(v) for w, v in d.items() if v}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+")
    ap.add_argument("--pairs", default="")
    ap.add_argument("--features", default="", help="train | test | comma list")
    ap.add_argument("--from-obj", type=int, default=0)
    ap.add_argument("--to-obj", type=int, default=None)
    ap.add_argument("--md", default="")
    a = ap.parse_args()
    sys.path.insert(0, str(HERE.parent / "src"))
    from cam_reuse.envs.servicelab import TEST_FEATURES, TRAIN_FEATURES
    feats = None
    if a.features == "train":
        feats = set(TRAIN_FEATURES)
    elif a.features == "test":
        feats = set(TEST_FEATURES)
    elif a.features:
        feats = set(a.features.split(","))
    arms = {}
    for spec in a.arms:
        name, path = spec.split("=", 1)
        arms[name] = load(path)
    lines = [f"features: {a.features or 'all'}; objectives {a.from_obj}..{a.to_obj if a.to_obj is not None else 'end'}", "",
             "| measure | " + " | ".join(arms) + " |", "|---|" + "---:|" * len(arms)]
    for key, label in MEASURES:
        cells = []
        for name, rows in arms.items():
            pw = per_world(rows, key, feats, a.from_obj, a.to_obj)
            n = sum(1 for r in rows if (not feats or r["feature"] in feats) and r["index"] >= a.from_obj
                    and (a.to_obj is None or r["index"] <= a.to_obj))
            if key == "achieved":
                k = sum(1 for r in rows if r["achieved"] and (not feats or r["feature"] in feats)
                        and r["index"] >= a.from_obj and (a.to_obj is None or r["index"] <= a.to_obj))
                cells.append(f"{k} / {n}")
            else:
                m = mean(list(pw.values()))
                cells.append(f"{m:.3f}" if m is not None else "-")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    if a.pairs:
        lines += ["", "| paired contrast (worlds) | measure | diff | 95% CI | sign-flip p | n worlds |", "|---|---|---:|---|---:|---:|"]
        for pr in a.pairs.split(","):
            x, y = pr.split(":")
            for key, label in MEASURES[:3]:
                px = per_world(arms[x], key, feats, a.from_obj, a.to_obj)
                py = per_world(arms[y], key, feats, a.from_obj, a.to_obj)
                ws = sorted(set(px) & set(py))
                diffs = [px[w] - py[w] for w in ws]
                if not diffs:
                    continue
                ci = boot_ci(diffs)
                lines.append(f"| {x} - {y} | {label} | {mean(diffs):+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] | "
                             f"{signflip_p(diffs):.3f} | {len(ws)} |")
    txt = "\n".join(lines)
    print(txt)
    if a.md:
        Path(a.md).parent.mkdir(parents=True, exist_ok=True)
        Path(a.md).write_text(txt + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
