"""Online performance while learning (regret view): mean reward of SERVED episodes per window and slice, per run.
Test sets measure the memory at the end of each window; served episodes measure how many customers were handled
correctly while the method was still learning.

  python swm/scripts/slb_serving.py --scenario banking_l1 --exec glm-flash [--include-chains]
"""
from __future__ import annotations

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def rows(path: Path) -> list[dict]:
    t = gzip.decompress(path.read_bytes()).decode() if path.suffix == ".gz" else path.read_text()
    return [r for r in (json.loads(x) for x in t.splitlines() if x.strip()) if "config" not in r]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="banking_l1")
    ap.add_argument("--exec", default="ds-flash")
    ap.add_argument("--include-chains", action="store_true")
    a = ap.parse_args()
    runs = []
    for d in sorted((ROOT / "results" / "slb").iterdir()):
        mf = d / "manifest.json"
        f = d / "rows.jsonl" if (d / "rows.jsonl").exists() else d / "rows.jsonl.gz"
        if not (mf.exists() and f.exists()):
            continue
        m = json.loads(mf.read_text())
        if m.get("scenario") == a.scenario and m.get("exec_model") == a.exec and not m.get("truncated"):
            runs.append((d.name, m["method"], rows(f)))
    if a.include_chains:
        for d in sorted((ROOT / "results" / "slb_chain").glob("*")):
            mf, f = d / "manifest.json", d / f"p1_{a.scenario}.jsonl"
            if mf.exists() and f.exists():
                m = json.loads(mf.read_text())
                if m.get("exec_model") == a.exec:
                    runs.append((d.name + ":p1", m["method"], rows(f)))
    print(f"{'run':<52} {'method':<26} serving mean reward on hidden-dependent episodes, per window | all windows")
    for name, method, rs in runs:
        sv = [r for r in rs if r.get("phase") == "serving"]
        if not sv:
            continue
        by_w = defaultdict(list)
        for r in sv:
            if r.get("category") == "hidden":
                by_w[int(r["window"])].append(float(r["reward"]))
        allh = [x for v in by_w.values() for x in v]
        cells = " ".join(f"w{w}:{100 * sum(v) / len(v):5.1f}" for w, v in sorted(by_w.items()))
        print(f"{name:<52} {method:<26} {cells} | {100 * sum(allh) / len(allh):5.1f} (n={len(allh)})")


if __name__ == "__main__":
    main()
