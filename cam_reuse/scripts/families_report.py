"""Report for eval_families.py outputs (CAM Reuse R8 / R9): every arm vs a reference arm on the same test instances,
per family and pooled; paired by instance (family, seed), cluster bootstrap and sign-flip p (CAM Live's statistics).

    python families_report.py --episodes DIR/episodes.jsonl [DIR2/episodes.jsonl ...] --ref frozen --md OUT.md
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", nargs="+", required=True)
    ap.add_argument("--ref", default="frozen")
    ap.add_argument("--md", required=True)
    ap.add_argument("--title", default="Test instances")
    a = ap.parse_args()
    rows = [json.loads(l) for p in a.episodes for l in open(p)]
    arms = sorted({r["arm"] for r in rows}, key=lambda x: (x != a.ref, x))
    fams = sorted({r["family"] for r in rows})
    cell = defaultdict(list)                                   # (arm, family, seed) -> returns
    for r in rows:
        cell[(r["arm"], r["family"], r["seed"])].append(r)
    L = [f"# {a.title}", "", f"Paired by instance (family, seed); difference vs `{a.ref}`: mean [95% cluster-bootstrap "
         "CI] sign-flip p. Return = verified discounted return (gamma 0.9).", "",
         "| arm | family | episodes | achieved | return | invalid/decision | decisions | return vs ref | achieved vs ref |",
         "|---|---|---|---|---|---|---|---|---|"]
    for arm in arms:
        for fam in fams + ["all"]:
            sel = [r for r in rows if r["arm"] == arm and (fam == "all" or r["family"] == fam)]
            if not sel:
                continue
            dec = sum(r["decisions"] for r in sel) or 1
            line = (f"| {arm} | {fam} | {len(sel)} | {mean(float(r['achieved']) for r in sel):.3f} | "
                    f"{mean(r['return'] for r in sel):.3f} | {sum(r['invalid'] for r in sel) / dec:.3f} | "
                    f"{dec / len(sel):.1f} |")
            if arm == a.ref:
                L.append(line + " - | - |")
                continue
            out = []
            for key in ("return", "achieved"):
                d = []
                for (ar, f, s), rs in cell.items():
                    if ar != arm or (fam != "all" and f != fam):
                        continue
                    ref = cell.get((a.ref, f, s))
                    if ref:
                        d.append(mean(float(r[key]) for r in rs) - mean(float(r[key]) for r in ref))
                if d:
                    lo, hi = boot_ci(d)
                    out.append(f"{mean(d):+.3f} [{lo:+.3f}, {hi:+.3f}] p={signflip_p(d):.3f}")
                else:
                    out.append("n/a")
            L.append(line + f" {out[0]} | {out[1]} |")
    Path(a.md).write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
