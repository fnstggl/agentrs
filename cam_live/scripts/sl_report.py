"""Paired report of ServiceLab runs of the real agent (eval/servicelab.py): per objective and per block, arm minus
baseline, paired by objective position (same world, feature and decision budget), with a sign-flip p value and a
bootstrap interval over objectives. Evaluation-only numbers (the oracle's progress actions) are never given to CAM.

    python sl_report.py RUN_A.json RUN_B.json [--block 4] [--markdown OUT]
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from typing import Any, Dict, List, Optional

MEASURES = [("achieved", "objectives achieved"), ("discounted_return", "discounted verified return"),
            ("final_share", "final acceptance share"), ("good_rate", "chosen action is a progress action (all)"),
            ("good_rate_ordinary", "... ordinary decisions only"), ("good_rate_experiment", "... experiments only"),
            ("incompatible", "incompatible installs"), ("dependency", "dependency failures"), ("noops", "no-op repeats"),
            ("inspects", "inspect actions")]


def load(p: str) -> Dict[str, Any]:
    with open(p) as f:
        return json.load(f)


def rows(run: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for o in run["objectives"]:
        s = dict(o.get("servicelab") or {})
        s["achieved"] = 1.0 if s.get("achieved") else 0.0
        st = o.get("lcl_state") or {}
        s["alpha"] = st.get("alpha")
        s["lvl_ordinary"] = (st.get("levels") or {}).get("ordinary")
        s["feature"] = o.get("feature")
        s["argmax_changed"] = _mean([1.0 if d.get("argmax_changed") else 0.0 for d in (o.get("lcl") or {}).get(
            "decisions", []) if d.get("mode") == "ordinary"])
        out.append(s)
    return out


def _mean(xs: List[Optional[float]]) -> Optional[float]:
    xs = [float(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def paired(a: List[Optional[float]], b: List[Optional[float]], seed: int = 0) -> Dict[str, Any]:
    d = [x - y for x, y in zip(a, b) if x is not None and y is not None]
    if not d:
        return {"n": 0}
    m = sum(d) / len(d)
    if len(d) <= 16:                                   # exact sign-flip
        signs = itertools.product((1, -1), repeat=len(d))
        null = [abs(sum(s * x for s, x in zip(sg, d)) / len(d)) for sg in signs]
    else:
        r = random.Random(seed)
        null = [abs(sum(x * r.choice((1, -1)) for x in d) / len(d)) for _ in range(20000)]
    p = sum(1 for v in null if v >= abs(m) - 1e-12) / len(null)
    r = random.Random(seed + 1)
    boots = sorted(sum(r.choice(d) for _ in d) / len(d) for _ in range(5000))
    return {"n": len(d), "mean": m, "ci": [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]],
            "p": p}


def report(pa: str, pb: str, block: int) -> str:
    A, B = load(pa), load(pb)
    ra, rb = rows(A), rows(B)
    n = min(len(ra), len(rb))
    lines = [f"# {A['name']} vs {B['name']} (world {A.get('world')}; {n} paired objectives; "
             f"code {A.get('code')} / {B.get('code')})", "",
             "| measure | " + A["name"] + " | " + B["name"] + " | difference [95 % CI], sign-flip p |", "|---|---:|---:|---|"]
    for key, label in MEASURES:
        xa = [r.get(key) for r in ra[:n]]
        xb = [r.get(key) for r in rb[:n]]
        pr = paired(xa, xb)
        ma, mb = _mean(xa), _mean(xb)
        if pr["n"] == 0:
            continue
        lines.append(f"| {label} | {ma:.3f} | {mb:.3f} | {pr['mean']:+.3f} [{pr['ci'][0]:+.3f}, {pr['ci'][1]:+.3f}], "
                     f"p {pr['p']:.3f} |")
    lines += ["", "By block of objectives (mean per objective):", "",
              "| objectives | return A / B | achieved A / B | ordinary progress A / B | authority (A) |",
              "|---|---|---|---|---|"]
    for i in range(0, n, block):
        sa, sb = ra[i:i + block], rb[i:i + block]
        f = lambda rs, k: _mean([r.get(k) for r in rs])          # noqa: E731
        fmt = lambda v: "-" if v is None else f"{v:.3f}"            # noqa: E731
        lines.append(f"| {i}-{i + len(sa) - 1} | {fmt(f(sa, 'discounted_return'))} / {fmt(f(sb, 'discounted_return'))}"
                     f" | {sum(r['achieved'] for r in sa):.0f} / {sum(r['achieved'] for r in sb):.0f} | "
                     f"{fmt(f(sa, 'good_rate_ordinary'))} / {fmt(f(sb, 'good_rate_ordinary'))} | "
                     f"alpha {fmt(f(sa, 'alpha'))} |")
    lines += ["", "Per objective:", "", "| # | feature | A: achieved, return, sequence | B: achieved, return, sequence |",
              "|---|---|---|---|"]
    for i in range(n):
        x, y = ra[i], rb[i]
        lines.append(f"| {i} | {x['feature']} | {int(x['achieved'])}, {x.get('discounted_return', 0):.2f}, "
                     f"{' '.join(x.get('sequence', []))[:300]} | {int(y['achieved'])}, "
                     f"{y.get('discounted_return', 0):.2f}, {' '.join(y.get('sequence', []))[:300]} |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--block", type=int, default=4)
    ap.add_argument("--markdown", default="")
    a = ap.parse_args()
    s = report(a.a, a.b, a.block)
    print(s)
    if a.markdown:
        with open(a.markdown, "w") as f:
            f.write(s + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
