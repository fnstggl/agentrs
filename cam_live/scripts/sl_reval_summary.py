"""Learning-curve summary of ServiceLab held-out arms (LCL re-validation, 2026-12-03): per arm the start checkpoint,
integrity and outcomes; paired differences (by objective position: same world, feature and decision budget) against
reference arms, with sl_report's exact sign-flip p and bootstrap interval; the learned ranking (sl_ranking).

    python sl_reval_summary.py LABEL=RUN_DIR [LABEL=RUN_DIR ...] --world 0 --vs F,E1 [--markdown OUT]

RUN_DIR: ``<root>/w<world>/<name>`` (``<name>.json`` next to it). ``--vs``: labels the others are compared with.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sl_integrity import audit  # noqa: E402
from sl_ranking import run_ranking  # noqa: E402
from sl_report import _mean, paired, rows  # noqa: E402

PAIRED = [("discounted_return", "return"), ("achieved", "achieved"), ("good_rate_ordinary", "ordinary progress"),
          ("incompatible", "incompatible installs"), ("inspects", "inspects")]


def fmt(v: Any, d: int = 3) -> str:
    return "-" if v is None else f"{v:.{d}f}"


def main(argv: List[str] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--world", type=int, default=0)
    ap.add_argument("--vs", default="")
    ap.add_argument("--markdown", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)
    arms: Dict[str, Dict[str, Any]] = {}
    for spec in a.runs:
        label, _, path = spec.partition("=")
        path = os.path.abspath(path.rstrip("/"))
        with open(path + ".json") as f:
            rec = json.load(f)
        au = audit(path)
        rk = run_ranking(path, a.world, rec["plan"])
        arms[label] = {"path": path, "rec": rec, "rows": rows(rec), "audit": au, "rank": rk}
    L = [f"Arms (world {a.world}; {', '.join(f'{k}: {os.path.basename(v['path'])}' for k, v in arms.items())})", "",
         "| arm | code | start: decisions [experiential] | objectives | achieved | return | ordinary progress | "
         "incompatible | inspects | ranking U / pi_base / executed | trainable weights changed in run | "
         "failed installs labelled healthy |", "|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---|"]
    for k, v in arms.items():
        r, au, rk = v["rows"], v["audit"], v["rank"]
        m = (au["start"].get("manifest") or {})
        st = "none" if not m else f"{m.get('decisions')} [{(m.get('group_hashes') or {}).get('experiential', '')[:8]}]"
        L.append(f"| {k} | {v['rec'].get('code')} | {st} | {len(r)} | {sum(x['achieved'] for x in r):.0f} / {len(r)} | "
                 f"{fmt(_mean([x.get('discounted_return') for x in r]))} | "
                 f"{fmt(_mean([x.get('good_rate_ordinary') for x in r]))} | "
                 f"{fmt(_mean([x.get('incompatible') for x in r]), 2)} | {fmt(_mean([x.get('inspects') for x in r]), 2)} | "
                 f"{fmt(rk.get('U') if isinstance(rk.get('U'), float) else None, 2)} / "
                 f"{fmt(rk.get('p_base') if isinstance(rk.get('p_base'), float) else None, 2)} / "
                 f"{fmt(rk.get('mu') if isinstance(rk.get('mu'), float) else None, 2)} | "
                 f"{'yes' if au['weights_changed_first_to_last'] else 'no'} | "
                 f"{au['labels_total']['false_positive']} of {au['labels_total']['health_labels']} |")
    out: Dict[str, Any] = {"arms": {k: {"path": v["path"], "rank": v["rank"]} for k, v in arms.items()}, "pairs": {}}
    for ref in [x for x in a.vs.split(",") if x]:
        if ref not in arms:
            continue
        L += ["", f"Paired against {ref} (difference [95 % bootstrap CI], exact sign-flip p; n = paired objectives)", "",
              "| arm - " + ref + " | " + " | ".join(lbl for _, lbl in PAIRED) + " |",
              "|---|" + "---|" * len(PAIRED)]
        for k, v in arms.items():
            if k == ref:
                continue
            n = min(len(v["rows"]), len(arms[ref]["rows"]))
            cells = []
            for key, _ in PAIRED:
                pr = paired([x.get(key) for x in v["rows"][:n]], [x.get(key) for x in arms[ref]["rows"][:n]])
                out["pairs"][f"{k}-{ref}:{key}"] = pr
                cells.append("-" if not pr.get("n") else
                             f"{pr['mean']:+.3f} [{pr['ci'][0]:+.3f}, {pr['ci'][1]:+.3f}] p {pr['p']:.3f}")
            L.append(f"| {k} (n {n}) | " + " | ".join(cells) + " |")
    s = "\n".join(L)
    print(s)
    if a.markdown:
        with open(a.markdown, "w") as f:
            f.write(s + "\n")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
