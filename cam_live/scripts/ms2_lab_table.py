"""Markdown tables of strategy-lab results (``ms2_lab.py --json``) with per-seed paired differences against a reference
rule (mean over seeds of each lifetime's mean return; bootstrap 95 % interval and sign-flip p over seeds).

    python ms2_lab_table.py LAB.json [--ref G1] [--rules L,G1,G2u,...]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from ms_report import paired  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--ref", default="G1")
    ap.add_argument("--rules", default="")
    a = ap.parse_args(argv)
    d = json.load(open(a.path))
    rules = [r for r in (a.rules.split(",") if a.rules else d["rules"].keys()) if r in d["rules"]]
    print("| rule | achieved (learn / held-out) | return (learn / held-out) | information share | necessary info | "
          "useless info | steps on ineffective | premature abandonment | route switches | authority |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rules:
        L, H = d["rules"][r]["learn"], d["rules"][r]["heldout"]
        print(f"| {r} | {L['achieved']:.3f} / {H['achieved']:.3f} | {L['ret']:.3f} / {H['ret']:.3f} | "
              f"{L['info_share']:.2f} | {L['info_meaningful']:.2f} | {L['info_useless']:.2f} | "
              f"{L['on_ineffective']:.2f} | {L['premature']:.2f} | {L['switches']:.2f} | "
              f"{d['rules'][r].get('authority_end', 0):.2f} |")
    ps = d.get("per_seed_return", {})
    if a.ref in ps:
        print()
        for r in rules:
            if r == a.ref or r not in ps:
                continue
            for ph in ("learn", "heldout"):
                p = paired(ps[a.ref][ph], ps[r][ph])
                ci = p.get("ci") or [0, 0]
                print(f"* {r} - {a.ref} ({ph}): {p['diff']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}], p {p['p']:.3f}, "
                      f"{p['higher']} of {p['n']} seeds higher")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
