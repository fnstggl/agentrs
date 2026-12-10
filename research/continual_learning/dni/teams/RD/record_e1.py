"""Record E1/E2 runs. Usage: python record_e1.py RUNKEY HEAD HYP DECISION "reason" ["notes"]
RUNKEY e.g. mono-ft_s0 (file runs/e1_<RUNKEY>.json)."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, ROOT)
from score import card_e1
from dni.lab.record import record

key, head, hyp, decision, reason = sys.argv[1:6]
notes = sys.argv[6] if len(sys.argv) > 6 else ""
o = json.load(open(os.path.join(HERE, "runs", f"e1_{key}.json")))
card, A = card_e1(o, head)
card["architecture"]["head"] = head
if "stale" in o["acc"] and "oracle" in o["acc"]:
    fr = []
    for r in range(2, len(o["probe"])):
        g = lambda h: float(np.mean(o["acc"][h][r][:r - 1]))
        den = g("oracle") - g("stale")
        fr.append((g("linN") - g("stale")) / den if abs(den) > 1e-9 else None)
    card["intelligence"]["transport_fraction_of_stale_to_oracle_old_gap_by_row"] = fr
card["diagnostics"] = o["info"]
rid = record(team="RD", hypothesis=hyp, name=f"E1 {o['arm']} head={head} seed {o['seed']}",
             config={"script": "dni/teams/RD/run_e1.py", **o["args"], "head": head,
                     "stream": "split_cifar100(seed,10): tasks 0-7 trained, 8-9 held out (20 classes)"},
             card=card, decision=decision, reason=reason, split="validation", seeds=[o["seed"]], cpu_s=o.get("cpu_s"),
             artifacts=[f"dni/teams/RD/runs/e1_{key}.json"], notes=notes)
print(rid)
