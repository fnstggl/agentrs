"""Record a finished run_t2 JSON into dni/lab/LOG.jsonl (decision written after reading the result).
  PYTHONPATH=src:. python -m dni.teams.D.record_json <json> <hypothesis> <decision> "<reason>" [notes]"""
import json
import os
import sys

from dni.lab.record import record

path, hyp, decision, reason = sys.argv[1:5]
notes = sys.argv[5] if len(sys.argv) > 5 else ""
d = json.load(open(path))
arm = d["arm"]
root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
cond = "ORACLE-LAYOUT" if arm.startswith("oracle") else "no-layout"
cfg = {"arm": arm, "preset": d["preset"], "condition": cond, "retrieval": arm.startswith("knn"),
       "benchmark": "T2-TAPE v1", "group_means_seedmean": {g: v["mean"] for g, v in d["groups"].items()}}
rid = record(team="D", hypothesis=hyp, name=f"T2-TAPE {d['preset']} {arm}", config=cfg, card=d["card"] or {},
             decision=decision, reason=reason, split="dev", seeds=d["seeds"], cpu_s=d["cpu_s"],
             artifacts=[os.path.relpath(os.path.abspath(path), root)],
             notes=notes or "held-out = never-trained programs, k-shot adapt on a copy; chance-normalised accuracy")
print(rid)
