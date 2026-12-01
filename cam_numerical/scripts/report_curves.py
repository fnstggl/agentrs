"""Learning-curve table for every run under the given experiment directories (from eval_summary.jsonl).

Wave-1 AMAGO runs (tags "epNNNNN") logged env_steps one epoch low for every evaluation after the first (AMAGO sets
``self.epoch`` at the end of an epoch); this report corrects them with the run's steps_per_epoch. Later runs log the
collected frames directly (tags "evNNN_<frames>").

usage: python report_curves.py EXP_DIR [EXP_DIR...] [--md]
"""
import glob
import json
import os
import sys

md = "--md" in sys.argv
dirs = [d for d in sys.argv[1:] if not d.startswith("--")]
for d in dirs:
    for run in sorted(glob.glob(os.path.join(d, "*"))):
        f = os.path.join(run, "eval_summary.jsonl")
        if not os.path.exists(f):
            continue
        meta = json.load(open(os.path.join(run, "run.json"))) if os.path.exists(os.path.join(run, "run.json")) else {}
        spe = meta.get("steps_per_epoch", 0)
        rows = [json.loads(l) for l in open(f)]
        pts = []
        for i, r in enumerate(rows):
            steps = r["env_steps"]
            if r["tag"].startswith("ep") and i > 0 and meta.get("kind") == "amago_servicelab":
                steps += spe
            pts.append((steps, r))
        name = os.path.relpath(run, os.path.dirname(d.rstrip("/")))
        done = "finished" in meta
        cells = [f"{s // 1000}k:{r.get('all_achieved')}|{r.get('all_return', 0):.2f}" for s, r in pts]
        if md:
            print(f"| {name}{'' if done else ' (running)'} | " + " ".join(cells) + " |")
        else:
            print(f"{name:28s}{'*' if not done else ' '} " + "  ".join(cells))
