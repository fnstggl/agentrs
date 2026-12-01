"""Print every new evaluation summary line of every run under the given experiment directories (poll loop; used as
a monitor). Also reports runs whose log shows a Python traceback.

usage: python watch_evals.py EXP_DIR [EXP_DIR...]
"""
import glob
import json
import os
import re
import sys
import time

dirs = sys.argv[1:]
seen = {}
errs = set()
first = True
while True:
    for d in dirs:
        for f in glob.glob(os.path.join(d, "*", "eval_summary.jsonl")):
            run = os.path.relpath(os.path.dirname(f), os.path.dirname(d.rstrip("/")))
            lines = open(f).read().splitlines()
            n0 = seen.get(f, len(lines) if first else 0)
            for l in lines[n0:]:
                try:
                    s = json.loads(l)
                except Exception:
                    continue
                if "train_families_score" in s:          # Crucible (N6)
                    print(f"{run}: {s['env_steps'] // 1000}k score trainFam {s.get('train_families_score', 0):+.3f} "
                          f"(succ {s.get('train_families_success', 0):.2f}) valFam {s.get('val_families_score', 0):+.3f} "
                          f"(succ {s.get('val_families_success', 0):.2f})", flush=True)
                else:
                    print(f"{run}: {s['env_steps'] // 1000}k all {s.get('all_achieved')}/{s.get('all_n')} "
                          f"trainF {s.get('train_feat_achieved')}/64 testF {s.get('test_feat_achieved')}/64 "
                          f"R {s.get('all_return', 0):.3f} prog {s.get('all_progress', 0):.3f}", flush=True)
            seen[f] = len(lines)
    for log in glob.glob("/workspace/cam-num/logs/*.log"):
        if log in errs:
            continue
        try:
            txt = open(log, errors="ignore").read()[-20000:]
        except Exception:
            continue
        if re.search(r"Traceback \(most recent call last\)|CUDA out of memory|Killed", txt):
            errs.add(log)
            print(f"ERROR in {os.path.basename(log)}: {txt.strip().splitlines()[-1][:200]}", flush=True)
    first = False
    time.sleep(30)
