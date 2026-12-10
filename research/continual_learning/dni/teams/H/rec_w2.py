"""Record Team H wave-2 runs (one LOG line per run file). Idempotence is the caller's job: run once per file.
usage: /workspace/venvs/clr/bin/python dni/teams/H/rec_w2.py runs/w2_clip_s0.json [more files]"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
from dni.lab.record import record  # noqa: E402

HYP = {"clip": "H-H4 / H-H5", "scratch": "H-H6", "rot": "H-H7"}
JOINT = {"clip": "ridgeP_100", "scratch": "ridgeP_100", "rot": "ridgeP_10"}
out = {}
for f in sys.argv[1:]:
    r = json.load(open(os.path.join(HERE, f) if not os.path.isabs(f) else f))
    stream = "clip" if "clip" in f else ("scratch" if "scratch" in f else "rot")
    fin, sel = r["final"], r["sel_final"]
    lab = {k: v for k, v in fin.items() if k in sel and k != "oracle"}
    best = max(lab, key=lab.get)
    jh = fin[JOINT[stream]]
    card = {"final_avg": fin, "avg_forgetting": r["forgetting"], "selection_acc_final": sel, "info": r["fin"],
            "best_label_free": best, "best_label_free_final": fin[best], "joint_exact_head_final": jh,
            "oracle_final": fin["oracle"], "scorecard_best": r["cards"][best], "scorecard_joint": r["cards"][JOINT[stream]]}
    beat = fin[best] - jh
    decision = "discard" if beat <= 0.005 else "iterate"
    reason = (f"{stream} seed {r['seed']}: best label-free selector {best} {fin[best]:.4f} vs joint exact head {jh:.4f} "
              f"(diff {beat:+.4f}); oracle {fin['oracle']:.4f}")
    rid = record("H", HYP[stream], f"W2 versioned growth, label-free selectors, {stream} seed {r['seed']}",
                 {"script": f"dni/teams/H/sel_{stream}.py", "seed": r["seed"], "run_file": f"dni/teams/H/{f}"},
                 card, decision, reason, split="validation", seeds=[r["seed"]], cpu_s=r.get("sec"),
                 artifacts=[f"dni/teams/H/{f}"])
    out[f] = rid
    print(rid, reason)
ids_p = os.path.join(HERE, "runs", "record_ids_w2.json")
old = json.load(open(ids_p)) if os.path.exists(ids_p) else {}
old.update(out)
json.dump(old, open(ids_p, "w"), indent=1)
