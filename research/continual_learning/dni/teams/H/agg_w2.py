"""Aggregate wave-2 runs into the tables of RESULTS_W2.md.  python3 dni/teams/H/agg_w2.py"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(pat):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(HERE, "runs", pat)))]


def table(runs, joint, label_free, extra=()):
    keys = ["oracle"] + label_free + [joint] + list(extra)
    print(f"| arm | final (mean over {len(runs)} seeds) | per seed | avg forgetting | selection acc |")
    print("|---|---|---|---|---|")
    for k in keys:
        f = [r["final"][k] for r in runs if k in r["final"]]
        g = [r["forgetting"][k] for r in runs if k in r["forgetting"] and r["forgetting"][k] is not None]
        s = [r["sel_final"][k] for r in runs if k in r["sel_final"]]
        print(f"| {k} | {np.mean(f):.4f} | {', '.join(f'{x:.4f}' for x in f)} | {np.mean(g) if g else float('nan'):.4f} | "
              f"{np.mean(s):.4f} |" if s else f"| {k} | {np.mean(f):.4f} | {', '.join(f'{x:.4f}' for x in f)} | "
              f"{np.mean(g) if g else float('nan'):.4f} | — |")
    d = [r["final"]["ridgeP_max"] - r["final"][joint] for r in runs if "ridgeP_max" in r["final"]]
    if d:
        print(f"\npaired versioned(ridgeP_max) - joint: {np.mean(d):+.4f} (per seed {', '.join(f'{x:+.4f}' for x in d)})")
    for r in runs:
        if "ridgeP_max" in r["sel_final"]:
            sJ = r["sel_final"]["ridgeP_max"]; aJ = r["final"][joint]; aV = r["final"]["ridgeP_max"]
            print(f"seed {r['seed']}: joint acc {aJ:.4f}, its task-ID acc {sJ:.4f}, joint acc | task right {aJ / sJ:.4f}, "
                  f"versioned acc | task right {aV / sJ:.4f}, headroom bound s_J (1 - aJ/s_J) = {sJ * (1 - aJ / sJ):.4f}")
        print(f"seed {r['seed']} info:", json.dumps({k: v for k, v in r["fin"].items() if k != "angles"}))


print("## CLIP"); table(load("w2_clip_s[0-9].json"), "ridgeP_100",
                        ["ridgeP_max", "ridgeH_max", "lda_shared", "qda_task", "qda_task_z", "own_z", "own_q", "energy_z",
                         "energy_q", "comb_z", "synth_head", "nc_route", "poe_P", "poe_H"],
                        ["ridgeH_100", "lda_100", "er_core", "er_full"])
print("\n## scratch"); table(load("w2_scratch_s*.json"), "ridgeP_100",
                            ["ridgeP_max", "ridgeP_sum", "lda_rand", "qda_task_rand", "own_z", "own_q", "energy_z", "energy_q",
                             "comb_z", "nc_pixel", "nc_rand"], ["lda_100"])
print("\n## rot"); table(load("w2_rot_s*_T20.json"), "ridgeP_10",
                        ["ridgeT", "comb_z", "lda_taskclass", "qda_task", "qda_task_z", "own_z", "own_q", "energy_z",
                         "energy_q", "nc_route"], ["er_equal_bytes", "er_2000"])
