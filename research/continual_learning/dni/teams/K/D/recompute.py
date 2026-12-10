"""Team K critic of D: recompute Team D's load-bearing T2-TAPE numbers from D's raw run JSONs and LOG.jsonl (read-only).

Run (research root):  PYTHONPATH=src:. taskset -c 55 /workspace/venvs/clr/bin/python dni/teams/K/D/recompute.py
Prints every number with its source file. Writes nothing.
"""
import glob
import json
import math
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
DR = os.path.join(ROOT, "dni", "teams", "D", "runs")
COMPOSITE = ("h2", "h3", "hmacro", "hlate", "h4macro")
HELD = COMPOSITE + ("hprim",)


def load(name):
    p = os.path.join(DR, name)
    return os.path.relpath(p, ROOT), json.load(open(p))


print("== 1. EGL calib held-out h3 (headline 0.977), per seed and mean")
src, d = load("t2_egl_calib.json")
h3 = [d["per_seed"][str(s)]["group_means"]["h3"] for s in d["seeds"]]
print(f"   per seed {[round(v, 3) for v in h3]}  mean {np.mean(h3):.4f}  min {np.min(h3):.3f}   [{src}]")
for g in HELD:
    v = [d["per_seed"][str(s)]["group_means"][g] for s in d["seeds"]]
    print(f"   {g:8s} mean {np.mean(v):.3f} min {np.min(v):.3f}")

print("\n== 2. Best NON-oracle control per held-out group (claim: every control <= 0.01 on composites)")
best = {g: (-9, None) for g in HELD}
for p in sorted(glob.glob(os.path.join(DR, "t2_*_calib.json"))):
    nm = os.path.basename(p)
    if any(t in nm for t in ("egl", "oracle", "_try", "BUGGY", "OLDSEM", "_s12")):
        continue
    dd = json.load(open(p))
    for g in HELD:
        m = dd["groups"].get(g, {}).get("mean")
        if m is not None and m > best[g][0]:
            best[g] = (m, nm)
for g in HELD:
    print(f"   {g:8s} {best[g][0]:+.3f}  {best[g][1]}")
print("   (also per-seed MAX over controls on composites:)")
mx = (-9, None)
for p in sorted(glob.glob(os.path.join(DR, "t2_*_calib.json"))):
    nm = os.path.basename(p)
    if any(t in nm for t in ("egl", "oracle", "_try", "BUGGY", "OLDSEM", "_s12")):
        continue
    dd = json.load(open(p))
    for g in COMPOSITE:
        if g in dd["groups"] and dd["groups"][g]["max"] > mx[0]:
            mx = (dd["groups"][g]["max"], f"{nm}:{g}")
print(f"   max single-seed composite score of any control: {mx[0]:+.3f} ({mx[1]})")

print("\n== 3. Trained-task fit of the monolithic / soft-modular controls (can they fit what they were trained on?)")
for nm in ("t2_conv_joint_calib.json", "t2_conv_fresh_calib.json", "t2_conv_replay_calib.json",
           "t2_mlp_joint_calib.json", "t2_soft_modular_joint_calib.json", "t2_knn_r1_calib.json",
           "t2_rf_r1_calib.json"):
    src, dd = load(nm)
    print(f"   {nm:34s} d1 {dd['groups']['d1']['mean']:.3f} d2 {dd['groups']['d2']['mean']:.3f} "
          f"d3 {dd['groups']['d3']['mean']:.3f} seeds {dd['seeds']}")

print("\n== 4. Which growth path EGL actually used (calib, all seeds): position of the NEW module in accepted programs")
src, d = load("t2_egl_calib.json")
n_last = n_tot = 0
for s in d["seeds"]:
    ev = d["per_seed"][str(s)]["events"]
    mods_before = 0
    for e in ev:
        if e[0] == "grow":
            prog = eval(e[2])                       # tuple literal written by D's runner
            new = max(prog)
            n_tot += 1
            n_last += int(prog[-1] == new and new not in prog[:-1])
print(f"   accepted growth events with NEW module LAST (prefix+NEW, exact-table screen level 0): {n_last}/{n_tot} [{src}]")
for nm in ("t2_egl_scrambled.json", "t2_eglg_scrambled.json", "t2_egl_shuffled.json", "t2_egl_mem3k_shuffled.json"):
    if not os.path.exists(os.path.join(DR, nm)):
        continue
    src, dd = load(nm)
    a = b = 0
    for s in dd["seeds"]:
        for e in dd["per_seed"][str(s)]["events"]:
            if e[0] == "grow":
                prog = eval(e[2])
                b += 1
                a += int(prog[-1] == max(prog) and max(prog) not in prog[:-1])
    print(f"   {nm:30s} {a}/{b}")

print("\n== 5. Data and hypothesis-space accounting (calib, from D's generator defaults)")
import sys
sys.path.insert(0, ROOT)
from dni.teams.D.tier2 import t2tape as T2     # noqa: E402
ep = T2.make({}, 0)
V, L = ep.cfg["V"], ep.cfg["L"]
n_stream_tapes = sum(len(t["x"]) for t in ep.stream)
print(f"   stream: {len(ep.stream)} tasks, {n_stream_tapes} tapes, {n_stream_tapes * L} labelled tokens")
print(f"   held-out adaptation: {ep.cfg['k_shot']} tapes = {ep.cfg['k_shot'] * L} labelled tokens "
      f"= {ep.cfg['k_shot'] * L * math.log2(V):.0f} bits")
for nsym in (8, 9, 10):
    n = nsym + nsym ** 2 + nsym ** 3
    print(f"   explain hypothesis space with |Sigma|={nsym}: {n} programs = {math.log2(n):.1f} bits")
print(f"   depth-3 composite as a radius-3 table: {V ** 7} input patterns; one radius-1 primitive: {V ** 3} entries "
      f"({V ** 3 * math.log2(V):.0f} bits)")

print("\n== 6. LOG.jsonl record of the headline run")
for line in open(os.path.join(ROOT, "dni", "lab", "LOG.jsonl")):
    r = json.loads(line)
    if r.get("run_id") == "187d308d241c":
        hb = r["scorecard"]["intelligence"].get("heldout_by_group_seedmean")
        print(f"   187d308d241c {r['name']} decision={r['decision']} seeds={r['seeds']} heldout={hb}")
