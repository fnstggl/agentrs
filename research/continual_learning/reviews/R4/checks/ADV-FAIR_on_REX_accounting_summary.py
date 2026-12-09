"""ADV-FAIR (Round 4): summary tables for ADV-FAIR_on_REX_accounting.py (parts A-D). Pure aggregation of the JSON files
in reviews/R4/checks/ADV-FAIR_on_REX_accounting/ and SYN-SIMPLE's check-A raw files; no learner is run.

    PYTHONPATH=src taskset -c 52 /workspace/venvs/clr/bin/python reviews/R4/checks/ADV-FAIR_on_REX_accounting_summary.py
Output: reviews/R4/checks/ADV-FAIR_on_REX_accounting.out
"""
import glob
import json
import os

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
ACC = os.path.join(HERE, "ADV-FAIR_on_REX_accounting")
OUTA = os.path.join(ROOT, "reviews", "R3", "SYN-SIMPLE", "checks", "out_a")
lines = []


def pr(s=""):
    lines.append(s)
    print(s)


def ci(v):
    v = np.asarray(v, float)
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return f"{v.mean():+.3f} ± {h:.3f}"


def load(p):
    return json.load(open(p))


pr("# ADV-FAIR on REX: matched-budget audit (dev / sanity seeds 0-2; mean ± 95% t half-width)")
pr()
pr("## A. Check-A sanity streams: REX (SYN-SIMPLE raw) vs replay re-run at REX's byte count")
for name in ("cls", "comp"):
    rex = [load(os.path.join(OUTA, f"{name}__rex__{s}.json")) for s in (0, 1, 2)]
    rep0 = [load(os.path.join(OUTA, f"{name}__replay__{s}.json")) for s in (0, 1, 2)]
    rep = [load(os.path.join(ACC, f"A_{name}_s{s}.json")) for s in (0, 1, 2)]
    pr(f"- {name}: REX bytes {rex[0]['resources']['persistent_bytes']}, original replay bytes "
       f"{rep0[0]['resources']['persistent_bytes']} (ratio {rex[0]['resources']['persistent_bytes'] / rep0[0]['resources']['persistent_bytes']:.3f}); "
       f"byte-matched replay buffer {rep[0]['replay_M_matched']} rows ({rep[0]['replay_bytes_matched']} B; stream "
       f"{rep[0]['stream_rows']} rows)")
    for k in ("final", "min_task", "forget_mean", "learn", "heldout"):
        if rex[0].get(k) is None:
            continue
        a = [r[k] for r in rex]
        b = [r[k] for r in rep]
        c = [r[k] for r in rep0]
        pr(f"  - {k:11s} REX {np.mean(a):.3f} | replay@REX-bytes {np.mean(b):.3f} | replay@original {np.mean(c):.3f} "
           f"| paired REX - replay@REX-bytes {ci(np.subtract(a, b))}")
pr()
pr("## B. Counted (DESIGN §3 formula, rex2.persistent_bytes) vs allocated bytes after 60 events; does 1 MiB bind?")
pr("| family | mode | D | counted | allocated | alloc/counted | stream rows | REX archive rows | replay buffer rows |")
pr("|---|---|---|---|---|---|---|---|---|")
for p in sorted(glob.glob(os.path.join(ACC, "B_*.json"))):
    r = load(p)
    pr(f"| {r['family']} {r['preset']} | {r['mode']} | {r['D']} | {r['counted_persistent_bytes']} | "
       f"{r['allocated_bytes']} | {r['allocated_over_counted']:.2f} | {r['stream_rows']} | {r['rex_archive_rows']} | "
       f"{r['replay_buffer_rows_at_1MiB']} |")
r = load(os.path.join(ACC, "B_E-B4_calib_rexc.json"))
pr("E-B4 REX-C allocation by attribute: " + ", ".join(f"{k} {v}" for k, v in sorted(r["allocated_breakdown"].items(),
                                                                                    key=lambda t: -t[1])))
pr()
pr("## C. Training compute, observe() loop only, seed 0")
for p in sorted(glob.glob(os.path.join(ACC, "C_*.json"))):
    r = load(p)
    pr(f"- {r['family']} {r['preset']}: CPU s REX-0 {r['rex0']['cpu_s_observe_loop']:.2f} vs replay "
       f"{r['replay']['cpu_s_observe_loop']:.2f} (ratio {r['cpu_ratio_rex_over_replay']:.2f}); reported train_flops "
       f"ratio {r['reported_flops_ratio_rex_over_replay']:.2f} (REX counts encoder steps only)")
pr()
pr("## D. Validation slice V: rows in a gradient step, and REX-0 with V really held out")
for fam in ("E-B4_calib", "E-B8_h1000"):
    rows = {v: [load(os.path.join(ACC, f"D_{fam}_{v}_s{s}.json")) for s in (0, 1, 2)]
            for v in ("as_specified", "v_held_out")}
    for v, L in rows.items():
        pr(f"- {fam} {v}: V rows trained {[r['v_rows_in_a_gradient_step'] for r in L]} of "
           f"{[r['v_rows_seen'] for r in L]}; commits {[r['commits'] for r in L]}; final "
           f"{[round(r['summary']['final_mean'], 4) for r in L]}")
    d = [b["summary"]["final_mean"] - a["summary"]["final_mean"] for a, b in zip(rows["as_specified"],
                                                                                  rows["v_held_out"])]
    pr(f"  - final(held out) - final(as specified): {ci(d)}")
open(os.path.join(HERE, "ADV-FAIR_on_REX_accounting.out"), "w").write("\n".join(lines) + "\n")
