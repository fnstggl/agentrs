"""Append K-D's runs to dni/lab/LOG.jsonl through dni/lab/record.py (team "K", hypothesis "H-C1").

  PYTHONPATH=src:. /workspace/venvs/clr/bin/python -m dni.teams.K.D.record_k <which>
which: table_egl | newfirst | icm_matched | icm_privileged
Every number recorded is read from the run JSON named in `artifacts`.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from dni.lab.record import record

HERE = os.path.dirname(os.path.abspath(__file__))
REL = "dni/teams/K/D/"
G = ["d1", "d2", "d3", "late", "h2", "h3", "hmacro", "hlate", "hprim", "h4macro"]
HELD = ["h2", "h3", "hmacro", "hlate", "hprim", "h4macro"]
BENCH = "T2-TAPE v1"


def card_from(gm_by_seed, extra=None):
    seeds = sorted(gm_by_seed)
    mean = {g: float(np.mean([gm_by_seed[s][g] for s in seeds])) for g in G if g in gm_by_seed[seeds[0]]}
    mn = {g: float(np.min([gm_by_seed[s][g] for s in seeds])) for g in G if g in gm_by_seed[seeds[0]]}
    c = {"intelligence": {"heldout_by_group_seedmean": {g: mean[g] for g in HELD if g in mean},
                          "heldout_by_group_seedmin": {g: mn[g] for g in HELD if g in mn}},
         "retention": {"final_by_group_seedmean": {g: mean[g] for g in G[:4] if g in mean}}}
    if extra:
        c.update(extra)
    return c


def main(which):
    if which == "table_egl":
        d = json.load(open(os.path.join(HERE, "runs", "kshot_calib.json")))
        for arm in ("table_egl", "egl"):
            gm = {s: d[s][arm]["group_means"] for s in d}
            ks = {k: {g: float(np.mean([d[s][arm]["kshot"][k][g] for s in d])) for g in HELD} for k in ("1", "2", "4", "8")}
            cpu = float(sum(d[s][arm]["cpu_s"] for s in d))
            card = card_from(gm, {"architecture": {"modules_aligned_mean": float(np.mean(
                [d[s][arm]["align"]["matched_distinct"] for s in d])), "neural_params": 0 if arm == "table_egl" else 28464},
                "heldout_vs_k_seedmean": ks})
            rid = record(team="K", hypothesis="H-C1",
                         name=f"K-D critic: T2-TAPE calib {'TableEGL (no network, counting tables)' if arm == 'table_egl' else 'EGL rerun (D code, unmodified)'} + held-out vs k",
                         config={"arm": arm, "preset": "calib", "condition": "no-layout", "retrieval": False,
                                 "benchmark": BENCH, "script": REL + "kshot.py", "author": "K-D",
                                 "learner_code": REL + "table_egl.py" if arm == "table_egl" else "dni/teams/D/learner/egl.py"},
                         card=card, decision="keep",
                         reason=("simplest-explanation baseline: a no-gradient lookup-table EGL reproduces EGL on every "
                                 "held-out group; held-out score is flat from k=1" if arm == "table_egl" else
                                 "independent rerun reproduces D's headline (h3 0.975 vs 0.977); held-out flat from k=1"),
                         split="dev", seeds=[int(s) for s in d], cpu_s=cpu, artifacts=[REL + "runs/kshot_calib.json"],
                         notes="same-family critic; evaluation type dev_stream / synthetic_proxy")
            print(arm, rid)
    elif which == "newfirst":
        d = json.load(open(os.path.join(HERE, "runs", "newfirst.json")))
        for arm in d:
            gm = {s: d[arm][s]["group_means"] for s in d[arm]}
            cpu = float(sum(d[arm][s]["cpu_s"] for s in d[arm]))
            extra = None
            if arm != "oracle_nmn":
                extra = {"architecture": {"modules_aligned_mean": float(np.mean(
                    [d[arm][s]["align"]["matched_distinct"] for s in d[arm]]))}}
            rid = record(team="K", hypothesis="H-C1",
                         name=f"K-D critic: T2-TAPE newfirst (unknown primitives only FIRST in trained programs) {arm}",
                         config={"arm": arm, "preset": "newfirst (K-D variant of calib)",
                                 "condition": "ORACLE-LAYOUT" if arm == "oracle_nmn" else "no-layout", "retrieval": False,
                                 "benchmark": BENCH + " / K-D newfirst", "script": REL + "run_newfirst.py",
                                 "generator": REL + "t2_newfirst.py", "author": "K-D"},
                         card=card_from(gm, extra), decision="keep",
                         reason="curriculum stress test: with unknowns only in first position EGL, TableEGL and even "
                                "ORACLE-LAYOUT NMN find only the 4 shown primitives; held-out h3 ~0.17, hprim ~0",
                         split="dev", seeds=[int(s) for s in d[arm]], cpu_s=cpu, artifacts=[REL + "runs/newfirst.json"],
                         notes="same-family critic; generator change only in program positions (see t2_newfirst.py)")
            print(arm, rid)
    elif which.startswith("icm_"):
        tag = sys.argv[2] if len(sys.argv) > 2 else ""
        fn = f"{which}_calib{tag}.json"
        d = json.load(open(os.path.join(HERE, "runs", fn)))
        ps = d["per_seed"]
        gm = {s: ps[s]["group_means"] for s in ps}
        ttt = {g: float(np.mean([ps[s]["heldout_ttt"][g] for s in ps])) for g in HELD} if all(
            ps[s]["heldout_ttt"] for s in ps) else None
        st = ps[sorted(ps)[0]]["stats"]
        cpu = float(sum(ps[s]["cpu_s"] + ps[s]["cpu_ttt_s"] for s in ps))
        priv = which == "icm_privileged"
        card = card_from(gm, {"heldout_with_ttt_seedmean": ttt,
                              "architecture": {"total_params": st["total_params"], "active_params": st["active_params"],
                                               "train_steps": st["train_steps"]}})
        rid = record(team="K", hypothesis="H-C1",
                     name=("K-D neural control: in-context meta-learned tape transformer (ICM), "
                           + ("PRIVILEGED data (true tables, all non-held-out programs) diagnostic" if priv
                              else "matched data (stream only)") + (f" {tag}" if tag else "")),
                     config={"arm": which, "preset": "calib", "args": d["args"],
                             "condition": "PRIVILEGED-DATA (oracle tables)" if priv else "no-layout",
                             "retrieval": "in-context (support = k adaptation tapes)", "benchmark": BENCH,
                             "script": REL + "run_icm.py", "learner_code": REL + "icm.py", "author": "K-D"},
                     card=card, decision=sys.argv[3] if len(sys.argv) > 3 else ("keep" if priv else "discard"),
                     reason=sys.argv[4] if len(sys.argv) > 4 else "see CRITIQUE.md §5",
                     split="dev", seeds=[int(s) for s in ps], cpu_s=cpu, artifacts=[REL + "runs/" + fn],
                     notes="same-family critic; held-out = never-trained programs, support = 8 adaptation tapes; "
                           "+TTT = leave-one-out fine-tune on the same 8 tapes")
        print(which, rid)


if __name__ == "__main__":
    main(sys.argv[1])
