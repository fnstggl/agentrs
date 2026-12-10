"""META-TEST: every method on held-out stream families (dev seeds 0..S-1; never the official test sets).
Hyperparameters of hand rules: tuned on the meta-training family (runs/tune_metatrain_perm5_h50.json) unless an
oracle tuning file for the test family is given. LCO phi: from runs/meta_<TAG>.json (best meta-validation phi).
Usage: python run_test.py META_TAG OUT_TAG FAMILIES(comma) NSEEDS [hidden=100] [mode: main | oracle]
mode "oracle": only ft / ewc / si / er_eqbytes, with hyperparameters re-tuned on the test family itself
(runs/tune_oracle_<fam>_h<hidden>.json, dev seeds 500-501), stored as <method>_oracle.
mode "phi:<meta_tag>:<best|final>:<name>": only one LCO arm with that phi, stored as <name>."""
import json, sys, time
import numpy as np
import blab
from dni.lab.scorecard import scorecard

meta_tag, out_tag = sys.argv[1], sys.argv[2]
fams = sys.argv[3].split(",")
nseeds = int(sys.argv[4])
hidden = int(sys.argv[5]) if len(sys.argv) > 5 else 100
mode = sys.argv[6] if len(sys.argv) > 6 else "main"
tune = json.load(open("runs/tune_metatrain_perm5_h50.json"))["best"]
meta = json.load(open(f"runs/meta_{meta_tag}.json"))
phi = np.array(meta["best_phi"])
phi0 = np.array(meta["hist"][0]["phi"])
out_p = f"runs/test_{out_tag}.json"
try:
    out = json.load(open(out_p))
except FileNotFoundError:
    out = {"meta_tag": meta_tag, "hidden": hidden, "results": {}}
for fam in fams:
    b, d, n = blab.FAMILIES[fam]
    P = d * hidden + hidden + hidden * n + n
    eq = blab.equal_bytes_items(P, 3, d)
    methods = [
        ("ft", "ft", tune["ft"]["hp"], None, None, 0),
        ("l2", "l2", tune["l2"]["hp"], None, None, 0),
        ("ewc", "ewc", tune["ewc"]["hp"], None, None, 0),
        ("si", "si", tune["si"]["hp"], None, None, 0),
        ("er_eqbytes", "er", tune["er607"]["hp"], None, None, eq),
        ("er100", "er", tune["er100"]["hp"], None, None, 100),
        ("lco_init", "lco", {}, phi0, None, 0),
        ("lco", "lco", {}, phi, None, 0),
        ("lco_noomega_nopull", "lco", {}, phi, {"omega", "pull"}, 0),
    ]
    if mode.startswith("phi:"):
        _, mt, which, nm = mode.split(":")
        mj = json.load(open(f"runs/meta_{mt}.json"))
        methods = [(nm, "lco", {}, np.array(mj[f"{which}_phi"]), None, 0)]
    if mode == "oracle":
        ob = json.load(open(f"runs/tune_oracle_{fam}_h{hidden}.json"))["best"]
        methods = [("ft_oracle", "ft", ob["ft"]["hp"], None, None, 0), ("ewc_oracle", "ewc", ob["ewc"]["hp"], None, None, 0),
                   ("si_oracle", "si", ob["si"]["hp"], None, None, 0),
                   ("er_eqbytes_oracle", "er", ob[f"er{eq}"]["hp"], None, None, eq)]
    res = out["results"].setdefault(fam, {})
    for s in range(nseeds):
        tasks = b(s)
        t0 = time.process_time()
        fr = blab.fresh_scores(tasks, d, n, tune["ft"]["hp"]["lr"], seed=s, hidden=hidden)
        res.setdefault("fresh", {})[str(s)] = {"per_task": fr, "cpu_s": time.process_time() - t0}
        for name, m, hp, ph, abl, buf in methods:
            t0 = time.process_time()
            r = blab.run_stream(tasks, d, n, m, hp, phi=ph, seed=s, hidden=hidden, buf_items=buf, ablate=abl)
            A = r["A"]
            card = scorecard(A, list(range(len(A))), fresh=fr, total_params=r["n_params"],
                             active_params=r["n_params"],
                             state_bytes_beyond_adam=4 * r["state_floats_per_param"] * r["n_params"],
                             replay_items=buf)
            res.setdefault(name, {})[str(s)] = {"A": A.tolist(), "card": card, "anytime": blab.anytime_acc(A),
                                                "hp": hp, "cpu_s": time.process_time() - t0}
            c = card
            print(f"{fam} s{s} {name:20s} final {c['retention']['final_avg']:.3f} forg "
                  f"{c['retention']['avg_forgetting'] if c['retention']['avg_forgetting'] is not None else float('nan'):.3f} "
                  f"acq {c['learning']['acquisition']:.3f} plast {c['learning']['plasticity']:.3f} "
                  f"late {c['learning']['late_plasticity']:.3f} cpu {time.process_time() - t0:.1f}", flush=True)
        json.dump(out, open(out_p, "w"))
