"""Append Team H's discovery-mode records to dni/lab/LOG.jsonl (one line per check), from the JSON run files.
Run once from the research root:  /workspace/venvs/clr/bin/python dni/teams/H/rec.py"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.dirname(ROOT))
sys.path.insert(0, ROOT.rsplit("/dni", 1)[0])
from dni.lab.record import record  # noqa: E402
import numpy as np  # noqa: E402

R = lambda f: json.load(open(os.path.join(HERE, "runs", f)))
ids = {}

g = R("t1_gauss.json")
rp = R("t1_rotpair.json")["rows"]
aa = R("t1_rotpair_antialiased.json")
ids["t1_exact_and_rot"] = record(
    "H", "H-T1 (Prop. 3 clean)", "T1 checks: Gaussian exact + TV of mnist_shift rotation pairs (NN vs anti-aliased)",
    {"script": "dni/teams/H/tv_check.py gauss|rotpair; scratch/rot_artifact.py; scratch/rot_smooth.py",
     "witness": "MLP 784-256-256-1, 15k vs 15k MNIST-train, eval MNIST-val 5k vs 5k"},
    {"gauss_all_bounds_hold": all(r["bound_ok"] for r in g["rows"]),
     "certified_avg_forgetting_bound_b50": g["schedules"]["J50_b50"],
     "nn_rotation_tv_lcb": {r["dtheta"]: round(r["tv_lcb"], 3) for r in rp},
     "antialiased_rotation_tv_lcb": {r["dtheta"]: round(r["tv_lcb"], 3) for r in aa},
     "antialiased_np_power_at_0.01": {r["dtheta"]: round(r["np_power"]["0.01"], 3) for r in aa}},
    "keep", "bound verified where TV is exact; lab's NN-rotated tasks are separable from resampling artifacts "
            "(TV>=0.95 at 5 deg vs 0.41 anti-aliased)", split="dev", seeds=[0, 1], cpu_s=110,
    artifacts=["dni/teams/H/runs/t1_gauss.json", "dni/teams/H/runs/t1_rotpair.json",
               "dni/teams/H/runs/t1_rotpair_antialiased.json", "dni/teams/H/runs/t1_rotpair_smoothed.json"])

m = [r for r in R("t1_mix50.json")["rows"] if r["kind"] == "rot" and r["birth"] > 1]
eps = lambda x: [k for k in x["witness_certified"] if abs(float(k) - x["replica_eps_certified"]) < 1e-5][0]
ids["t1_mix50"] = record(
    "H", "H-T1 / H-A1", "T1: certified-gate open fraction on mix-50 seed 0 rotation births: Team A vs information witness",
    {"script": "dni/teams/H/tv_check.py mix50", "stream": "mnist_shift(0, 50, 'mix')", "births": len(m)},
    {"teamA_fully_open_mean": float(np.mean([x["teamA_frac_fit_gate_fully_open"] for x in m])),
     "replica_fully_open_mean": float(np.mean([x["replica_fully_open_fit"] for x in m])),
     "witness_open_at_teamA_level_mean": float(np.mean([x["witness_certified"][eps(x)]["open_new_heldout"] for x in m])),
     "witness_open_at_0.01_mean": float(np.mean([x["witness_certified"]["0.01000"]["open_new_heldout"] for x in m])),
     "witness_tv_lcb_mean": float(np.mean([x["witness"]["tv_lcb"] for x in m]))},
    "keep", "information permits ~0.84 open at Team A's own certified level vs 0.15 realised: >=80% of the lockout is "
            "the discriminator / buffer, not Prop. 3", split="dev", seeds=[0], cpu_s=130,
    artifacts=["dni/teams/H/runs/t1_mix50.json"])

c = R("t1_cifar.json")["rows"]
ids["t1_cifar"] = record(
    "H", "H-T1 / F-A-4", "T1: certifiable new-class fraction on split CIFAR-100 seed 0 (pixel vs CLIP witnesses)",
    {"script": "dni/teams/H/tv_check.py cifar", "pairs": [[x["old_tasks"][-1], x["new_task"]] for x in c]},
    {f"{x['old_tasks'][-1]}->{x['new_task']}": {k: {"tv_lcb": round(v["roc"]["tv_lcb"], 3),
                                                     "open@0.01": round(v["certified"]["0.01"]["open_new"], 3),
                                                     "open@0.02": round(v["certified"]["0.02"]["open_new"], 3)}
                                                 for k, v in x.items() if isinstance(v, dict)} for x in c},
    "keep", "from-scratch pixel gates certify 0.03-0.25 at 0.01; CLIP with the same 50-image buffer 0.26-0.87: the "
            "class-IL lockout is representational, not information-theoretic", split="validation", seeds=[0], cpu_s=195,
    artifacts=["dni/teams/H/runs/t1_cifar.json"])

s = R("t2_synth.json"); rb = R("t2_rebind.json"); c64 = R("t2_crl_K64.json"); c128 = R("t2_crl_K128.json")
ids["t2"] = record(
    "H", "H-T2 / H-I2-3", "T2: cascade bound, injective-chain tightness, re-binding hazards, CRL learner check",
    {"script": "dni/teams/H/cascade_check.py synth|rebind|crl 64|crl 128"},
    {"dag_bound_violations": sum(r["violations"] for r in s["dag"]),
     "chain_max_violation": max(r["max_violation"] for r in s["chain"]),
     "shift_bound_max_violation": max(r["max_violation"] for r in s["shift"]),
     "inversion_child_err_after_naive_rebind": rb["inversion"]["child_err_after_naive_rebind"],
     "random_worlds_naive_rebind": rb["random_worlds_summary"],
     "crl_K64_violations": c64["violations"], "crl_K128_violations": c128["violations"],
     "crl_K64_commit_vs_parent_err": c64["commit_vs_parent_err"],
     "crl_K128_commit_vs_parent_err": c128["commit_vs_parent_err"]},
    "keep", "bound never violated (incl. CRL heads); committed CRL heads inherit no error: the cascade appears as "
            "non-commitment; naive re-binding harms 10% of dependents at K=12", split="synthetic-dev", seeds=list(range(10)),
    cpu_s=25, artifacts=["dni/teams/H/runs/t2_synth.json", "dni/teams/H/runs/t2_rebind.json",
                         "dni/teams/H/runs/t2_crl_K64.json", "dni/teams/H/runs/t2_crl_K128.json"])

t3 = R("t3_growth.json")
for arm in ("P", "G0", "GL", "LL", "LA", "V_sel", "V_oracle"):
    card = t3["cards"][arm]
    ids[f"t3_{arm}"] = record(
        "H", "H-T3", f"T3 growth+exact statistics, arm {arm} (CLIP split CIFAR-100 10x10 class-IL)",
        {"script": "dni/teams/H/growth_check.py", "arm": arm, "block_width": 256, "lambda": "1e-3 n",
         "features": "frozen CLIP ViT-B/32 (train split), eval on validation split"},
        card, "keep" if arm in ("P", "LA", "V_sel", "V_oracle") else "discard",
        {"P": "pre-declared random bank: exact (1e-10), the archive-free reference",
         "G0": "zero-padding grown blocks collapses (0.149): Thm 7.1/7.2 at scale",
         "GL": "linN transport of grown random blocks: -0.15 vs pre-declared (trilemma cost)",
         "LL": "linN transport of LEARNED blocks: -0.18; learning does not pay for missing statistics",
         "LA": "learned blocks + latent archive: exact (2e-11), only +0.004 over random pre-declared",
         "V_sel": "versioned readouts selected by P: zero version forgetting; end-to-end = selector",
         "V_oracle": "versioned readouts with oracle task id: 0.956, plasticity 1.00 (selection loss 0.176)"}[arm],
        split="validation", seeds=[0], cpu_s=t3["sec"] / 7, artifacts=["dni/teams/H/runs/t3_growth.json"],
        notes=json.dumps(t3["checks"]))

rf = R("rd_fix_check.json")
ids["rd_fix"] = record(
    "H", "H-B2 (RD theory corrections)", "corrected RD-1/RD-2/RD-4 statements: numerical checks",
    {"script": "dni/teams/H/rd_fix_check.py"},
    {"RD1a_real_target_kernel_on_{0,1,sqrt2}": rf["RD1a_real_targets"]["sum_phi_delta"],
     "RD2b_pinv_matches": rf["RD2b"]["pinv_MtM_matches"], "RD2b_literal_matches": rf["RD2b"]["literal_MMt^-1_matches"],
     "RD2c": rf["RD2c_M_dependence_of_predictor"], "RD4_cs_bound": rf["RD4_cs_bound"], "RD4_KT4": rf["RD4_KT4_toy"]},
    "keep", "corrections verified; new state-computable bound on the unidentified backward-transfer evidence is tight",
    split="synthetic-dev", seeds=[0], cpu_s=3, artifacts=["dni/teams/H/runs/rd_fix_check.json"])
print(json.dumps(ids, indent=1))
json.dump(ids, open(os.path.join(HERE, "runs", "record_ids.json"), "w"), indent=1)
