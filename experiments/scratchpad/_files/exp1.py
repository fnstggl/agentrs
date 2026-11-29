import sys, time, json
sys.path.insert(0, "cam_live/src")
import torch
from cam_live.reward.diagnose import ExperimentConfig, run_learner
ec = ExperimentConfig(n_lifetimes=int(sys.argv[2]) if len(sys.argv) > 2 else 12)
for kind in sys.argv[1].split(","):
    t = time.time()
    r = run_learner(kind, 0, ec, profile=True)
    n = ec.n_lifetimes
    print(kind, "sec", round(time.time()-t, 1), "ach first/last third", sum(r["achieved"][:n//3])/(n//3), sum(r["achieved"][-(n//3):])/(n//3),
          "meta", r["n_meta_applied"], r["n_meta_skipped"], "pol upd", r["policy_updates"], "dtheta", round(r["theta_change_norm"], 3))
    print("  freq last", {k: round(v, 2) for k, v in r["action_frequency_last_quarter"].items()})
    if r["meta_updates"]: print("  meta0", r["meta_updates"][0], "\n  metaN", r["meta_updates"][-1])
    if "reward_profile" in r: print("  profile", {k: round(v["relative"], 2) for k, v in r["reward_profile"].items()})
    print("  ledger", r["ledger"], "mix end", r["mix"][-1])
