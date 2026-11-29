import sys, json, time, torch
sys.path.insert(0, "src")
from cam_live.contracts import OutcomeKind
from cam_live.nn import fast_compare as fc
torch.set_num_threads(8)
kind = OutcomeKind.REAL
F = json.load(open("docs/evidence/A/fast_adaptation.json"))
ref = F["targets"]["gaussian"]["per_seed"][0]["methods"]
for name in ("learned_prior_bayes", "gru", "running_stats"):
    print(name, {k: v["nll"] for k, v in ref[name]["held_out_families"]["per_support_size"].items()})
seed = 0
ge = torch.Generator().manual_seed(777 + seed)
splits = {"in_distribution": fc.sample_tasks(fc.TRAIN_FAMILIES, 600, 32, kind, ge), "held_out_families": fc.sample_tasks(fc.HELDOUT_FAMILIES, 600, 32, kind, ge)}
torch.manual_seed(seed)
m = fc.LearnedPriorBayes(kind, noise_mode="fixed")
t = time.time(); fc.train(m, kind, 2000, 48, 32, seed)
for s, d in splits.items():
    r = fc.evaluate(m, d)
    print("fixed", s, r["mean_nll_k_ge_1"], {k: v["nll"] for k, v in r["per_support_size"].items()})
print(time.time() - t, "noise", float(m.prior.noise()))
