"""Team K critic: reproduce the RANDOM-feature arms of RD's run_e1.py (mono-rand, iff-rand) for seed 0, feature
extraction only, in chunks of <= 2 CPU-min. Same seeding/scale rules as run_e1.py. Features go to the scratch dir.
usage: feat_rand.py OUTDIR mono TASKS(e.g. 0,1,2,3)   |   feat_rand.py OUTDIR iff FAMS(e.g. 0,1)"""
import os, sys, time
RD = "/workspace/agentrs-wt-clr/research/continual_learning/dni/teams/RD"
sys.path.insert(0, RD)
import numpy as np, torch
from rdlib import Family, feats
from dni.lab.streams import split_cifar100
torch.set_num_threads(1)
out, kind, which = sys.argv[1], sys.argv[2], [int(v) for v in sys.argv[3].split(",")]
t0 = time.process_time()
seed = 0
torch.manual_seed(seed)
tasks = split_cifar100(seed, n_tasks=10)
tr, held = tasks[:8], tasks[8:]
hx_tr = np.concatenate([t["x_train"] for t in held]); hx_va = np.concatenate([t["x_val"] for t in held])
os.makedirs(out, exist_ok=True)
if kind == "mono":
    net = Family(45, 2)                                   # = run_e1 mono init (first torch draws after manual_seed)
    fz = lambda x: net(x)[0]
    z = feats(fz, tr[0]["x_train"][:2000]); net.scale.fill_(float(np.sqrt((z ** 2).mean())))
    for t in which:
        np.save(f"{out}/mono_tr{t}.npy", feats(fz, tr[t]["x_train"])); np.save(f"{out}/mono_va{t}.npy", feats(fz, tr[t]["x_val"]))
        print("mono task", t, time.process_time() - t0, flush=True)
else:
    if 0 in which:                                        # f0 (r=0 probe family) = first draws after manual_seed(0)
        f0 = Family(16, 2); g = lambda x: f0(x)[0]
        z = feats(g, hx_tr[:2000]); f0.scale.fill_(float(np.sqrt((z ** 2).mean())))
        np.save(f"{out}/f0_htr.npy", feats(g, hx_tr)); np.save(f"{out}/f0_hva.npy", feats(g, hx_va))
    for j in which:
        torch.manual_seed(seed * 1000 + j)
        fam = Family(16, 2, n_prev=j, c_prev=16, lateral=False)
        g = lambda x: fam(x)[0]
        z = feats(g, tr[j]["x_train"]); fam.scale.fill_(float(np.sqrt((z ** 2).mean())))   # fixed at birth
        for t in range(8):
            np.save(f"{out}/iff{j}_tr{t}.npy", feats(g, tr[t]["x_train"])); np.save(f"{out}/iff{j}_va{t}.npy", feats(g, tr[t]["x_val"]))
        np.save(f"{out}/iff{j}_htr.npy", feats(g, hx_tr)); np.save(f"{out}/iff{j}_hva.npy", feats(g, hx_va))
        print("iff family", j, time.process_time() - t0, flush=True)
print("cpu", time.process_time() - t0)
