"""Team K critic: RD's held-out probe (rdlib.probe / kshot_probe, same rng sequence as run_e1 iff branch) on random
families: replicates iff-rand s0 probe rows. usage: probe_rand.py FEATDIR R0 R1   (rows R0..R1 inclusive)"""
import sys, time
RD = "/workspace/agentrs-wt-clr/research/continual_learning/dni/teams/RD"
sys.path.insert(0, RD)
import numpy as np
from rdlib import probe, kshot_probe
from dni.lab.streams import split_cifar100
t0 = time.process_time()
d, r0, r1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
held = split_cifar100(0, n_tasks=10)[8:]
hy_tr = np.concatenate([t["y_train"] for t in held]); hy_va = np.concatenate([t["y_val"] for t in held])
rng = np.random.default_rng([0, 99])
H = [np.load(f"{d}/iff{j}_htr.npy") for j in range(8)]; V = [np.load(f"{d}/iff{j}_hva.npy") for j in range(8)]
perm_calls = 1 + 2 * (r0 - 1) if r0 >= 1 else 0          # consume the rng exactly as run_e1 did before row r0
for _ in range(perm_calls):
    rng.permutation(len(hy_tr))
for r in range(r0, r1 + 1):
    if r == 0:
        p, _ = probe(np.load(f"{d}/f0_htr.npy"), hy_tr, np.load(f"{d}/f0_hva.npy"), hy_va, rng); print("row 0 probe", p); continue
    Ftr, Fva = np.concatenate(H[:r], 1), np.concatenate(V[:r], 1)
    p, lam = probe(Ftr, hy_tr, Fva, hy_va, rng)
    p10 = kshot_probe(Ftr, hy_tr, Fva, hy_va, k=10, draws=5, seed=0)
    fp, _ = probe(H[r - 1], hy_tr, V[r - 1], hy_va, rng)
    print(f"row {r} dim {Ftr.shape[1]} probe {p:.3f} (lam {lam}) p10 {p10:.3f} famprobe {fp:.3f}  cpu {time.process_time() - t0:.0f}", flush=True)
