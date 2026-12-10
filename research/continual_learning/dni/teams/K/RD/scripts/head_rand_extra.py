"""Team K critic: extras on random features. (1) lambda sensitivity of the exact head (lam multipliers), (2) iff-rand
with ALL family scales fixed on task-0 data (= truly pre-declared at t=0, Thm 7.5), (3) superclass overlap of the
held-out classes. usage: head_rand_extra.py FEATDIR"""
import sys, time
RD = "/workspace/agentrs-wt-clr/research/continual_learning/dni/teams/RD"
sys.path.insert(0, RD)
import numpy as np
from rdlib import Stats, solve, predict
from dni.lab.streams import split_cifar100, _data
t0 = time.process_time()
d = sys.argv[1]
tasks = split_cifar100(0, n_tasks=10)
tr = tasks[:8]
def run(Ztr, Zva, mult):
    st = Stats(Ztr[0].shape[1])
    for t in range(8):
        st.add(Ztr[t], tr[t]["y_train"])
    classes = sorted(sum((tt["classes"] for tt in tr), []))
    W = solve(st, mult * st.n / 1000.0, classes)
    return float(np.mean([(predict(W, Zva[k], classes) == tr[k]["y_val"]).mean() for k in range(8)]))
mono_tr = [np.load(f"{d}/mono_tr{t}.npy") for t in range(8)]; mono_va = [np.load(f"{d}/mono_va{t}.npy") for t in range(8)]
print("mono-rand final vs lam mult:", {m: round(run(mono_tr, mono_va, m), 4) for m in (0.1, 1.0, 10.0)}, flush=True)
fam_tr = [[np.load(f"{d}/iff{j}_tr{t}.npy") for t in range(8)] for j in range(8)]
fam_va = [[np.load(f"{d}/iff{j}_va{t}.npy") for t in range(8)] for j in range(8)]
cat = lambda F, t: np.concatenate([F[j][t] for j in range(8)], 1)
itr = [cat(fam_tr, t) for t in range(8)]; iva = [cat(fam_va, t) for t in range(8)]
print("iff-rand exact (birth scales) final vs lam mult:", {m: round(run(itr, iva, m), 4) for m in (0.1, 1.0, 10.0)}, flush=True)
# re-scale every family to RMS 1 on TASK-0 train data (pre-declared at t = 0)
sc = [float(np.sqrt((fam_tr[j][0] ** 2).mean())) for j in range(8)]
itr0 = [np.concatenate([fam_tr[j][t] / sc[j] for j in range(8)], 1) for t in range(8)]
iva0 = [np.concatenate([fam_va[j][t] / sc[j] for j in range(8)], 1) for t in range(8)]
print("iff-rand exact, scales fixed on task 0 (pre-declared):", round(run(itr0, iva0, 1.0), 4), "scales", np.round(sc, 3), flush=True)
D = _data("cifar100")
fine2coarse = {}
for f, c in zip(D["y_train"], D["coarse_train"]):
    fine2coarse[int(f)] = int(c)
trained = {fine2coarse[c] for t in tr for c in t["classes"]}
held = [c for t in tasks[8:] for c in t["classes"]]
print("held-out classes whose superclass also has a TRAINED class:", sum(fine2coarse[c] in trained for c in held), "/", len(held))
print("cpu", time.process_time() - t0)
