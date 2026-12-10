"""Team K critic: exact cumulative ridge head (RD's Stats/solve/predict, lam = 1.0 * n / 1000) over RANDOM frozen
features saved by feat_rand.py. Archive-free and exact (dictionary fixed from t=0, THEORY Thm 7.5).
usage: head_rand.py FEATDIR mono | iff"""
import sys, time, json
RD = "/workspace/agentrs-wt-clr/research/continual_learning/dni/teams/RD"
sys.path.insert(0, RD)
import numpy as np
from rdlib import Stats, solve, predict
from dni.lab.streams import split_cifar100
t0 = time.process_time()
d, kind = sys.argv[1], sys.argv[2]
tasks = split_cifar100(0, n_tasks=10)[:8]
def load(split, t):
    if kind == "mono":
        return np.load(f"{d}/mono_{split}{t}.npy")
    return np.concatenate([np.load(f"{d}/iff{j}_{split}{t}.npy") for j in range(8)], 1)
Ztr = [load("tr", t) for t in range(8)]; Zva = [load("va", t) for t in range(8)]
st = Stats(Ztr[0].shape[1]); res = []
for t in range(8):
    st.add(Ztr[t], tasks[t]["y_train"])
    classes = sorted(sum((tt["classes"] for tt in tasks[:t + 1]), []))
    W = solve(st, 1.0 * st.n / 1000.0, classes)
    accs = [float((predict(W, Zva[k], classes) == tasks[k]["y_val"]).mean()) for k in range(t + 1)]
    res.append(accs)
    print(kind, "row", t + 1, "mean", round(float(np.mean(accs)), 4), "old", round(float(np.mean(accs[:-1])), 4) if t else None, flush=True)
print("final per-task", [round(a, 3) for a in res[-1]])
json.dump(res, open(f"{d}/head_{kind}.json", "w"))
print("cpu", time.process_time() - t0)
