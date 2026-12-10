"""Is the near-1 TV between nearby rotation tasks a nearest-neighbour resampling fingerprint? Witness on
2x2-average-pooled (14x14) images and on 3x3 box-blurred images, same protocol as tv_check.rotpair."""
import os, sys, json, time
sys.path.insert(0, "/workspace/agentrs-wt-clr/research/continual_learning/dni/teams/H")
import hlab as H
import numpy as np, torch
from dni.lab.streams import _rotate
d = H.mnist(); rng = np.random.default_rng(1)
idx = rng.permutation(len(d["y_train"])); fp_i, fq_i = idx[:15000], idx[15000:30000]
def pool(x):  # (n,784) uint8 -> (n,196) float in [0,1]
    t = torch.as_tensor(x.reshape(-1, 1, 28, 28).astype(np.float32) / 255)
    return torch.nn.functional.avg_pool2d(t, 2).reshape(len(x), -1)
def blur(x):
    t = torch.as_tensor(x.reshape(-1, 1, 28, 28).astype(np.float32) / 255)
    return torch.nn.functional.avg_pool2d(t, 3, stride=1, padding=1).reshape(len(x), -1)
def eqfrac(x):  # fraction of horizontally adjacent nonzero pixel pairs that are exactly equal (NN duplication)
    im = x.reshape(-1, 28, 28).astype(int); a, b = im[:, :, :-1], im[:, :, 1:]
    nz = (a > 0) & (b > 0); return float(((a == b) & nz).sum() / nz.sum())
rows = []
print("eqfrac unrotated", round(eqfrac(d["x_val"]), 4), "rot 7deg", round(eqfrac(_rotate(d["x_val"], 7.0)), 4), "rot 45", round(eqfrac(_rotate(d["x_val"], 45.0)), 4))
for prep_name, prep in (("avgpool2", pool), ("blur3", blur)):
    for dth in (0, 5, 10, 20, 45, 90, 180):
        th1 = float(rng.uniform(0, 360)); th2 = th1 + dth
        xp = prep(_rotate(d["x_train"][fp_i], th1)); xq = prep(_rotate(d["x_train"][fq_i], th2))
        m = H.train_witness(H.MLP(xp.shape[1]), xp, xq, epochs=4, seed=dth)
        s = H.roc_summary(H.scores(m, prep(_rotate(d["x_val"], th1))), H.scores(m, prep(_rotate(d["x_val"], th2))))
        rows.append({"prep": prep_name, "dtheta": dth, "theta1": th1, **s})
        print(prep_name, dth, round(s["tv_hat"], 3), round(s["tv_lcb"], 3), round(s["auc"], 3), round(s["np_power"]["0.01"], 3), flush=True)
json.dump(rows, open("/workspace/agentrs-wt-clr/research/continual_learning/dni/teams/H/runs/t1_rotpair_smoothed.json", "w"), indent=1)
