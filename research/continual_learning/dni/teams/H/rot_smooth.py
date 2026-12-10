"""Control: an anti-aliased rotation (4x bilinear upsample, bilinear rotate, 4x4 average-pool back to 28x28) for BOTH
laws. If TV(5 deg) collapses here, the near-1 TV of the lab's mnist_shift rotations is a nearest-neighbour
resampling fingerprint of the stream, not digit geometry."""
import sys, json, math
sys.path.insert(0, "/workspace/agentrs-wt-clr/research/continual_learning/dni/teams/H")
import hlab as H
import numpy as np, torch
import torch.nn.functional as F
d = H.mnist(); rng = np.random.default_rng(1)
idx = rng.permutation(len(d["y_train"])); fp_i, fq_i = idx[:15000], idx[15000:30000]
def srot(x, deg, bs=2000):
    out = []
    th = math.radians(deg); c, s = math.cos(th), math.sin(th)
    A = torch.tensor([[c, -s, 0.0], [s, c, 0.0]]).unsqueeze(0)
    for i in range(0, len(x), bs):
        t = torch.as_tensor(x[i:i+bs].reshape(-1, 1, 28, 28).astype(np.float32) / 255)
        t = F.interpolate(t, scale_factor=4, mode="bilinear", align_corners=False)
        g = F.affine_grid(A.expand(len(t), 2, 3), t.shape, align_corners=False)
        t = F.grid_sample(t, g, mode="bilinear", padding_mode="zeros", align_corners=False)
        out.append(F.avg_pool2d(t, 4).reshape(len(t), -1))
    return torch.cat(out)
rows = []
for dth in (0, 5, 10, 20, 45, 90, 180):
    th1 = float(rng.uniform(0, 360)); th2 = th1 + dth
    xp, xq = srot(d["x_train"][fp_i], th1), srot(d["x_train"][fq_i], th2)
    m = H.train_witness(H.MLP(784), xp, xq, epochs=4, seed=dth)
    s = H.roc_summary(H.scores(m, srot(d["x_val"], th1)), H.scores(m, srot(d["x_val"], th2)))
    rows.append({"prep": "antialiased_rotation", "dtheta": dth, "theta1": th1, **s})
    print(dth, round(s["tv_hat"], 3), round(s["tv_lcb"], 3), round(s["auc"], 3), round(s["np_power"]["0.01"], 3), flush=True)
json.dump(rows, open("/workspace/agentrs-wt-clr/research/continual_learning/dni/teams/H/runs/t1_rotpair_antialiased.json", "w"), indent=1)
