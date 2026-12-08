"""REPRO-2 item 8: independent implementations (written from results/baselines_sanity/REPORT.md section 5 only; no
import of clr.neural*, clr.analytic, clr.core.run_stream or clr.metrics) of the two learners that top the builder's
tables without oracle task ids or storing all data:
  ind-analytic : ridge regression on 1024 fixed random ReLU features (lam = 1; one-hot targets for classification);
                 exact sufficient statistics (A = sum phi phi^T, B = sum phi y^T), solved after every task
  ind-replay   : MLP (128,128) ReLU, Adam lr 3e-3, batch 16, 5 epochs per task, reservoir buffer of 200 (cls) / 500
                 (comp) samples (standard ER: the incoming batch is inserted after each update, every presentation
                 counts); every step trains on the current batch plus an equally large batch from the buffer
The STREAMS are the benchmark's generators (clr.streams.gaussian_class_incremental(n_tasks=20) and
split_heldout(compositional_nonlinear(n_tasks=50))) because they define the task; evaluation is computed here:
R[t, i] after every task; final = mean_i R[T-1, i]; forgetting_i = max_{k>=i} R[k, i] - R[T-1, i] over i < T-1;
held-out = mean score on the 20 held-out tasks after the stream.  Scores: accuracy (cls), pooled R^2 floored at -1
(comp; the builder's reported definition).
Usage: python indep_baselines.py <cls|comp|comp_nodesc> <ind-analytic|ind-replay> <seed> <out.json>
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "src"))
import torch  # noqa: E402

torch.set_num_threads(1)
from clr import streams  # noqa: E402


def score(kind, pred, y):
    if kind == "classification":
        return float((pred == y).mean())
    y = y.reshape(len(y), -1); pred = pred.reshape(len(pred), -1)
    return max(-1.0, float(1 - ((pred - y) ** 2).mean() / max(((y - y.mean(0)) ** 2).mean(), 1e-12)))


class IndAnalytic:
    def __init__(self, din, dout, kind, seed, width=1024, lam=1.0):
        g = np.random.default_rng(1234567 + seed)
        self.W = g.standard_normal((din, width)) / np.sqrt(din)
        self.b = g.standard_normal(width) * 0.5
        self.kind, self.dout, self.lam = kind, dout, lam
        self.A = np.zeros((width, width)); self.B = np.zeros((width, dout)); self.sol = None

    def phi(self, x):
        return np.maximum(0.0, x @ self.W + self.b)

    def learn_task(self, x, y):
        P = self.phi(x)
        T = np.eye(self.dout)[y] if self.kind == "classification" else y.reshape(len(y), -1)
        self.A += P.T @ P; self.B += P.T @ T
        self.sol = np.linalg.solve(self.A + self.lam * np.eye(len(self.A)), self.B)

    def predict(self, x):
        o = self.phi(x) @ self.sol
        return o.argmax(1) if self.kind == "classification" else o


class IndReplay:
    def __init__(self, din, dout, kind, seed, budget, lr=3e-3, batch=16, epochs=5):
        torch.manual_seed(7654321 + seed)
        self.g = np.random.default_rng(7654321 + seed)
        self.net = torch.nn.Sequential(torch.nn.Linear(din, 128), torch.nn.ReLU(), torch.nn.Linear(128, 128),
                                       torch.nn.ReLU(), torch.nn.Linear(128, dout))
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.kind, self.budget, self.batch, self.epochs = kind, budget, batch, epochs
        self.bx, self.by, self.seen = [], [], 0

    def _loss(self, x, y):
        out = self.net(torch.as_tensor(x, dtype=torch.float32))
        if self.kind == "classification":
            return torch.nn.functional.cross_entropy(out, torch.as_tensor(y, dtype=torch.long))
        return ((out - torch.as_tensor(y.reshape(len(y), -1), dtype=torch.float32)) ** 2).mean()

    def learn_task(self, x, y):
        n = len(x)
        for _ in range(self.epochs):
            perm = self.g.permutation(n)
            for s in range(0, n, self.batch):
                idx = perm[s:s + self.batch]
                xb, yb = x[idx], y[idx]
                if self.bx:
                    r = self.g.integers(0, len(self.bx), len(idx))
                    xb = np.concatenate([xb, np.stack([self.bx[i] for i in r])])
                    yb = np.concatenate([yb, np.stack([self.by[i] for i in r])])
                self.opt.zero_grad(); self._loss(xb, yb).backward(); self.opt.step()
                for i in idx:                               # standard ER: reservoir insert after each update
                    self.seen += 1
                    if len(self.bx) < self.budget:
                        self.bx.append(x[i]); self.by.append(y[i])
                    else:
                        j = int(self.g.integers(0, self.seen))
                        if j < self.budget:
                            self.bx[j], self.by[j] = x[i], y[i]

    def predict(self, x):
        with torch.no_grad():
            o = self.net(torch.as_tensor(x, dtype=torch.float32)).numpy()
        return o.argmax(1) if self.kind == "classification" else o


def main():
    sname, lname, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    t0 = time.time()
    if sname == "cls":
        st, held = streams.gaussian_class_incremental(n_tasks=20, seed=seed), []
    else:
        st, held = streams.split_heldout(streams.compositional_nonlinear(n_tasks=50, seed=seed,
                                                                         descriptor=(sname == "comp")))
    kind = st.kind
    if lname == "ind-analytic":
        L = IndAnalytic(st.in_dim, st.out_dim, kind, seed)
    else:
        L = IndReplay(st.in_dim, st.out_dim, kind, seed, budget=200 if sname == "cls" else 500)
    T = len(st.tasks)
    R = np.full((T, T), np.nan)
    for t, task in enumerate(st.tasks):
        L.learn_task(task.x_train, task.y_train)
        for i in range(t + 1):
            R[t, i] = score(kind, L.predict(st.tasks[i].x_test), st.tasks[i].y_test)
    fin = R[-1]
    best = np.nanmax(R, axis=0)
    res = dict(stream=sname, learner=lname, seed=seed, R=R.tolist(), final=float(fin.mean()), min_task=float(fin.min()),
               just_trained=float(np.mean(np.diag(R))), forgetting_mean=float((best - fin)[:T - 1].mean()),
               forgetting_max=float((best - fin)[:T - 1].max()),
               heldout=float(np.mean([score(kind, L.predict(h.x_test), h.y_test) for h in held])) if held else None,
               wall_s=time.time() - t0)
    with open(out + ".tmp", "w") as f:
        json.dump(res, f)
    os.replace(out + ".tmp", out)
    print(json.dumps({k: v for k, v in res.items() if k != "R"}))


if __name__ == "__main__":
    main()
