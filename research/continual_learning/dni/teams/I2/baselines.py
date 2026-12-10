"""Baselines for the I2 toy.  All get PERFECT memory of the raw stream unless stated.

  knn_raw        : k-NN (Hamming) on the task's stored raw examples           (retrieval only)
  rf_ridge       : frozen random sign-feature model (4096) + kernel ridge,    (frozen model + memory)
                   lambda by closed-form leave-one-out
  frozen_mlp     : MLP trained jointly on stage-A tasks, then frozen; later tasks get
                   logistic regression or k-NN on frozen features             (frozen model + memory)
  mlp_ft         : shared-trunk multi-head MLP, sequential fine-tuning        (no memory)
  mlp_replay     : same, every step replays the whole stored stream          (perfect memory)
  mlp_fresh      : new MLP per task
  mlp_joint      : offline multi-task training on all data (reference, not continual)
"""
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)


def pm1(X):
    return X.astype(np.float32) * 2 - 1


# ---------------------------------------------------------------- retrieval / frozen
def knn_predict(Xtr, ytr, Xte, k=5):
    A = pm1(Xtr); B = pm1(Xte)
    d = -(B @ A.T)                      # monotone in Hamming distance
    k = min(k, len(ytr))
    nn_idx = np.argpartition(d, k - 1, axis=1)[:, :k]
    votes = ytr[nn_idx].mean(1)
    return (votes > 0.5).astype(np.uint8)


class RandomFeatures:
    def __init__(self, n_in, D=4096, seed=0):
        rng = np.random.default_rng(777 + seed)
        self.W = rng.standard_normal((n_in, D)).astype(np.float32)
        self.b = rng.standard_normal(D).astype(np.float32) * np.sqrt(n_in) * 0.5

    def __call__(self, X):
        return np.sign(pm1(X) @ self.W + self.b) / np.sqrt(self.W.shape[1])


def kernel_ridge_loo(Phi_tr, ytr, Phi_te, lams=(1e-3, 1e-2, 1e-1, 1.0, 10.0)):
    G = Phi_tr @ Phi_tr.T
    t = ytr.astype(np.float64) * 2 - 1
    best = None
    n = len(t)
    for lam in lams:
        Ainv = np.linalg.inv(G + lam * np.eye(n))
        alpha = Ainv @ t
        # LOO residual: alpha_i / Ainv_ii
        loo_pred = t - alpha / np.diag(Ainv)
        err = np.mean(np.sign(loo_pred) != t)
        if best is None or err < best[0]:
            best = (err, alpha)
    alpha = best[1]
    return ((Phi_te @ Phi_tr.T) @ alpha > 0).astype(np.uint8)


def logreg_predict(Ztr, ytr, Zte):
    from sklearn.linear_model import LogisticRegression
    if ytr.min() == ytr.max():
        return np.full(len(Zte), ytr[0], dtype=np.uint8)
    clf = LogisticRegression(C=1.0, max_iter=2000)
    clf.fit(Ztr, ytr)
    return clf.predict(Zte).astype(np.uint8)


# ---------------------------------------------------------------- MLPs
class MultiHeadMLP(nn.Module):
    def __init__(self, n_in, n_tasks, width=256, depth=2):
        super().__init__()
        layers = []
        d = n_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU()]
            d = width
        self.trunk = nn.Sequential(*layers)
        self.W = nn.Parameter(torch.randn(n_tasks, width) * (1.0 / np.sqrt(width)))
        self.b = nn.Parameter(torch.zeros(n_tasks))

    def forward(self, x, t):
        h = self.trunk(x)
        return (h * self.W[t]).sum(1) + self.b[t]

    def all_heads(self, x):
        h = self.trunk(x)
        return h @ self.W.T + self.b


def _train(model, opt, X, y, T, steps, batch, rng):
    lossf = nn.BCEWithLogitsLoss()
    n = len(y)
    for _ in range(steps):
        if batch >= n:
            idx = np.arange(n)
        else:
            idx = rng.integers(0, n, size=batch)
        opt.zero_grad()
        out = model(X[idx], T[idx])
        loss = lossf(out, y[idx])
        loss.backward()
        opt.step()


def run_mlps(world_tasks, data, Xte, n_in, n_tasks, cfg, seed, stageA, only=None):
    """world_tasks: task ids in stream order; data[t]=(X,y). Returns dict name->{'learn':{t:pred}, 'final':{t:pred}}"""
    out = {}
    Xte_t = torch.tensor(pm1(Xte))
    tid = {t: i for i, t in enumerate(world_tasks)}
    steps, lr, wd, width = cfg['steps'], cfg['lr'], cfg['wd'], cfg['width']

    def pred_task(model, t):
        with torch.no_grad():
            T = torch.full((len(Xte),), tid[t], dtype=torch.long)
            return (model(Xte_t, T) > 0).numpy().astype(np.uint8)

    def mk():
        m = MultiHeadMLP(n_in, n_tasks, width=width)
        o = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
        return m, o

    rng = np.random.default_rng(seed)
    # --- fine-tune and replay
    want = (lambda n: only is None or n in only)
    for name in [n for n in ('mlp_ft', 'mlp_replay') if want(n)]:
        torch.manual_seed(seed)
        m, o = mk()
        learn = {}
        allX, allY, allT = [], [], []
        for t in world_tasks:
            X, y = data[t]
            allX.append(pm1(X)); allY.append(y.astype(np.float32)); allT.append(np.full(len(y), tid[t]))
            if name == 'mlp_ft':
                Xa = torch.tensor(pm1(X)); Ya = torch.tensor(y.astype(np.float32))
                Ta = torch.full((len(y),), tid[t], dtype=torch.long)
                _train(m, o, Xa, Ya, Ta, steps, 10 ** 9, rng)
            else:
                Xa = torch.tensor(np.concatenate(allX)); Ya = torch.tensor(np.concatenate(allY))
                Ta = torch.tensor(np.concatenate(allT), dtype=torch.long)
                # half the batch from current task, half uniform over everything stored
                ncur = len(y)
                lossf = nn.BCEWithLogitsLoss()
                N = len(Ya)
                for _ in range(steps):
                    i1 = rng.integers(N - ncur, N, size=min(ncur, cfg['batch'] // 2))
                    i2 = rng.integers(0, N, size=cfg['batch'] // 2)
                    idx = np.concatenate([i1, i2])
                    o.zero_grad()
                    loss = lossf(m(Xa[idx], Ta[idx]), Ya[idx])
                    loss.backward(); o.step()
            learn[t] = pred_task(m, t)
        final = {t: pred_task(m, t) for t in world_tasks}
        out[name] = dict(learn=learn, final=final)

    # --- fresh per task
    learn = {}
    for t in (world_tasks if want('mlp_fresh') else []):
        torch.manual_seed(seed + 1)
        m, o = mk()
        X, y = data[t]
        _train(m, o, torch.tensor(pm1(X)), torch.tensor(y.astype(np.float32)),
               torch.full((len(y),), tid[t], dtype=torch.long), steps, 10 ** 9, rng)
        learn[t] = pred_task(m, t)
    if want('mlp_fresh'):
        out['mlp_fresh'] = dict(learn=learn, final=dict(learn))
    if not want('mlp_joint') and not want('frozen_mlp'):
        return out

    # --- joint offline reference
    if want('mlp_joint'):
        torch.manual_seed(seed + 2)
        m, o = mk()
        Xa = torch.tensor(np.concatenate([pm1(data[t][0]) for t in world_tasks]))
        Ya = torch.tensor(np.concatenate([data[t][1].astype(np.float32) for t in world_tasks]))
        Ta = torch.tensor(np.concatenate([np.full(len(data[t][1]), tid[t]) for t in world_tasks]), dtype=torch.long)
        _train(m, o, Xa, Ya, Ta, steps * len(world_tasks) // 2, cfg['batch'], rng)
        final = {t: pred_task(m, t) for t in world_tasks}
        out['mlp_joint'] = dict(learn=dict(final), final=final)
    if not want('frozen_mlp'):
        return out

    # --- frozen MLP (trained jointly on stage A) + memory readouts
    torch.manual_seed(seed + 3)
    m, o = mk()
    A = world_tasks[:stageA]
    Xa = torch.tensor(np.concatenate([pm1(data[t][0]) for t in A]))
    Ya = torch.tensor(np.concatenate([data[t][1].astype(np.float32) for t in A]))
    Ta = torch.tensor(np.concatenate([np.full(len(data[t][1]), tid[t]) for t in A]), dtype=torch.long)
    _train(m, o, Xa, Ya, Ta, steps * len(A), cfg['batch'], rng)
    with torch.no_grad():
        Zte = m.trunk(Xte_t).numpy()
    lr_pred, knn_pred = {}, {}
    for t in world_tasks:
        X, y = data[t]
        if t in A:
            p = pred_task(m, t)
            lr_pred[t] = p; knn_pred[t] = p
            continue
        with torch.no_grad():
            Ztr = m.trunk(torch.tensor(pm1(X))).numpy()
        lr_pred[t] = logreg_predict(Ztr, y, Zte)
        # cosine kNN in frozen feature space
        a = Ztr / (np.linalg.norm(Ztr, axis=1, keepdims=True) + 1e-8)
        b = Zte / (np.linalg.norm(Zte, axis=1, keepdims=True) + 1e-8)
        s = b @ a.T
        k = 5
        nn_idx = np.argpartition(-s, k - 1, axis=1)[:, :k]
        knn_pred[t] = (y[nn_idx].mean(1) > 0.5).astype(np.uint8)
    out['frozen_mlp_logreg'] = dict(learn=lr_pred, final=lr_pred)
    out['frozen_mlp_knn'] = dict(learn=knn_pred, final=knn_pred)
    return out
