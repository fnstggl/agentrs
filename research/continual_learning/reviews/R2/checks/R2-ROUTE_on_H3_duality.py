"""R2-ROUTE check on H3: Theorem A3 and its 'plasticity-retention duality' consequence (PROPOSAL §2, §4.3, §6 F2).

Claim examined: "a new input whose site inputs lie (nearly) in the protected span can be changed only by a
proportionally large ||Delta||, which disturbs old test inputs with the same residual ... This is the mechanism of
the class-incremental failure in §4.3 (new classes on inputs whose activations lie in the protected span cannot be
learned)."

Part (a), exact algebra at one linear site. Protected span Q (r = 100 of d = 257), new input with residual r_new
(||r_new|| = 0.05 of a unit input), old test input with residual r_old (||r_old|| = 0.3). The minimum-norm
admissible update that changes the new output by t = 1 is dW = t r_new^T / ||r_new||^2; its effect on the old input is
EXACTLY t <r_new, r_old> / ||r_new||^2, while A3 only bounds it by ||dW|| ||r_old|| = t ||r_old|| / ||r_new||.
Cases: r_old orthogonal to r_new / random in the complement / aligned with r_new.

Part (b), H3's own class-incremental stream (clr.streams.gaussian_class_incremental(100, 2, 32), first 40 tasks,
seeds 0-1), head-only model on a FROZEN random ReLU body (256 units + bias = H3's head-input width 257), single
200-way head, protected set = 10 or 2 random distinct training inputs per task (exact span at the head input):
  exact-closed   : the exact minimiser of ||Y - (W + dW) H||^2 + lam ||dW||^2 subject to dW Q = 0 (closed form)
  exact-adam     : projected (committed-displacement) Adam on softmax CE, lr 1e-3, 10 epochs, batch 32 (H3's budget)
  free-closed    : unprotected minimiser on the new task only (fine-tuning analogue)
  joint-ridge    : exact cumulative ridge on all data seen so far (analytic reference, not output-retentive)
If exact-closed learns new classes while keeping old ones, the collapse of exact learners on cig is an optimiser /
step-budget effect, not an impossibility implied by A3.
"""
import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch

torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
from clr import streams as S  # noqa: E402
from clr.analytic import FeatureMap  # noqa: E402


def part_a():
    rng = np.random.default_rng(0)
    d, r = 257, 100
    Q, _ = np.linalg.qr(rng.standard_normal((d, r)))
    P = np.eye(d) - Q @ Q.T
    def comp_unit():
        v = P @ rng.standard_normal(d); return v / np.linalg.norm(v)
    u_new = comp_unit()
    out = {}
    for case in ('orthogonal', 'random', 'aligned'):
        if case == 'aligned':
            u_old = u_new.copy()
        elif case == 'random':
            u_old = comp_unit()
        else:
            u_old = comp_unit(); u_old -= (u_old @ u_new) * u_new; u_old = P @ u_old; u_old /= np.linalg.norm(u_old)
        q_part = Q @ rng.standard_normal(r); q_part *= np.sqrt(1 - 0.05 ** 2) / np.linalg.norm(q_part)
        h_new = q_part + 0.05 * u_new
        q2 = Q @ rng.standard_normal(r); q2 *= np.sqrt(1 - 0.3 ** 2) / np.linalg.norm(q2)
        h_old = q2 + 0.3 * u_old
        rn = P @ h_new; ro = P @ h_old
        dW = rn / (rn @ rn)                       # min-norm admissible update with dW h_new = 1
        out[case] = dict(dW_h_new=float(dW @ h_new), dW_Q_maxabs=float(np.abs(dW @ Q).max()),
                         norm_dW=float(np.linalg.norm(dW)), disturbance_old=float(dW @ h_old),
                         A3_bound=float(np.linalg.norm(dW) * np.linalg.norm(ro)))
    return out


def basis_add(Q, Hp, tol=1e-10):
    for h in Hp:
        v = h - (Q @ (Q.T @ h) if Q.shape[1] else 0)
        v = v - (Q @ (Q.T @ v) if Q.shape[1] else 0)
        if np.linalg.norm(v) > tol * max(np.linalg.norm(h), 1e-300):
            Q = np.concatenate([Q, (v / np.linalg.norm(v))[:, None]], 1)
    return Q


def part_b(seed, n_probe, method, T=40, lam=1e-2):
    st = S.gaussian_class_incremental(100, 2, 32, seed=seed)
    tasks = st.tasks[:T]
    body = FeatureMap("relu", 32, 256, seed=seed + 1, scale=1.0, bias=True)
    d, C = body.dim, 200
    rng = np.random.default_rng(seed + 3)
    W = np.zeros((C, d)); Q = np.zeros((d, 0))
    Sjoint = np.zeros((d, d)); Bjoint = np.zeros((d, C))
    R = np.full((T, T), np.nan); jt = []; resid = {}
    Wt = torch.zeros(C, d, dtype=torch.float64, requires_grad=True)
    for t, task in enumerate(tasks):
        H = body(task.x_train)                   # (n, d)
        Y = np.eye(C)[task.y_train]
        if t in (9, 19, 39) and Q.shape[1]:
            Hn = H.T; resid[t + 1] = float((np.linalg.norm(Hn - Q @ (Q.T @ Hn)) ** 2) / np.linalg.norm(Hn) ** 2)
        if method == 'exact-closed':
            Rm = H - (H @ Q) @ Q.T                # residual features (n, d)
            E = Y - H @ W.T
            dW = (np.linalg.solve(Rm @ Rm.T + lam * np.eye(len(H)), E)).T @ Rm
            W = W + dW
        elif method == 'free-closed':
            E = Y - H @ W.T
            W = W + (np.linalg.solve(H @ H.T + lam * np.eye(len(H)), E)).T @ H
        elif method == 'joint-ridge':
            Sjoint += H.T @ H; Bjoint += H.T @ Y
            W = np.linalg.solve(Sjoint + lam * np.eye(d), Bjoint).T
        elif method == 'exact-adam':
            opt = torch.optim.Adam([Wt], lr=1e-3)
            Ht = torch.as_tensor(H); yt = torch.as_tensor(task.y_train)
            Qt = torch.as_tensor(Q)
            for ep in range(10):
                order = rng.permutation(len(H))
                for s in range(0, len(H), 32):
                    idx = order[s:s + 32]
                    before = Wt.detach().clone()
                    opt.zero_grad()
                    loss = torch.nn.functional.cross_entropy(Ht[idx] @ Wt.T, yt[idx]); loss.backward(); opt.step()
                    with torch.no_grad():               # committed-displacement projection (H3 'disp')
                        D = Wt - before
                        if Q.shape[1]:
                            D = D - (D @ Qt) @ Qt.T
                        Wt.copy_(before + D)
            W = Wt.detach().numpy().copy()
        jt.append(float((np.argmax(body(task.x_test) @ W.T, 1) == task.y_test).mean()))
        Xu = np.unique(task.x_train, axis=0)
        Hp = body(Xu[rng.choice(len(Xu), min(n_probe, len(Xu)), replace=False)])
        Q = basis_add(Q, Hp)
    final = [float((np.argmax(body(tt.x_test) @ W.T, 1) == tt.y_test).mean()) for tt in tasks]
    return dict(seed=seed, n_probe=n_probe, method=method, lam=lam, ACC_final=float(np.mean(final)),
                just_trained_mean=float(np.mean(jt)), just_trained_late=float(np.mean(jt[-10:])),
                forgetting_mean=float(np.mean(np.array(jt) - np.array(final))),
                worst_task_final=float(np.min(final)), new_task_resid_energy_at=resid, rank=int(Q.shape[1]))


if __name__ == '__main__':
    T0 = time.time()
    res = dict(part_a=part_a(), part_b=[])
    print(json.dumps(res['part_a'], indent=1), flush=True)
    for seed in (0, 1):
        for n_probe in (10, 2):
            for method, lam in (('exact-closed', 1e-2), ('exact-closed', 1.0), ('exact-adam', None),
                                ('free-closed', 1e-2), ('joint-ridge', 1.0)):
                if method in ('free-closed', 'joint-ridge') and n_probe == 2:
                    continue
                r = part_b(seed, n_probe, method, lam=lam if lam is not None else 0.0)
                res['part_b'].append(r); print(json.dumps(r), flush=True)
    res['wall_s'] = time.time() - T0
    print('wall_s', round(res['wall_s'], 1))
    json.dump(res, open(os.path.join(HERE, 'R2-ROUTE_on_H3_duality.json'), 'w'), indent=1)
