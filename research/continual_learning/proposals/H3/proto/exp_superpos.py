"""E4: controlled superposition of linear models in a D-dimensional bound space (family B).

Storage W = sum_s w_s (.) c_s, retrieval for context k: y = <W, c_k (.) x> = <w_k, x> + eps_k(x),
eps_k(x) = sum_{s != k} sum_i w_{s,i} x_i (c_{s,i} c_{k,i}).
Thm B1 (PROPOSAL.md): for iid Rademacher keys independent of (w, x): E eps = 0,
E eps^2 = sigma^2 = sum_{s != k} sum_i w_{s,i}^2 x_i^2, and P(|eps| >= t) <= 2 exp(-t^2 / (2 sigma^2)).
Thm B2: exact interference-freeness for every x and every stored model <=> disjoint key supports (=> K * s <= D).

Parts: (a) variance/tail check on random models over a (D, K) grid; (b) classification flip rates vs the Hoeffding
union bound + the implied 12-nines capacity; (c) trained regression tasks: random-key superposition vs keyed joint
ridge vs disjoint masks vs unkeyed shared ridge, with the B1 prediction; (d) orthogonal (Hadamard) keys are not
interference-free; disjoint masks are exactly (bitwise) interference-free.
Writes ../results/superpos.json
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
from scipy.linalg import hadamard

OUT = os.path.join(os.path.dirname(__file__), "..", "results")


def rademacher(r: np.random.Generator, shape) -> np.ndarray:
    return r.integers(0, 2, shape).astype(np.float64) * 2 - 1


# ---------------------------------------------------------------------------------------------------------------------
def part_a(seed: int) -> list[dict]:
    out = []
    for D in (256, 1024, 4096, 16384):
        for K in (2, 16, 128, 1024):
            r = np.random.default_rng(seed * 100003 + D + K)
            Q = 64
            X = r.standard_normal((Q, D))
            W = np.zeros(D)
            S2 = np.zeros(D)
            k_store = []
            for s in range(K):
                w = r.standard_normal(D) / math.sqrt(D) * r.uniform(0.5, 2.0)   # heterogeneous norms
                c = rademacher(r, D)
                W += w * c
                S2 += w * w
                if s < 4:
                    k_store.append((w, c))
            ratios, z = [], []
            for w, c in k_store:
                eps = (X * c) @ W - X @ w
                sig2 = (X * X) @ (S2 - w * w)
                ratios.append(float(np.mean(eps ** 2) / np.mean(sig2)))
                z.extend((eps / np.sqrt(sig2)).tolist())
            z = np.abs(np.array(z))
            tails = {str(t): float((z >= t).mean()) for t in (1, 2, 3, 4)}
            bound = {str(t): float(min(1.0, 2 * math.exp(-t * t / 2))) for t in (1, 2, 3, 4)}
            # relative interference for INCOHERENT models (random w, random x): signal^2 ~ ||w||^2||x||^2/D, so
            # sigma^2/signal^2 ~ (K-1) E[u^2]/u_k^2 -- the dimension D cancels (no gain from D without coherence)
            out.append({"D": D, "K": K, "seed": seed, "E_eps2_over_sigma2": float(np.mean(ratios)),
                        "tail_emp": tails, "tail_hoeffding": bound,
                        "rel_interference_rms": float(np.sqrt(np.mean([np.mean(((X * c) @ W - X @ w) ** 2) /
                                                                       np.mean((X @ w) ** 2) for w, c in k_store]))),
                        "pred_rel_rms_incoherent": float(math.sqrt((K - 1) * 1.75))})
    return out


# ---------------------------------------------------------------------------------------------------------------------
def part_b(seed: int, D: int = 2048, C: int = 10, n_query: int = 20000, coherent: bool = True) -> list[dict]:
    """K superposed C-class linear classifiers. coherent=True: task k has prototypes mu_{k,j} ~ N(0, I_D), queries
    x = mu_{k,y} + N(0, I_D), model rows w_{k,j} = mu_{k,j} / D (nearest-prototype readout; clean margin ~ 1).
    coherent=False: random teachers (incoherent; margins ~ 1/sqrt(D) of the interference scale).
    Empirical flip rate of the retrieved classifier vs the exact per-query Hoeffding union bound (Thm B1)."""
    out = []
    for K in (2, 4, 8, 16, 32, 64, 128):
        r = np.random.default_rng(seed * 7 + K + (0 if coherent else 99991))
        W = np.zeros((C, D))
        M = np.zeros((C, C, D))                    # M[a, b, i] = sum_s w_{s,a,i} w_{s,b,i} (exact variance bookkeeping)
        models = []
        for s in range(K):
            mu = r.standard_normal((C, D))
            w = mu / D if coherent else r.standard_normal((C, D)) / math.sqrt(D)
            c = rademacher(r, D)
            W += w * c
            M += w[:, None, :] * w[None, :, :]
            if s < 2:
                models.append((w, c, mu))
        flips, n = 0, 0
        bounds = []
        acc = {"clean": [], "superpos": [], "partition": []}
        for w, c, mu in models:
            nq = n_query // 2
            if coherent:
                yq = r.integers(0, C, nq)
                X = mu[yq] + r.standard_normal((nq, D))
            else:
                X = r.standard_normal((nq, D))
            clean = X @ w.T
            y = clean.argmax(1)                    # the stored model's own decision is the reference
            got = (X * c) @ W.T
            flips += int((got.argmax(1) != y).sum())
            if coherent:                           # accuracy vs the true class; exact partition: D//K coords per task
                sblk = D // K
                acc["clean"].append(float((y == yq).mean()))
                acc["superpos"].append(float((got.argmax(1) == yq).mean()))
                acc["partition"].append(float(((X[:, :sblk] @ mu[:, :sblk].T).argmax(1) == yq).mean()))
            Mo = M - w[:, None, :] * w[None, :, :]
            X2 = X * X
            b = np.zeros(len(X))
            diag = Mo[np.arange(C), np.arange(C)]                      # (C, D): M[j, j, :]
            for yc in range(C):
                g = np.nonzero(y == yc)[0]
                if len(g) == 0:
                    continue
                # Var(eps_y - eps_j | x) = sum_i (M[y,y,i] + M[j,j,i] - 2 M[y,j,i]) x_i^2   (exact, Thm B1)
                coef = diag[yc][None] + diag - 2 * Mo[yc]               # (C, D)
                sig2 = X2[g] @ coef.T                                  # (n_y, C)
                gam = clean[g, yc][:, None] - clean[g]                 # (n_y, C)
                e = np.exp(-gam ** 2 / (2 * np.maximum(sig2, 1e-300)))
                e[:, yc] = 0.0
                b[g] = e.sum(1)
            b = np.minimum(b, 1.0)
            bounds.append(b)
            n += len(X)
        bmean = float(np.mean(np.concatenate(bounds)))
        # 12-nines capacity implied by the bound at this D (typical query): need gamma^2/(2 sigma^2) >= ln((C-1)/1e-12)
        out.append({"D": D, "K": K, "seed": seed, "coherent": coherent, "flip_rate": flips / n,
                    "mean_union_bound": bmean, "n": n,
                    **({f"acc_{k}": float(np.mean(v)) for k, v in acc.items()} if coherent else {})})
    return out


def capacity_12_nines(D: int, ratio: float = 4.0, C: int = 10, delta: float = 1e-12) -> float:
    """K_max from Thm B1 for delocalised queries: sigma^2 ~= (K-1) * ratio * gamma^2 / D where ratio = v / gamma^2,
    v = D * sum_i (w_y - w_j)_i^2 x_i^2 (per stored model). Need gamma^2 / (2 sigma^2) >= ln((C-1)/delta).
    ratio = 4 for the coherent prototype models of part_b (clean margin ~ 1)."""
    return 1.0 + D / (2.0 * ratio * math.log((C - 1) / delta))


# ---------------------------------------------------------------------------------------------------------------------
def relu_features(r: np.random.Generator, d_in: int, D: int):
    A = r.standard_normal((d_in, D)) / math.sqrt(d_in)
    b = r.standard_normal(D) * 0.5
    return lambda X: np.maximum(0.0, X @ A + b) * math.sqrt(2.0 / D)


def part_c(seed: int) -> list[dict]:
    """K conflicting regression tasks on the SAME input distribution (random tanh teachers): impossible without
    context. Methods (all with oracle context at test; routing is measured separately in the stream experiments)."""
    out = []
    d_in, n_tr, n_te, lam = 16, 32, 200, 1e-3
    for D in (1024, 4096):
        for K in (4, 16, 64, 256):
            r = np.random.default_rng(seed * 31 + D + K)
            phi = relu_features(r, d_in, D)
            teachers = [(r.standard_normal((d_in, 32)) * 1.5 / math.sqrt(d_in), r.standard_normal(32) / math.sqrt(32))
                        for _ in range(K)]
            data = []
            for k in range(K):
                A, v = teachers[k]
                Xtr = r.standard_normal((n_tr, d_in)); Xte = r.standard_normal((n_te, d_in))
                data.append((phi(Xtr), np.tanh(Xtr @ A) @ v, phi(Xte), np.tanh(Xte @ A) @ v))
            keys = rademacher(r, (K, D))
            # 1) random-key superposition of independently fitted ridge models (unbound coordinates)
            ws = []
            for Ztr, ytr, _, _ in data:
                G = Ztr @ Ztr.T + lam * np.eye(n_tr)
                ws.append(Ztr.T @ np.linalg.solve(G, ytr))
            Wsup = sum(w * c for w, c in zip(ws, keys))
            S2 = sum(w * w for w in ws)
            # 2) keyed joint ridge (analytic on bound features c_k (.) phi): exact cumulative objective
            Zb = np.concatenate([d[0] * keys[k] for k, d in enumerate(data)])
            yb = np.concatenate([d[1] for d in data])
            if len(Zb) <= D:
                Wj = Zb.T @ np.linalg.solve(Zb @ Zb.T + lam * np.eye(len(Zb)), yb)
            else:
                Wj = np.linalg.solve(Zb.T @ Zb + lam * np.eye(D), Zb.T @ yb)
            # 3) disjoint masks: task k owns D//K features (exactly interference-free, Thm B2)
            s = D // K
            # 4) shared ridge without context (the conflicting-task compromise)
            Zs = np.concatenate([d[0] for d in data])
            Ws = Zs.T @ np.linalg.solve(Zs @ Zs.T + lam * np.eye(len(Zs)), yb) if len(Zs) <= D else \
                np.linalg.solve(Zs.T @ Zs + lam * np.eye(D), Zs.T @ yb)
            r2 = {"own_only": [], "superpos": [], "keyed_joint": [], "masks": [], "shared": [], "superpos_pred": []}
            for k, (Ztr, ytr, Zte, yte) in enumerate(data):
                var = float(np.var(yte))
                f = lambda p: 1.0 - float(np.mean((p - yte) ** 2)) / var
                r2["own_only"].append(f(Zte @ ws[k]))
                r2["superpos"].append(f((Zte * keys[k]) @ Wsup))
                r2["keyed_joint"].append(f((Zte * keys[k]) @ Wj))
                m = slice(k * s, (k + 1) * s)
                Zm = Ztr[:, m] * math.sqrt(D / s)
                wm = Zm.T @ np.linalg.solve(Zm @ Zm.T + lam * np.eye(n_tr), ytr)
                r2["masks"].append(f((Zte[:, m] * math.sqrt(D / s)) @ wm))
                r2["shared"].append(f(Zte @ Ws))
                own_mse = float(np.mean((Zte @ ws[k] - yte) ** 2))
                sig2 = float(np.mean((Zte * Zte) @ (S2 - ws[k] ** 2)))
                r2["superpos_pred"].append(1.0 - (own_mse + sig2) / var)
            out.append({"D": D, "K": K, "seed": seed, **{k: float(np.mean(v)) for k, v in r2.items()},
                        "superpos_min": float(np.min(r2["superpos"])), "keyed_joint_min": float(np.min(r2["keyed_joint"]))})
    return out


# ---------------------------------------------------------------------------------------------------------------------
def part_d(seed: int) -> dict:
    r = np.random.default_rng(seed)
    D, K = 1024, 64
    H = hadamard(D).astype(np.float64)
    ws = r.standard_normal((K, D)) / math.sqrt(D)
    X = r.standard_normal((200, D))
    res = {}
    for name, keys in (("hadamard_orthogonal_pm1", H[1:K + 1]), ("random_pm1", rademacher(r, (K, D)))):
        W = (ws * keys).sum(0)
        eps = (X * keys[0]) @ W - X @ ws[0]
        res[name] = {"keys_mutually_orthogonal": bool(np.allclose(keys @ keys.T, D * np.eye(K))),
                     "rms_eps": float(np.sqrt(np.mean(eps ** 2))),
                     "rms_signal": float(np.sqrt(np.mean((X @ ws[0]) ** 2)))}
    s = D // K
    masks = np.zeros((K, D))
    for k in range(K):
        masks[k, k * s:(k + 1) * s] = 1.0
    W = (ws * masks).sum(0)
    got = (X * masks[0]) @ W
    want = (X * masks[0]) @ (ws[0] * masks[0])
    res["disjoint_masks"] = {"bitwise_equal": bool(np.array_equal(got, want)), "max_abs": float(np.abs(got - want).max()),
                             "capacity_K_max": D // s}
    return res


def main():
    t0 = time.time()
    res = {"a": [], "b": [], "c": [], "d": [], "capacity_12_nines": []}
    for seed in range(3):
        res["a"] += part_a(seed)
        print("a", seed, round(time.time() - t0), flush=True)
        res["b"] += part_b(seed) + part_b(seed, coherent=False)
        print("b", seed, round(time.time() - t0), flush=True)
        res["c"] += part_c(seed)
        print("c", seed, round(time.time() - t0), flush=True)
        res["d"].append(part_d(seed))
    for D in (1024, 4096, 16384, 65536, 2 ** 20):
        for ratio in (4.0, 16.0, 64.0):
            res["capacity_12_nines"].append({"D": D, "ratio_v_over_gamma2": ratio, "K_max_1e-12": capacity_12_nines(D, ratio),
                                             "K_max_1e-3": capacity_12_nines(D, ratio, delta=1e-3)})
    res["wall_s"] = time.time() - t0
    with open(os.path.join(OUT, "superpos.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
