"""Blend alternatives by measuring which combination worked on earlier investigations.

Fit the blend on two disjoint folds. All design choices see past task data or
the already paid prefix of the new task. Score all alternatives on matched probes.
"""

import json, time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize
from worlds import tensors
from evaluate import bank
from train import load
from memory import regress
from skills import fit
from plant import rollout

BUDGETS = (0, 1, 2, 4, 8)
NAMES = ("neural", "memory", "particles", "transfer", "fresh")


def effects(domain, ep):
    if domain == "codec":
        return ep[3][:, :, None]
    return regress(ep[2], ep[3][:, :, None])


def np_bank(domain, seed, b):
    if domain == "codec":
        from codec import codec

        return codec(seed, b)
    return bank(domain, seed, b)


def designs(domain, x):
    return (
        np.broadcast_to(np.eye(x.shape[1]), (len(x), x.shape[1], x.shape[1]))
        if domain == "codec"
        else x
    )


def paths(A, settings, noise, kmax, policy="variance"):
    # Episodes in memory are alternative hypotheses for a new response function.
    # Select an experiment on which they predict distinguishable consequences.
    b, n = settings.shape[:2]
    V = A[:, :, 0].T
    responses = settings @ V
    st = fit(A, "learned", 0).start(b, noise)
    return st, responses, np.zeros((b, len(A))), np.zeros((b, n), bool)


def information(values, weights, questions, noise):
    # Quantize the continuum of hypothetical sensor readings. Integrate the
    # post-measurement squared change of the answer across possible outcomes.
    centers = np.linspace(-3, 3, 19)
    displacement = questions - (questions * weights[:, None]).sum(2, keepdims=True)
    out = []
    for v in values.transpose(1, 0, 2):
        logits = -0.5 * ((v[:, :, None] - centers) ** 2) / noise
        z = np.exp(logits - logits.max(2, keepdims=True))
        joint = weights[:, :, None] * (z / z.sum(2, keepdims=True))
        out.append((((displacement @ joint) ** 2) / (joint.sum(1)[:, None] + 1e-15)).sum(2).mean(1))
    return np.stack(out, 1)


def decide(st, mask, policy, domain, design, particles, prob, questions):
    if policy == "particles":
        score = information(particles, prob, questions, 0.035)
    elif policy == "uniform":
        score = np.broadcast_to(-np.arange(mask.shape[1]), mask.shape)
    else:
        score = st.decide(
            design,
            design if domain == "codec" else questions,
            "decision" if domain == "codec" else "variance",
        )
    return np.where(mask, -np.inf, score).argmax(1)


def simplex(P, T):
    # Nonnegative weights prevent extrapolating an arbitrarily bad prediction.
    p = P.reshape(-1, P.shape[-1])
    t = T.ravel()
    k = p.shape[-1]
    start = np.ones(k) / k
    S = p.T @ p / len(t) + np.eye(k) * 0.001
    y = p.T @ t / len(t)
    res = minimize(
        lambda u: 0.5 * u @ S @ u - u @ y,
        start,
        jac=lambda u: S @ u - y,
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda u: u.sum() - 1},
        method="SLSQP",
        options={"ftol": 1.0e-10},
    )
    if not res.success:
        raise RuntimeError(res.message)
    return res.x


@torch.inference_mode()
def trace(net, domain, A, ep, policy="variance", weights=None):
    ox, oy, x, y, _, _ = tensors(ep)
    X = designs(domain, ep[2])
    Q = designs(domain, ep[4])
    b = len(X)
    noise = dict(plant=0.012, laws=0.13, codec=0.004)[domain]
    st, response, logit, mask = paths(A, X, noise, 8)
    r = np.arange(b)
    ids = np.empty((b, 0), int)
    answers = {}
    for k in range(9):
        prob = np.exp(logit - logit.max(1, keepdims=True))
        prob /= prob.sum(1, keepdims=True)
        if k in BUDGETS:
            s = x[r[:, None], ids]
            v = y[r[:, None], ids]

            def predict(q):
                query = torch.as_tensor(q, dtype=x.dtype)
                h = net(ox, oy, s, v, query)
                z = designs(domain, q)
                base = st.predict(z)[:, :, 0]
                scenarios = z @ (prob @ A[:, :, 0])[:, :, None]
                return np.stack(
                    [
                        h["mu"].numpy(),
                        base,
                        scenarios[:, :, 0],
                        h["donor"].numpy(),
                        h["reset"].numpy(),
                    ],
                    -1,
                )

            P = predict(ep[4])
            ans = dict(P=P)
            if weights is not None and domain == "plant" and k <= 2:
                for method in ("mixed", "particles", "memory"):
                    if method == "mixed":
                        predictor = lambda q: predict(q) @ weights[k]
                    elif method == "particles":
                        predictor = lambda q: (q @ (prob @ A[:, :, 0])[:, :, None])[:, :, 0]
                    else:
                        predictor = lambda q: st.predict(q)[:, :, 0]
                    ans[method] = rollout(ep[7], predictor).mean()
            answers[k] = ans
        if k == 8:
            break
        questions = Q @ A[:, :, 0].T if policy == "particles" else Q
        a = decide(st, mask, policy, domain, X, response, prob, questions)
        observed = ep[3][r, a]
        st.update(X[r, a], observed[:, None])
        logit -= 0.5 * (response[r, a] - observed[:, None]) ** 2 / max(0.035, noise)
        mask[r, a] = True
        ids = np.column_stack((ids, a))
    return answers


def assess(net, domain, seed, b):
    train = np_bank(domain, seed + 305100, 256)
    A = effects(domain, train)
    test = np_bank(domain, seed + 939100, b)
    results = {}
    for policy in ("variance", "particles"):
        # Calibration on disjoint tasks. For closed-loop cost, only the
        # evaluation simulator is needed, never a practice rollout.
        runs = []
        for i in (0, 1):
            sel = np.arange(len(A)) % 2 == i
            left = tuple(v[sel] for v in train[:6])
            runs.append((trace(net, domain, A[~sel], left, policy), left[5]))
        w, without = {}, {}
        for k in BUDGETS:
            P = np.concatenate([z[k]["P"] for z, _ in runs])
            T = np.concatenate([t for _, t in runs])
            w[k] = simplex(P, T)
            without[k] = simplex(P[:, :, 1:], T)
        rec = trace(net, domain, A, test, policy, w)
        table = results[policy] = {}
        for k, row in rec.items():
            out = table[k] = dict(weights=w[k].tolist())
            pred = row["P"]
            for j, tag in enumerate((*NAMES, "mixed", "without_neural")):
                if tag == "mixed":
                    y = pred @ w[k]
                elif tag == "without_neural":
                    y = pred[:, :, 1:] @ without[k]
                else:
                    y = pred[:, :, j]
                stats = out[tag] = dict(mse=float(np.mean((y - test[5]) ** 2)))
                if domain == "codec":
                    stats["fraction"] = float(((2 - test[5][np.arange(b), y.argmax(1)]) / 4).mean())
                elif tag in row:
                    stats["cost"] = float(row[tag])
    return results


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int)
    p.add_argument("--b", type=int, default=128)
    args = p.parse_args()
    torch.set_num_threads(1)
    net, _ = load("/tmp/exp-practice", "full", args.seed, 2048)
    out = {}
    for domain in ("plant", "laws", "codec"):
        start = time.process_time()
        out[domain] = assess(net, domain, args.seed, args.b)
        out[domain]["cpu"] = time.process_time() - start
        print(domain, out[domain]["cpu"], out[domain]["particles"][1], flush=True)
    Path(f"/tmp/joint-{args.seed}.json").write_text(json.dumps(out, separators=(",", ":")))
