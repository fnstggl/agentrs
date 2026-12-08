"""E-B4 — hidden recurring mechanisms composed randomly across tasks, no identities (DIRECTIVE Part 5 §25 E-B4).

Hidden structure
----------------
A library of K fixed random nonlinear mechanisms g_k: R^{d_s} -> R (tanh networks). The world has p output slots;
slot j reads its own input block x_j in R^{d_s} and emits y_j = g_{a(j)}(x_j) + noise, where the ASSIGNMENT
a: {1..p} -> {1..K} is the hidden task variable. Tasks draw assignments from a recurring pool of
``n_pool_assignments`` (so mechanisms recur across tasks AND across slots). Mechanism identities are never shown.
What the learner observes per slot is a *cue* kappa_j in R^{d_c}: a noisy, mechanism-dependent measurement
kappa_j = mu_{a(j)} + cue_noise * eps (mu_k random unit vectors whose relation to k is unknown to the learner;
``cue_mode`` = "noisy" (default), "exact" (cue_noise ignored), "none" (no cue: slot outputs are then ambiguous across
tasks that assign different mechanisms to the same slot — the per-sample Bayes predictor is a mixture).
Public input x_pub = [x_1..x_p, kappa_1..kappa_p], output y = [y_1..y_p].

The true mechanism count K, the mechanisms actually used, the (slot, mechanism) pairs and every assignment are in
``private``; a learner that discovers mechanisms should end with about K reusable modules (not one per task, not one
per (slot, mechanism) pair). ``private["bayes_routing_acc"]`` = accuracy of the Bayes-optimal mechanism
classification from one cue (the irreducible per-sample routing error of the cue channel).

Capabilities: ``assign_<i>`` for every pool assignment that was trained (learned_at = end of its first task;
dev_anchor / sealed fresh samples with fresh cues); zero-shot ``novel_<j>``: assignments never trained whose every
(slot, mechanism) pair was trained (novel composition); ``novelslot_<j>``: assignments containing a (slot, mechanism)
pair never trained although the mechanism was trained in another slot (transfer of a mechanism across slots).
``private["oracle"]`` = noise-free targets under the true assignment; ``private["bayes"]`` = Bayes-optimal
prediction from the public observation (posterior over mechanisms per slot from the cue, uniform prior over K).

Difficulty knobs: n_slots, d_s, n_mech (K), freq, d_c, cue_mode, cue_noise, n_pool_assignments, n_novel, n_tasks,
n_train, noise, batch.
"""
from __future__ import annotations

import itertools

import numpy as np

from ._common import TanhNet, gaussian_loglik, softmax_rows, unit_vectors
from .contract import Capability, Episode, Rngs, batch_events, regular_eval_points, resolve, seed_role

FAMILY, VERSION = "E-B4", "1"

DEFAULTS = dict(n_slots=3, d_s=3, n_mech=6, freq=1.5, d_c=4, cue_mode="noisy", cue_noise=0.2,
                n_pool_assignments=10, n_novel=6, n_tasks=40, n_train=64, noise=0.02, n_eval=96, batch=16,
                n_eval_points=16)

KNOBS = {
    "n_slots": "output slots p", "d_s": "input dims per slot", "n_mech": "true mechanism count K",
    "freq": "mechanism roughness", "d_c": "cue dimension", "cue_mode": "'noisy' | 'exact' | 'none'",
    "cue_noise": "cue noise std (unit-norm cue means, K=6, d_c=4, seed 0): 0.1 -> ~100% Bayes routing, "
                 "0.2 (default) -> ~95%, 0.35 -> ~76%, 0.6 -> ~53%",
    "n_pool_assignments": "recurring assignment pool used for training tasks",
    "n_novel": "novel-composition and novel-slot capabilities (each)", "n_tasks": "training tasks",
    "n_train": "samples per task", "noise": "target noise std",
}

PRESETS = {"calib": {}, "full": dict(n_slots=4, n_mech=10, n_pool_assignments=30, n_tasks=200),
           "no_cue": dict(cue_mode="none"), "hard_cue": dict(cue_noise=0.35)}


def make(config: dict | None = None, seed: int = 0) -> Episode:
    cfg = resolve(DEFAULTS, config)
    R = Rngs(FAMILY, seed)
    rs, rtr = R("structure"), R("train")
    p, ds, K, dc = cfg["n_slots"], cfg["d_s"], cfg["n_mech"], cfg["d_c"]
    mechs = [TanhNet(rs, ds, 1, 32, cfg["freq"]) for _ in range(K)]
    mu = unit_vectors(rs, K, dc, min_sep=0.6)
    # recurring training pool: random assignments; ensure every mechanism appears in the pool
    while True:
        pool = [tuple(int(v) for v in rs.integers(0, K, p)) for _ in range(cfg["n_pool_assignments"])]
        if len(set(pool)) == len(pool) and set(itertools.chain(*pool)) == set(range(K)):
            break
    pairs = {(j, a[j]) for a in pool for j in range(p)}
    novel, novelslot = [], []
    tries = 0
    while (len(novel) < cfg["n_novel"] or len(novelslot) < cfg["n_novel"]) and tries < 100000:
        tries += 1
        a = tuple(int(v) for v in rs.integers(0, K, p))
        if a in pool or a in novel or a in novelslot:
            continue
        known = all((j, a[j]) in pairs for j in range(p))
        if known and len(novel) < cfg["n_novel"]:
            novel.append(a)
        elif not known and len(novelslot) < cfg["n_novel"]:
            novelslot.append(a)
    cue_on = cfg["cue_mode"] != "none"
    dcue = p * dc if cue_on else 0
    sig = 0.0 if cfg["cue_mode"] == "exact" else cfg["cue_noise"]

    def sample(rng, a, n):
        X = rng.standard_normal((n, p, ds))
        Yc = np.stack([mechs[a[j]](X[:, j])[:, 0] for j in range(p)], 1)
        parts = [X.reshape(n, p * ds)]
        cues = None
        if cue_on:
            cues = mu[list(a)][None] + sig * rng.standard_normal((n, p, dc))
            parts.append(cues.reshape(n, dcue))
        return np.concatenate(parts, 1), Yc, X, cues

    def bayes(X, cues):
        out = np.zeros((len(X), p))
        G = np.stack([np.stack([mechs[k](X[:, j])[:, 0] for k in range(K)], 1) for j in range(p)], 1)  # n,p,K
        for j in range(p):
            if cue_on and sig > 0:
                logw = np.stack([gaussian_loglik(cues[:, j], np.repeat(mu[k][None], len(X), 0), sig)
                                 for k in range(K)], 1)
                w = softmax_rows(logw)
            elif cue_on:
                w = np.stack([np.all(np.isclose(cues[:, j], mu[k][None]), axis=1).astype(float) for k in range(K)], 1)
            else:   # no cue: posterior = prior over the mechanisms seen in this slot during training
                prior = np.array([sum(1 for a in pool if a[j] == k) for k in range(K)], float)
                w = np.repeat((prior / prior.sum())[None], len(X), 0)
            out[:, j] = (w * G[:, j]).sum(1)
        return out

    rdev, rsea = R("dev_anchor"), R("sealed")
    ne = cfg["n_eval"]

    def eval_splits(a):
        splits, orc, bay = {}, {}, {}
        for name, rng in (("dev_anchor", rdev), ("sealed", rsea)):
            xp, yc, X, cues = sample(rng, a, ne)
            splits[name] = (xp, yc + cfg["noise"] * rng.standard_normal(yc.shape))
            orc[name], bay[name] = yc, bayes(X, cues)
        return splits, orc, bay

    events, boundaries, caps = [], [], []
    first_end = {}
    # every pool assignment once (random order), then random recurrences
    order = list(rtr.permutation(len(pool))) + list(rtr.integers(0, len(pool), max(0, cfg["n_tasks"] - len(pool))))
    seq = []
    for t in range(cfg["n_tasks"]):
        i = int(order[t])
        a = pool[i]
        seq.append(i)
        xp, yc, _, _ = sample(rtr, a, cfg["n_train"])
        y = yc + cfg["noise"] * rtr.standard_normal(yc.shape)
        if t > 0:
            boundaries.append(len(events))
        events += batch_events(xp, y, cfg["batch"])
        first_end.setdefault(i, len(events) - 1)
    for i, a in enumerate(pool):
        if i not in first_end:
            continue
        splits, orc, bay = eval_splits(a)
        caps.append(Capability(f"assign_{i}", first_end[i], "regression", splits,
                               private={"oracle": orc, "bayes": bay, "assignment": list(a)}))
    for name, lst in (("novel", novel), ("novelslot", novelslot)):
        for j, a in enumerate(lst):
            splits, orc, bay = eval_splits(a)
            caps.append(Capability(f"{name}_{j}", None, "regression", splits,
                                   private={"oracle": orc, "bayes": bay, "assignment": list(a), "novel": name}))
    # Bayes-optimal single-cue routing accuracy (Monte Carlo on a private stream)
    racc = None
    if cue_on:
        rr = R("routing_mc")
        ks = rr.integers(0, K, 20000)
        cue = mu[ks] + sig * rr.standard_normal((20000, dc))
        racc = float((np.argmin(((cue[:, None] - mu[None]) ** 2).sum(-1), 1) == ks).mean())
    used = sorted(set(itertools.chain(*(pool[i] for i in set(seq)))))
    return Episode(FAMILY, VERSION, cfg, int(seed), seed_role(seed), "regression", p * ds + dcue, p, 0, events,
                   boundaries, caps, regular_eval_points(len(events), cfg["n_eval_points"]),
                   protocol={"metrics": ["C", "G", "D"],
                             "module_count": "compare learner diagnostics()['n_modules'] with private n_mech_true",
                             "routing": "if the learner exposes per-slot routing, score it against private "
                                        "assignments (permutation-matched)"},
                   public_info={"in_dim": p * ds + dcue, "out_dim": p,
                                "x_layout": f"[x_1..x_{p} ({ds} each), cue_1..cue_{p} ({dc if cue_on else 0} each)]"},
                   private={"n_mech_true": K, "mechanisms_used": used, "pool": pool, "task_sequence": seq,
                            "novel": novel, "novelslot": novelslot, "slot_mech_pairs": sorted(pairs),
                            "cue_means": mu, "bayes_routing_acc": racc})
