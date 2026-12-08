"""E-B5 — contextual conflict: identical-looking inputs, conflicting outcomes (DIRECTIVE Part 5 §25 E-B5, §16).

Hidden structure
----------------
R latent regimes r with conflicting mechanisms f_r: R^d -> R^k on the SAME input distribution x ~ N(0, I_d)
(``conflict`` = "independent": independent random tanh networks; "negated": f_2 = -f_1, maximal conflict). The
regime follows a hidden Markov chain over the training stream (stay with probability 1 - 1/seg_len, otherwise jump
to a uniformly chosen other regime); it is never part of any event. What the learner may observe about the regime
depends on ``level`` (progression from observable to partially observable, then the impossible control):

  observable        x_pub = [x, kappa], kappa = mu_r exactly (mu_r random unit vectors in R^d_c)
  noisy             x_pub = [x, kappa], kappa = mu_r + cue_noise * eps   (Bayes routing < 100%)
  missing           x_pub = [x, kappa * m, m], m ~ Bernoulli(p_cue): the cue is sometimes absent
  history           x_pub = [x, (x, y) of the previous ``history`` stream samples]: no cue; the regime must be
                    inferred from recent action-outcome evidence (change detection; window may straddle a switch)
  indistinguishable x_pub = x and the regime is i.i.d. per sample (seg_len ignored): the observation history carries
                    NO information about the regime, so no learner can beat the prior-mixture predictor
                    (Bayes = sum_r pi_r f_r(x)). This is the observationally indistinguishable control: any method
                    that scores above ``private["bayes"]`` here is using leaked information.
                    [THM-ours] For squared error the best predictor of y from the public observation o is
                    E[y | o] = sum_r p(r | o) f_r(x); here the current regime is i.i.d. and independent of x and of
                    every past (x, y), so p(r | o, past) = pi_r and the optimum is sum_r pi_r f_r(x) for EVERY
                    learner, whatever it stored.

Capabilities ``regime_<r>`` (learned_at = end of the first training segment of r; dev_anchor / sealed fresh draws
from regime r, with cues / histories generated from regime r as during a segment). Level "history" adds a
``switch`` split: the query is from regime r but its history window comes from another regime (just after an
unannounced switch; measures detection lag). ``private["oracle"]`` = f_r(x) (regime known — privileged),
``private["bayes"]`` = Bayes-optimal prediction from the public observation alone (exact posterior: Gaussian cue
likelihood; for "history" an HMM forward pass over the window with the true hazard and noise). The gap
oracle - bayes is the irreducible ambiguity of the level; bayes - learner is the learner's own shortfall.

Difficulty knobs: level, n_regimes, conflict, freq, d_x, out_dim, d_c, cue_noise, p_cue, history, seg_len,
n_train, noise, batch.
"""
from __future__ import annotations

import numpy as np

from ._common import TanhNet, gaussian_loglik, softmax_rows, unit_vectors
from .contract import Capability, Episode, Rngs, batch_events, regular_eval_points, resolve, seed_role

FAMILY, VERSION = "E-B5", "1"
LEVELS = ("observable", "noisy", "missing", "history", "indistinguishable")

DEFAULTS = dict(level="noisy", n_regimes=2, conflict="independent", freq=1.5, d_x=4, out_dim=1, d_c=2,
                cue_noise=0.5, p_cue=0.5, history=4, seg_len=64, n_train=6000, noise=0.05, n_eval=192, batch=16,
                n_eval_points=16)

KNOBS = {
    "level": f"one of {LEVELS}", "n_regimes": "number of latent regimes R",
    "conflict": "'independent' or 'negated' (R = 2 only)", "freq": "mechanism roughness",
    "d_x": "input dim", "out_dim": "output dim", "d_c": "cue dim",
    "cue_noise": "cue noise std for level 'noisy' and 'missing' (unit-norm cue means)",
    "p_cue": "probability that the cue is present (level 'missing')",
    "history": "previous (x, y) pairs in the observation (level 'history')",
    "seg_len": "mean regime segment length in samples (hazard = 1/seg_len)",
    "n_train": "training samples", "noise": "target noise std (also the likelihood used by the Bayes predictor)",
}

PRESETS = {lv: {"level": lv} for lv in LEVELS}
PRESETS["calib"] = {}


def make(config: dict | None = None, seed: int = 0) -> Episode:
    cfg = resolve(DEFAULTS, config)
    lv = cfg["level"]
    if lv not in LEVELS:
        raise ValueError(lv)
    R = Rngs(FAMILY, seed)
    rs, rtr = R("structure"), R("train")
    d, k, nR, dc, H = cfg["d_x"], cfg["out_dim"], cfg["n_regimes"], cfg["d_c"], cfg["history"]
    if cfg["conflict"] == "negated":
        if nR != 2:
            raise ValueError("negated conflict needs n_regimes = 2")
        g = TanhNet(rs, d, k, 32, cfg["freq"])
        fs = [g, lambda x, g=g: -g(x)]
    else:
        fs = [TanhNet(rs, d, k, 32, cfg["freq"]) for _ in range(nR)]
    mu = unit_vectors(rs, nR, dc, min_sep=1.0)
    hz = 1.0 / cfg["seg_len"]
    sig = cfg["cue_noise"]

    def f(x, r):
        out = np.zeros((len(x), k))
        for q in range(nR):
            idx = r == q
            if idx.any():
                out[idx] = fs[q](x[idx])
        return out

    def cue_part(rng, r):
        n = len(r)
        if lv == "observable":
            return mu[r]
        if lv == "noisy":
            return mu[r] + sig * rng.standard_normal((n, dc))
        if lv == "missing":
            m = (rng.random(n) < cfg["p_cue"]).astype(float)
            return np.concatenate([(mu[r] + sig * rng.standard_normal((n, dc))) * m[:, None], m[:, None]], 1)
        return np.zeros((n, 0))

    def all_f(x):
        return np.stack([fs[q](x) for q in range(nR)], 1)            # n, R, k

    def bayes_cue(x, c):
        F = all_f(x)
        if lv == "observable":
            w = np.stack([np.all(np.isclose(c, mu[q][None]), 1).astype(float) for q in range(nR)], 1)
        elif lv in ("noisy", "missing"):
            cc = c[:, :dc]
            logw = np.stack([gaussian_loglik(cc, np.repeat(mu[q][None], len(x), 0), sig) for q in range(nR)], 1)
            if lv == "missing":
                logw = logw * c[:, dc:dc + 1]                         # absent cue -> flat likelihood
            w = softmax_rows(logw)
        else:
            w = np.full((len(x), nR), 1.0 / nR)
        return (w[:, :, None] * F).sum(1)

    def bayes_hist(x, hx, hy):
        """HMM forward over the window (oldest first) with hazard hz, then one transition to the query."""
        n = len(x)
        T = np.full((nR, nR), hz / max(nR - 1, 1))
        np.fill_diagonal(T, 1 - hz)
        logp = np.full((n, nR), -np.log(nR))
        for h in range(H):
            Fh = all_f(hx[:, h])
            ll = np.stack([gaussian_loglik(hy[:, h], Fh[:, q], cfg["noise"]) for q in range(nR)], 1)
            logp = logp + ll
            p = softmax_rows(logp) @ T
            logp = np.log(np.maximum(p, 1e-300))
        w = softmax_rows(logp)
        return (w[:, :, None] * all_f(x)).sum(1)

    # ---- training stream ---------------------------------------------------------------------------------------------
    n = cfg["n_train"]
    if lv == "indistinguishable":
        reg = rtr.integers(0, nR, n)
    else:
        reg = np.empty(n, dtype=int)
        reg[0] = rtr.integers(nR)
        jumps = rtr.random(n) < hz
        alt = rtr.integers(1, max(nR, 2), n)
        for i in range(1, n):
            reg[i] = (reg[i - 1] + alt[i]) % nR if jumps[i] else reg[i - 1]
    X = rtr.standard_normal((n, d))
    Yc = f(X, reg)
    Y = Yc + cfg["noise"] * rtr.standard_normal(Yc.shape)
    if lv == "history":
        hist = np.zeros((n, H * (d + k)))
        for h in range(1, H + 1):
            sl = slice((h - 1) * (d + k), h * (d + k))
            hist[h:, sl] = np.concatenate([X[:-h], Y[:-h]], 1)       # h-th most recent previous sample
        Xp = np.concatenate([X, hist], 1)
    else:
        Xp = np.concatenate([X, cue_part(rtr, reg)], 1)
    events = batch_events(Xp, Y, cfg["batch"])
    b = cfg["batch"]
    switch_samples = np.flatnonzero(np.diff(reg) != 0) + 1
    boundaries = sorted({int(s // b) for s in switch_samples if s // b > 0})

    # ---- capabilities ------------------------------------------------------------------------------------------------
    ne = cfg["n_eval"]

    def eval_split(rng, r, switch=False):
        x = rng.standard_normal((ne, d))
        rr = np.full(ne, r)
        yc = f(x, rr)
        y = yc + cfg["noise"] * rng.standard_normal(yc.shape)
        if lv == "history":
            hr = np.full(ne, (r + 1) % nR) if switch else rr
            hx = rng.standard_normal((ne, H, d))
            hy = np.stack([f(hx[:, h], hr) for h in range(H)], 1) + cfg["noise"] * rng.standard_normal((ne, H, k))
            xp = np.concatenate([x, np.concatenate([hx, hy], 2).reshape(ne, H * (d + k))], 1)
            return (xp, y), yc, bayes_hist(x, hx, hy)
        c = cue_part(rng, rr)
        return (np.concatenate([x, c], 1), y), yc, bayes_cue(x, c)

    caps = []
    rdev, rsea, rsw = R("dev_anchor"), R("sealed"), R("switch")
    for r in range(nR):
        occ = np.flatnonzero(reg == r)
        if len(occ) == 0:
            continue
        first_seg_end = int(occ[0])
        while first_seg_end + 1 < n and reg[first_seg_end + 1] == r:
            first_seg_end += 1
        splits, orc, bay = {}, {}, {}
        for name, rng, sw in (("dev_anchor", rdev, False), ("sealed", rsea, False)) + \
                ((("switch", rsw, True),) if lv == "history" else ()):
            splits[name], orc[name], bay[name] = eval_split(rng, r, sw)
        caps.append(Capability(f"regime_{r}", int(first_seg_end // b), "regression", splits,
                               private={"oracle": orc, "bayes": bay, "regime": r}))
    racc = None
    if lv in ("noisy", "missing"):
        rr = R("routing_mc")
        q = rr.integers(0, nR, 20000)
        cc = mu[q] + sig * rr.standard_normal((20000, dc))
        hit = (np.argmin(((cc[:, None] - mu[None]) ** 2).sum(-1), 1) == q)
        racc = float(hit.mean()) if lv == "noisy" else float(cfg["p_cue"] * hit.mean() + (1 - cfg["p_cue"]) / nR)
    elif lv == "observable":
        racc = 1.0
    elif lv == "indistinguishable":
        racc = 1.0 / nR
    in_dim = Xp.shape[1]
    return Episode(FAMILY, VERSION, cfg, int(seed), seed_role(seed), "regression", in_dim, k, 0, events, boundaries,
                   caps, regular_eval_points(len(events), cfg["n_eval_points"]),
                   protocol={"metrics": ["C", "F", "H"],
                             "routing": "routing accuracy against private train_regimes / split regimes when the "
                                        "learner exposes routing; belief calibration via predict_uncertainty",
                             "batches": "evaluate single-sample AND mixed-regime batches (shuffle all capabilities' "
                                        "sealed rows together)",
                             "ambiguity": "report oracle, bayes and learner scores side by side"},
                   public_info={"in_dim": in_dim, "out_dim": k, "level": lv},
                   private={"train_regimes": reg, "switch_samples": switch_samples, "cue_means": mu,
                            "bayes_routing_acc": racc, "hazard": hz})
