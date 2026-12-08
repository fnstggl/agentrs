"""E-B7 — feature expansion: relationships not representable by the initial feature map (Part 5 §25 E-B7, §13).

Hidden structure
----------------
One stationary target f(x) = w.x + b + gamma(x) * h(x) on x in R^d with
    h(x) = sum_q a_q sin(omega * u_q.x + phi_q) + beta * prod-pair term (x_i x_j for ``n_pairs`` random pairs),
    gamma(x) = alpha_hist + (1 - alpha_hist) * clip((||x||_inf - r1) / (r2 - r1), 0, 1).
Phase 1 (``n_phase1`` tasks): inputs in sub-boxes of the inner box ||x||_inf <= r1, where gamma = alpha_hist.
Phase 2 (``n_phase2`` tasks): inputs on faces of the outer shell r2 <= |x_i| <= r3 (one face per task), where
gamma = 1. ``history_mode`` = "zero" sets alpha_hist = 0: the new relationship is EXACTLY zero on every historical
input (directive §13 case 1: zero-filled historical cross-statistics can be valid for features that are provably
zero there); "overlap" sets alpha_hist = ``alpha_overlap`` > 0: the relationship is already (weakly) present in the
historical data (case 2: exact backfill or an acknowledged approximation is required).

The INITIAL FEATURE MAP is declared publicly (``public_info["initial_feature_map"]``; default affine features
[x, 1]). The generator certifies non-representability: ``private["f0_ceiling"]`` holds, per capability, the
sealed-split R^2 of the best initial-map fit trained on a large sample of that capability's own distribution
(phase 1: about 1 under "zero"; phase 2: well below 1). Learner variants to compare (evaluator side): fixed
representation, zero-filled expansion, exact backfill, approximate backfill, protected residual modules, joint
retraining. Metrics: historical retention (phase-1 capabilities after phase 2) AND new expressivity (phase-2
capabilities, plus ``shell`` = all faces at once).

Difficulty knobs: d_x, omega, n_terms, n_pairs, beta, r1, r2, r3, history_mode, alpha_overlap, n_phase1, n_phase2,
n_train, noise, initial_map ("affine" | "relu<D>" e.g. "relu64": seeded ReLU random features of that width).
"""
from __future__ import annotations

import numpy as np

from .contract import Capability, Episode, Rngs, batch_events, regular_eval_points, resolve, seed_role

FAMILY, VERSION = "E-B7", "1"

DEFAULTS = dict(d_x=4, omega=3.0, n_terms=6, n_pairs=2, beta=0.5, r1=1.0, r2=1.6, r3=2.6, history_mode="zero",
                alpha_overlap=0.15, n_phase1=12, n_phase2=8, n_train=160, noise=0.02, initial_map="affine",
                n_eval=128, batch=16, n_eval_points=16)

KNOBS = {
    "d_x": "input dim", "omega": "frequency of the new sinusoidal relationships",
    "n_terms": "sinusoidal terms in h", "n_pairs": "pairwise product terms in h", "beta": "product-term weight",
    "r1": "inner box radius (phase 1)", "r2": "gate fully on beyond this radius", "r3": "outer shell radius",
    "history_mode": "'zero' (h exactly 0 on phase-1 inputs) or 'overlap' (weakly present)",
    "alpha_overlap": "gate value inside the inner box for history_mode='overlap'",
    "n_phase1": "phase-1 tasks (linear regime)", "n_phase2": "phase-2 tasks (new nonlinear relationships)",
    "initial_map": "declared initial feature map: 'affine' or 'relu<D>'",
}

PRESETS = {"calib": {}, "overlap": dict(history_mode="overlap"), "harder": dict(omega=5.0, d_x=6)}


def _initial_features(spec: str, d: int, seed_rng: np.random.Generator):
    if spec == "affine":
        return (lambda x: np.concatenate([x, np.ones((len(x), 1))], 1)), {"kind": "affine", "dim": d + 1}
    if spec.startswith("relu"):
        D = int(spec[4:])
        W = seed_rng.standard_normal((d, D)) / np.sqrt(d)
        b = seed_rng.standard_normal(D) * 0.5
        return (lambda x: np.concatenate([np.maximum(0, x @ W + b), np.ones((len(x), 1))], 1)), \
            {"kind": "relu", "dim": D + 1, "W": W, "b": b}
    raise ValueError(spec)


def make(config: dict | None = None, seed: int = 0) -> Episode:
    cfg = resolve(DEFAULTS, config)
    R = Rngs(FAMILY, seed)
    rs, rtr = R("structure"), R("train")
    d = cfg["d_x"]
    w = rs.standard_normal(d) / (2.0 * np.sqrt(d))
    b0 = float(rs.standard_normal() * 0.2)
    U = rs.standard_normal((cfg["n_terms"], d))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    phi = rs.uniform(0, 2 * np.pi, cfg["n_terms"])
    a = rs.standard_normal(cfg["n_terms"]) * np.sqrt(2.0 / cfg["n_terms"])
    pairs = [tuple(sorted(rs.choice(d, 2, replace=False).tolist())) for _ in range(cfg["n_pairs"])]
    alpha = 0.0 if cfg["history_mode"] == "zero" else float(cfg["alpha_overlap"])
    r1, r2, r3 = cfg["r1"], cfg["r2"], cfg["r3"]

    def gate(x):
        g = np.clip((np.abs(x).max(1) - r1) / (r2 - r1), 0.0, 1.0)
        return alpha + (1 - alpha) * g

    def h(x):
        out = np.sin(cfg["omega"] * x @ U.T + phi) @ a
        for i, j in pairs:
            out = out + cfg["beta"] * x[:, i] * x[:, j]
        return out

    def f(x):
        return (x @ w + b0 + gate(x) * h(x))[:, None]

    # phase-1 sub-boxes and phase-2 faces
    cells = rs.uniform(-r1, r1, (cfg["n_phase1"], d))
    half = r1 / 2

    def draw_p1(rng, t, n):
        return np.clip(cells[t][None] + rng.uniform(-half, half, (n, d)), -r1, r1)

    faces = [(i, s) for i in range(d) for s in (-1.0, 1.0)]
    face_of = [faces[i] for i in rs.permutation(len(faces))[:cfg["n_phase2"]]] if cfg["n_phase2"] <= len(faces) \
        else [faces[i % len(faces)] for i in range(cfg["n_phase2"])]

    def draw_p2(rng, t, n):
        i, s = face_of[t]
        x = rng.uniform(-r3, r3, (n, d))
        x[:, i] = s * rng.uniform(r2, r3, n)
        return x

    phi0, f0spec = _initial_features(cfg["initial_map"], d, R("initial_map"))

    def f0_ceiling(drawer, t, rng, x_eval, y_eval):
        xf = drawer(rng, t, 4000)
        Z = phi0(xf)
        Wf = np.linalg.solve(Z.T @ Z + 1e-8 * np.eye(Z.shape[1]), Z.T @ f(xf))
        from ..core import score
        return score("regression", phi0(x_eval) @ Wf, y_eval)

    events, boundaries, caps = [], [], []
    rdev, rsea, rcl = R("dev_anchor"), R("sealed"), R("ceiling")
    ceil = {}
    plan = [("phase1", t, draw_p1) for t in range(cfg["n_phase1"])] + \
           [("phase2", t, draw_p2) for t in range(cfg["n_phase2"])]
    for q, (ph, t, drawer) in enumerate(plan):
        x = drawer(rtr, t, cfg["n_train"])
        yc = f(x)
        if q > 0:
            boundaries.append(len(events))
        events += batch_events(x, yc + cfg["noise"] * rtr.standard_normal(yc.shape), cfg["batch"])
        splits, orc = {}, {}
        for name, rng in (("dev_anchor", rdev), ("sealed", rsea)):
            xe = drawer(rng, t, cfg["n_eval"])
            ye = f(xe)
            splits[name], orc[name] = (xe, ye + cfg["noise"] * rng.standard_normal(ye.shape)), ye
        cid = f"{ph}_{t}"
        ceil[cid] = float(f0_ceiling(drawer, t, rcl, splits["sealed"][0], splits["sealed"][1]))
        caps.append(Capability(cid, len(events) - 1, "regression", splits,
                               private={"oracle": orc, "phase": ph, "face": face_of[t] if ph == "phase2" else None,
                                        "f0_ceiling": ceil[cid]}))
    # whole outer shell (all faces used in training) — expressivity of the final representation
    splits, orc = {}, {}
    for name, rng in (("dev_anchor", rdev), ("sealed", rsea)):
        xe = np.concatenate([draw_p2(rng, t, max(1, cfg["n_eval"] // cfg["n_phase2"])) for t in range(cfg["n_phase2"])])
        ye = f(xe)
        splits[name], orc[name] = (xe, ye + cfg["noise"] * rng.standard_normal(ye.shape)), ye
    caps.append(Capability("shell", len(events) - 1, "regression", splits, private={"oracle": orc}))
    public_map = {k: v for k, v in f0spec.items() if k in ("kind", "dim")}
    if f0spec["kind"] == "relu":
        public_map["construction"] = "W ~ N(0, 1/d), b ~ N(0, 0.25), features relu(x W + b) plus a constant"
    return Episode(FAMILY, VERSION, cfg, int(seed), seed_role(seed), "regression", d, 1, 0, events, boundaries, caps,
                   regular_eval_points(len(events), cfg["n_eval_points"]),
                   protocol={"metrics": ["C", "D", "G"],
                             "variants": ["fixed", "zero_filled_expansion", "exact_backfill", "approximate_backfill",
                                          "protected_residual", "joint_retraining"],
                             "report": "phase-1 retention after phase 2; phase-2 + shell expressivity; growth and "
                                       "archive bytes"},
                   public_info={"in_dim": d, "out_dim": 1, "initial_feature_map": public_map},
                   private={"w": w, "b": b0, "U": U, "phi": phi, "a": a, "pairs": pairs, "alpha_hist": alpha,
                            "radii": [r1, r2, r3], "f0_ceiling": ceil,
                            "f0_ceiling_phase1_mean": float(np.mean([v for kk, v in ceil.items()
                                                                     if kk.startswith("phase1")])),
                            "f0_ceiling_phase2_mean": float(np.mean([v for kk, v in ceil.items()
                                                                     if kk.startswith("phase2")]))})
