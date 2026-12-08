"""E-B3 — generalisation under protected updates (DIRECTIVE Part 5 §25 E-B3).

Hidden structure
----------------
A library of M fixed random nonlinear mechanisms g_m: R^d -> R^k (tanh networks, ``freq`` sets their roughness).
The global target is STATIONARY and conflict-free: f(x, c) = sum_m c_m g_m(x), where c is a sparse coefficient
vector (``k_active`` non-zeros, random signs and magnitudes in [0.5, 1.5]). The learner sees x_pub = [x, e] with the
task descriptor e = P c (``descriptor`` = "embedded": P a fixed random orthogonal M x M matrix, so e is an observable
objective specification but not a one-hot mechanism id; "onehot": e = c; "none": tasks are distinguished only by
their input region, so tasks sharing a region conflict — use only as a stress setting). The input space holds
``n_regions`` Gaussian blobs (centre in [-region_box, region_box]^d, std ``blob_std``); ``n_heldout_regions`` of them
are never trained. Of all k_active-subsets of mechanisms, ``n_heldout_combos`` are never trained (every mechanism
still appears in some trained combination).

Task t = (trained region r_t, trained combination with coefficients c_t); ``n_train`` samples, of which the first
``n_protected`` are designated *protected samples* (what an exact-protection method would store).

Splits per trained capability ``task_<t>`` (the scientific point is the GAP between them):
  protected       — the protected training samples themselves (overlap with training by design)
  dev_anchor/sealed — fresh samples from the task's own region and descriptor (old-task generalisation)
  boundary        — same descriptor, inputs on the 1.6-2.4 sigma shell of the task's blob (edge of the support)
  unseen_region   — same descriptor, inputs from a never-trained region (extrapolation)
Zero-shot capabilities ``novel_<j>`` (learned_at None): never-trained combinations on trained regions
  (dev_anchor/sealed), i.e. novel task compositions.
Oracle = noise-free f(x, c).

Difficulty knobs: d_x, out_dim, n_mech, k_active, freq, n_regions, n_heldout_regions, blob_std, region_box,
n_heldout_combos, n_tasks, n_train, n_protected, noise, descriptor.
"""
from __future__ import annotations

import itertools

import numpy as np

from ._common import TanhNet, random_orthogonal, shell_around
from .contract import Capability, Episode, Rngs, batch_events, regular_eval_points, resolve, seed_role

FAMILY, VERSION = "E-B3", "1"

DEFAULTS = dict(d_x=4, out_dim=2, n_mech=6, k_active=2, freq=1.5, n_regions=10, n_heldout_regions=2, blob_std=0.5,
                region_box=2.0, n_heldout_combos=4, n_tasks=30, n_train=64, n_protected=16, noise=0.02,
                descriptor="embedded", n_eval=96, batch=16, n_eval_points=16)

KNOBS = {
    "d_x": "input dimension", "out_dim": "output dimension k", "n_mech": "library size M",
    "k_active": "mechanisms per task", "freq": "roughness of the mechanisms",
    "n_regions": "input blobs (incl. held-out ones)", "n_heldout_regions": "blobs never trained (unseen_region)",
    "blob_std": "blob width (smaller = less coverage per task, larger boundary/unseen gap)",
    "region_box": "blob centres uniform in [-box, box]^d", "n_heldout_combos": "combinations never trained",
    "n_tasks": "trained tasks", "n_train": "samples per task", "n_protected": "protected samples per task",
    "noise": "target noise std", "descriptor": "'embedded' | 'onehot' | 'none' (see docstring)",
}

PRESETS = {"calib": {}, "full": dict(n_tasks=100, d_x=8, n_mech=10, n_regions=24, n_heldout_regions=4),
           "rough": dict(freq=3.0)}


def make(config: dict | None = None, seed: int = 0) -> Episode:
    cfg = resolve(DEFAULTS, config)
    R = Rngs(FAMILY, seed)
    rs, rtr = R("structure"), R("train")
    d, k, M = cfg["d_x"], cfg["out_dim"], cfg["n_mech"]
    mechs = [TanhNet(rs, d, k, 32, cfg["freq"]) for _ in range(M)]
    centres = rs.uniform(-cfg["region_box"], cfg["region_box"], (cfg["n_regions"], d))
    held_regions = list(range(cfg["n_regions"] - cfg["n_heldout_regions"], cfg["n_regions"]))
    train_regions = [r for r in range(cfg["n_regions"]) if r not in held_regions]
    combos = list(itertools.combinations(range(M), cfg["k_active"]))
    for _ in range(1000):                       # hold out combos while keeping every mechanism in a trained combo
        order = rs.permutation(len(combos))
        held = [combos[i] for i in order[:cfg["n_heldout_combos"]]]
        trained = [combos[i] for i in order[cfg["n_heldout_combos"]:]]
        if set(itertools.chain(*trained)) == set(range(M)):
            break
    P = random_orthogonal(rs, M)
    de = 0 if cfg["descriptor"] == "none" else M

    def coef(rng, combo):
        c = np.zeros(M)
        c[list(combo)] = rng.choice([-1.0, 1.0], len(combo)) * rng.uniform(0.5, 1.5, len(combo))
        return c

    def target(x, c):
        return sum(c[m] * mechs[m](x) for m in np.flatnonzero(c))

    def pub(x, c):
        if cfg["descriptor"] == "none":
            return x
        e = P @ c if cfg["descriptor"] == "embedded" else c
        return np.concatenate([x, np.repeat(e[None], len(x), 0)], 1)

    def blob(rng, r, n):
        return centres[r][None] + cfg["blob_std"] * rng.standard_normal((n, d))

    def split(rng, x, c):
        yc = target(x, c)
        return (pub(x, c), yc + cfg["noise"] * rng.standard_normal(yc.shape)), yc

    events, boundaries, caps = [], [], []
    rdev, rsea, rbd, run = R("dev_anchor"), R("sealed"), R("boundary"), R("unseen_region")
    ne = cfg["n_eval"]
    for t in range(cfg["n_tasks"]):
        r = int(rtr.choice(train_regions))
        combo = trained[int(rtr.integers(len(trained)))]
        c = coef(rtr, combo)
        x = blob(rtr, r, cfg["n_train"])
        yc = target(x, c)
        y = yc + cfg["noise"] * rtr.standard_normal(yc.shape)
        xp = pub(x, c)
        if t > 0:
            boundaries.append(len(events))
        events += batch_events(xp, y, cfg["batch"])
        npr = cfg["n_protected"]
        splits = {"protected": (xp[:npr].copy(), y[:npr].copy())}
        orc = {"protected": yc[:npr].copy()}
        for name, rng, xs in (("dev_anchor", rdev, lambda g: blob(g, r, ne)),
                              ("sealed", rsea, lambda g: blob(g, r, ne)),
                              ("boundary", rbd, lambda g: shell_around(g, centres[r], cfg["blob_std"], ne, 1.6, 2.4)),
                              ("unseen_region", run, lambda g: centres[g.choice(held_regions, ne)]
                               + cfg["blob_std"] * g.standard_normal((ne, d)))):
            splits[name], orc[name] = split(rng, xs(rng), c)
        caps.append(Capability(f"task_{t}", len(events) - 1, "regression", splits,
                               private={"oracle": orc, "region": r, "combo": list(combo), "coef": c.tolist()}))
    rn = R("novel")
    for j, combo in enumerate(held):
        c = coef(rn, combo)
        splits, orc = {}, {}
        for name, rng in (("dev_anchor", rdev), ("sealed", rsea)):
            x = centres[rng.choice(train_regions, ne)] + cfg["blob_std"] * rng.standard_normal((ne, d))
            splits[name], orc[name] = split(rng, x, c)
        caps.append(Capability(f"novel_{j}", None, "regression", splits,
                               private={"oracle": orc, "combo": list(combo), "coef": c.tolist(), "novel": True}))
    return Episode(FAMILY, VERSION, cfg, int(seed), seed_role(seed), "regression", d + de, k, 0, events, boundaries,
                   caps, regular_eval_points(len(events), cfg["n_eval_points"]),
                   protocol={"metrics": ["A", "B", "C", "G"],
                             "gap_report": "per capability: protected vs sealed vs boundary vs unseen_region scores",
                             "protected_split": "rows of the training stream; never counts as generalisation"},
                   public_info={"in_dim": d + de, "out_dim": k, "descriptor": cfg["descriptor"],
                                "x_layout": f"[x({d}), e({de})]"},
                   private={"centres": centres, "held_regions": held_regions, "trained_combos": trained,
                            "heldout_combos": held, "P": P,
                            "mechanisms": [m.params() for m in mechs]},
                   overlap_allowed_splits=["protected"])
