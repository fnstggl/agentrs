"""E-B1 — exact compatible learning with known intrinsic rank (DIRECTIVE Part 5 §25 E-B1).

Hidden structure (evaluator-only, ``Episode.private``)
------------------------------------------------------
One global linear map y = W*^T x (W* in R^{d x k}, entries N(0, 1/d)); the stream is fully COMPATIBLE: every task
obeys the same W*, so a learner that solves the cumulative least-squares problem exactly never needs to trade one
task against another. Inputs live in a hidden orthonormal basis Q (d x d). Task t draws x = sum_i sqrt(e_i) s_i q_i,
s ~ N(0, 1), over its direction set D_t = (new directions introduced by t) + (``reuse_dims`` directions introduced
by earlier tasks). The cumulative intrinsic rank after task t is |union D_<=t| (recorded per boundary in
``private["rank_after_task"]``) and the final rank is ``private["total_rank"]`` < d.

Energies e_i of the ordinary directions are log-uniform in [1/energy_spread, 1] (input condition number up to
``energy_spread``). The last ``n_low_tasks`` tasks are LATE LOW-ENERGY tasks: each introduces ``low_dims`` brand-new
directions with energy ``low_energy`` (default 1e-6: standard deviation 1e-3) and nothing else, so their per-task score
isolates whether the learner acquired a direction that is (i) independent of everything seen before, (ii) tiny
relative to the accumulated input energy and (iii) late. Rank-threshold expansion (hard ICL) and ridge shrinkage both
tend to discard such directions; an exact cumulative least-squares solution recovers them exactly when noise = 0.

Capabilities: ``task_<t>`` (dev_anchor / sealed: fresh draws from task t's distribution; ``unit_probe``: unit-energy
draws over t's NEW directions, i.e. the same capability at full scale) and ``span`` (learned at the last event:
unit-energy draws over the whole final span — exactness of the learned map on the identifiable subspace).
Inputs outside the final span are unidentifiable for every learner and are not evaluated.

Difficulty knobs: d_in, out_dim, n_tasks, new_dims, reuse_dims, energy_spread, n_low_tasks, low_dims, low_energy,
noise (0 = exact regime), n_train, batch. Ground-truth oracle = W*^T x (noise-free).
"""
from __future__ import annotations

import numpy as np

from ._common import random_orthogonal
from .contract import Capability, Episode, Rngs, batch_events, regular_eval_points, resolve, seed_role

FAMILY, VERSION = "E-B1", "1"

DEFAULTS = dict(d_in=64, out_dim=3, n_tasks=30, new_dims=2, reuse_dims=2, energy_spread=100.0, n_low_tasks=6,
                low_dims=1, low_energy=1e-6, noise=0.0, n_train=48, n_eval=128, batch=16, n_eval_points=16)

KNOBS = {
    "d_in": "ambient input dimension d (must exceed the final rank)",
    "out_dim": "outputs k of W*",
    "n_tasks": "number of tasks (the last n_low_tasks of them are low-energy tasks)",
    "new_dims": "new independent directions introduced by each ordinary task",
    "reuse_dims": "previously introduced directions re-used by each ordinary task (compatibility, overlap)",
    "energy_spread": "ordinary direction energies log-uniform in [1/energy_spread, 1] (conditioning)",
    "n_low_tasks": "late low-energy tasks at the end of the stream",
    "low_dims": "new directions per low-energy task",
    "low_energy": "variance of the low-energy directions. Dev seed 100, RF ridge D=512: 1e-4 is still learned at "
                  "lam=1e-3; 1e-6 (default) is lost for every lam in {1e-3, 0.1, 10} while ordinary tasks stay at "
                  "R^2 ~ 1; 1e-8 stresses float64 rank decisions",
    "noise": "target noise std (0 = exact regime; > 0 makes low-energy directions statistically hard)",
    "n_train": "training samples per task", "n_eval": "samples per evaluation split", "batch": "rows per event",
}

PRESETS = {
    "calib": {},
    "full": dict(d_in=256, out_dim=4, n_tasks=200, new_dims=1, reuse_dims=4, n_low_tasks=20, low_energy=1e-8,
                 energy_spread=1e3, n_train=32),
    "hard_noise": dict(noise=0.01, low_energy=1e-4),
    "easy_low": dict(low_energy=1e-4),
}


def make(config: dict | None = None, seed: int = 0) -> Episode:
    cfg = resolve(DEFAULTS, config)
    R = Rngs(FAMILY, seed)
    rs, rtr, rdev, rsea, rprobe = R("structure"), R("train"), R("dev_anchor"), R("sealed"), R("unit_probe")
    d, k = cfg["d_in"], cfg["out_dim"]
    n_ord = cfg["n_tasks"] - cfg["n_low_tasks"]
    total_rank = n_ord * cfg["new_dims"] + cfg["n_low_tasks"] * cfg["low_dims"]
    if total_rank > d:
        raise ValueError(f"final rank {total_rank} exceeds d_in {d}")
    Q = random_orthogonal(rs, d)
    W = rs.standard_normal((d, k)) / np.sqrt(d)
    energy = np.exp(rs.uniform(-np.log(cfg["energy_spread"]), 0.0, d))
    next_dir = 0
    task_dirs, task_new = [], []
    for t in range(cfg["n_tasks"]):
        low = t >= n_ord
        nd = cfg["low_dims"] if low else cfg["new_dims"]
        new = list(range(next_dir, next_dir + nd))
        next_dir += nd
        if low:
            for i in new:
                energy[i] = cfg["low_energy"]
            dirs = new
        else:
            old = [i for i in range(next_dir - nd) if energy[i] != cfg["low_energy"]]
            reuse = sorted(rs.choice(old, min(cfg["reuse_dims"], len(old)), replace=False).tolist()) if old else []
            dirs = new + reuse
        task_dirs.append(dirs)
        task_new.append(new)

    def draw(rng, dirs, n, unit=False):
        s = rng.standard_normal((n, len(dirs)))
        scale = np.ones(len(dirs)) if unit else np.sqrt(energy[dirs])
        x = (s * scale[None]) @ Q[:, dirs].T
        return x, x @ W

    events, boundaries, caps = [], [], []
    rank_after, seen = [], set()
    for t in range(cfg["n_tasks"]):
        x, yc = draw(rtr, task_dirs[t], cfg["n_train"])
        y = yc + cfg["noise"] * rtr.standard_normal(yc.shape)
        if t > 0:
            boundaries.append(len(events))
        events += batch_events(x, y, cfg["batch"])
        seen |= set(task_dirs[t])
        rank_after.append(len(seen))
        splits, oracle = {}, {}
        for name, rng, unit, dirs in (("dev_anchor", rdev, False, task_dirs[t]), ("sealed", rsea, False, task_dirs[t]),
                                      ("unit_probe", rprobe, True, task_new[t])):
            xe, ye = draw(rng, dirs, cfg["n_eval"], unit)
            splits[name] = (xe, ye + (cfg["noise"] * rng.standard_normal(ye.shape) if name != "unit_probe" else 0))
            oracle[name] = ye
        caps.append(Capability(f"task_{t}", len(events) - 1, "regression", splits,
                               private={"oracle": oracle, "directions": task_dirs[t], "new_directions": task_new[t],
                                        "low_energy_task": t >= n_ord, "rank_after": len(seen)}))
    all_dirs = sorted(seen)
    sp, orc = {}, {}
    for name, rng in (("dev_anchor", R("span_dev")), ("sealed", R("span_sealed"))):
        xe, ye = draw(rng, all_dirs, cfg["n_eval"], unit=True)
        sp[name], orc[name] = (xe, ye), ye
    caps.append(Capability("span", len(events) - 1, "regression", sp, private={"oracle": orc}))
    return Episode(FAMILY, VERSION, cfg, int(seed), seed_role(seed), "regression", d, k, 0, events, boundaries, caps,
                   regular_eval_points(len(events), cfg["n_eval_points"]),
                   protocol={"metrics": ["C", "D", "B"],
                             "exactness_reference": "minimum-norm least squares on all data",
                             "rank_diagnostic": "compare learner diagnostics()['rank'] with private rank_after_task"},
                   public_info={"in_dim": d, "out_dim": k},
                   private={"W_star": W, "Q": Q, "energy": energy, "task_directions": task_dirs,
                            "rank_after_task": rank_after, "total_rank": total_rank,
                            "low_energy_tasks": list(range(n_ord, cfg["n_tasks"]))})
