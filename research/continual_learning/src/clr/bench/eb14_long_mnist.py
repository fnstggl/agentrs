"""E-B14 — long-horizon permuted / rotated MNIST: up to 1,000 tasks x 1,000 examples (reviews/R8/PLAN.md §2, Q4).

Hidden structure
----------------
The per-task transforms (permutations / angles), task boundaries, recurrences and the digit draws.

Stream
------
Task t applies a seeded input transform T_t to MNIST digits and keeps the 10 digit labels (domain-incremental: one
10-way head, no task identity at test):
  transform="permute": T_t = a random pixel permutation (Goodfellow et al. 2013; Dohare et al. 2024's online
      permuted MNIST, the loss-of-plasticity setting);
  transform="rotate":  T_t = rotation by a random angle in [-max_angle, max_angle] (bilinear, rounded to uint8);
  transform="mixed":   each task is a permutation with probability p_permute, else a rotation.
Each task presents `n_train` training images drawn (seeded, without replacement within the task) from the fixed
55,000-image training split, in public events {"x": uint8 (b, 784), "y": int64 (b,)} of `batch` rows; images recur
across tasks under different transforms (1M examples from 55k digits at the full size).
Recurrence (recur_period > 0): every task t = k * recur_period (k >= 1) re-uses the transform of a uniformly drawn
earlier non-recurrent task, with fresh training images; it is its own capability tagged ``recurrence_of`` so
retention at re-entry (curve point 0) and re-acquisition speed can be compared with the original's acquisition.

Capabilities ``task_<t>`` for every task (or a stratified subsample when n_tasks > n_eval_caps), splits of the SAME
transform applied to evaluation digits:
  dev seeds: "sealed" = `n_eval` and "dev_anchor" = `n_anchor` disjoint validation digits per task (the official test
      set is never loaded);
  sealed seeds: "sealed" = `n_eval` official test digits per task (allow_test=True passed ONLY here),
      "dev_anchor" = `n_anchor` validation digits.
Raw evaluation digits identical to a training digit are dropped up front (none in MNIST's fixed split; counted in
``protocol["dropped_eval_rows"]``), so every split is row-disjoint from training.

Plasticity metrics (PLAN §6.4): the evaluator's fresh-learner reference (EvalConfig.fresh_reference) trains a FRESH
learner on each task's own events; metrics D report acquisition and its ratio to the fresh learner early / middle /
late in the stream. Evaluate every k segments (EvalConfig.eval_every_segments) and keep single_per_cap small: at 1,000
capabilities each evaluation row queries n_tasks x (n_eval + n_anchor) inputs.
"""
from __future__ import annotations

import numpy as np

from . import _imagedata as D
from .contract import Capability, Episode, Rngs, regular_eval_points, resolve, seed_role

FAMILY, VERSION = "E-B14", "1"

DEFAULTS = dict(n_tasks=1000, n_train=1000, transform="permute", p_permute=0.5, max_angle=180.0, batch=10,
                n_eval=100, n_anchor=20, recur_period=0, n_eval_caps=1000, n_eval_points=50)

KNOBS = {
    "n_tasks": "number of tasks (shifts)", "n_train": "training examples per task",
    "transform": "permute | rotate | mixed", "p_permute": "mixed: probability that a task is a permutation",
    "max_angle": "rotate: angles uniform in [-max_angle, max_angle] degrees", "batch": "rows per event",
    "n_eval": "sealed-split digits per task", "n_anchor": "dev_anchor digits per task",
    "recur_period": "0 = no recurrence; else every recur_period-th task re-uses an earlier task's transform",
    "n_eval_caps": "max capabilities materialised (stratified over time when n_tasks is larger)",
}

PRESETS = {"h1000": {}, "h1000_recur": dict(recur_period=100), "h1000_mixed": dict(transform="mixed"),
           "h100": dict(n_tasks=100), "calib": dict(n_tasks=200),
           "tiny": dict(n_tasks=4, n_train=40, n_eval=10, n_anchor=4)}


def _rotate(x: np.ndarray, angle: float) -> np.ndarray:
    from scipy import ndimage
    imgs = x.reshape(len(x), 28, 28).astype(np.float64)
    r = ndimage.rotate(imgs, angle, axes=(2, 1), reshape=False, order=1, mode="constant", cval=0.0)
    return np.clip(np.rint(r), 0, 255).astype(np.uint8).reshape(len(x), 784)


def make(config: dict | None = None, seed: int = 0) -> Episode:
    cfg = resolve(DEFAULTS, config)
    R = Rngs(FAMILY, seed)
    role = seed_role(seed)
    data = D.load("mnist", allow_test=(role == "sealed"))
    T = int(cfg["n_tasks"])
    rt, rtr, rrec = R("transforms"), R("train_draw"), R("recurrence")
    kinds, params, recur_of = [], [], []
    for t in range(T):
        if cfg["recur_period"] and t > 0 and t % int(cfg["recur_period"]) == 0:
            pool = [s for s in range(t) if recur_of[s] is None]
            src = int(pool[int(rrec.integers(0, len(pool)))])
            kinds.append(kinds[src])
            params.append(params[src])
            recur_of.append(src)
            continue
        if cfg["transform"] == "permute" or (cfg["transform"] == "mixed" and rt.random() < cfg["p_permute"]):
            kinds.append("permute")
            params.append(rt.permutation(784).astype(np.int16))
        elif cfg["transform"] in ("rotate", "mixed"):
            kinds.append("rotate")
            params.append(float(rt.uniform(-cfg["max_angle"], cfg["max_angle"])))
        else:
            raise ValueError(cfg["transform"])
        recur_of.append(None)

    def apply(t: int, x: np.ndarray) -> np.ndarray:
        if kinds[t] == "permute":
            return np.ascontiguousarray(x[:, params[t]])
        return _rotate(x, params[t])

    # capabilities: all tasks, or a stratified subsample (time bins + every recurrence)
    if T <= cfg["n_eval_caps"]:
        cap_tasks = set(range(T))
    else:
        rsel = R("cap_select")
        bins = np.array_split(np.arange(T), int(cfg["n_eval_caps"]))
        cap_tasks = {int(rsel.choice(b)) for b in bins} | {t for t in range(T) if recur_of[t] is not None}
    xtr, ytr = data["x_train"], data["y_train"]
    keep_val = D.clean_eval_pool(data["x_val"], xtr)
    val_idx = np.flatnonzero(keep_val)
    dropped = {"val": int((~keep_val).sum())}
    if role == "sealed":
        keep_te = D.clean_eval_pool(data["x_test"], np.concatenate([xtr, data["x_val"]]))
        te_idx = np.flatnonzero(keep_te)
        dropped["test"] = int((~keep_te).sum())
    rdev, rsea = R("dev_anchor"), R("sealed")
    ne, na, b = int(cfg["n_eval"]), int(cfg["n_anchor"]), int(cfg["batch"])
    events, boundaries, caps = [], [], []
    for t in range(T):
        idx = rtr.choice(len(xtr), int(cfg["n_train"]), replace=False)
        if t > 0:
            boundaries.append(len(events))
        X, Y = apply(t, xtr[idx]), ytr[idx].astype(np.int64)
        events += [{"x": X[s:s + b], "y": Y[s:s + b]} for s in range(0, len(idx), b)]
        if t not in cap_tasks:
            continue
        if role == "sealed":
            a_idx = rdev.choice(val_idx, na, replace=False)
            s_idx = rsea.choice(te_idx, ne, replace=False)
            sx, sy = data["x_test"][s_idx], data["y_test"][s_idx]
        else:
            both = rsea.choice(val_idx, ne + na, replace=False)
            s_idx, a_idx = both[:ne], both[ne:]
            sx, sy = data["x_val"][s_idx], data["y_val"][s_idx]
        splits = {"sealed": (apply(t, sx), sy.astype(np.int64)),
                  "dev_anchor": (apply(t, data["x_val"][a_idx]), data["y_val"][a_idx].astype(np.int64))}
        tags = {"task_index": t, "transform": kinds[t], "shift": t,
                "recurrence": recur_of[t] is not None, "recurrence_of": -1 if recur_of[t] is None else recur_of[t]}
        if kinds[t] == "rotate":
            tags["angle"] = float(params[t])
        caps.append(Capability(f"task_{t}", len(events) - 1, "classification", splits, n_classes=10,
                               private=tags))
    protocol = {"metrics": ["C", "D", "F", "M"], "setting": "domain-incremental (one 10-way head, no task id)",
                "plasticity": "acquisition vs FRESH learner per task (EvalConfig.fresh_reference), early/middle/late",
                "recurrences": [[t, s] for t, s in enumerate(recur_of) if s is not None],
                "eval_pool": "test" if role == "sealed" else "val", "dropped_eval_rows": dropped,
                "dataset_raw_sha256": {k: v for k, v in D.RAW_SHA256.items() if "ubyte" in k},
                "dataset_content_sha256": D.CONTENT_SHA256["mnist.npz"]}
    private = {"kinds": kinds, "angles": [p if k == "rotate" else None for k, p in zip(kinds, params)],
               "permutations": np.stack([p for k, p in zip(kinds, params) if k == "permute"])
               if "permute" in kinds else np.zeros((0, 784), np.int16), "recur_of": recur_of}
    return Episode(FAMILY, VERSION, cfg, int(seed), role, "classification", 784, 10, 10, events, boundaries, caps,
                   regular_eval_points(len(events), cfg["n_eval_points"]), protocol=protocol,
                   public_info={"in_dim": 784, "out_dim": 10, "kind": "classification",
                                "x_layout": "uint8 pixels 0-255, 28x28 row-major (transformed per task)"},
                   private=private)
