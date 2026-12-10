"""E-B13 — Split CIFAR-100, class-incremental, features learned from scratch (reviews/R8/PLAN.md §2).

Hidden structure
----------------
The class order (which 5 classes form which task, in what order), the task boundaries and the task-to-class map;
the images themselves are the public CIFAR-100 images (for sealed seeds the test images are public too: what is
sealed is the seeded task construction, PLAN §2).

Stream
------
The seed draws a permutation of the 100 fine classes; task k (k = 0 .. n_tasks-1) holds classes
order[k*cpt : (k+1)*cpt] (cpt = classes_per_task, default 20 x 5). Each task presents `train_per_class` training
images per class (default all 450 of the fixed training split; a seeded subsample otherwise), shuffled within the
task, `epochs` passes (default 1: online), in public events {"x": uint8 (b, 3072) CHW row-major, "y": int64 (b,)} of
`batch` rows (default 10). No task identity, boundaries or class lists are public; a single head over 100 classes is
scored (class-incremental). The task-incremental read-out (argmax inside the task's own classes) is a DIAGNOSTIC
computed offline from the stored outputs with ``protocol["task_classes"]`` (evaluator-only).

Capabilities ``task_<k>`` (learned_at = last training event of task k), splits:
  dev seeds (0 <= seed < 2^31): "dev_anchor" = the first `n_anchor_per_class` validation images of each class,
      "sealed" = the remaining validation images (the official test set is never loaded);
  sealed seeds (2^32 <= seed < 2^62): "sealed" = the official test images of the task's classes (allow_test=True is
      passed ONLY here), "dev_anchor" = `n_anchor_per_class` validation images per class.
Evaluation rows whose exact bytes occur in the training split (3 CIFAR-100 validation images; test duplicates are
dropped the same way at generation time) or repeat inside the pool are dropped (``protocol["dropped_eval_rows"]``),
so every split is row-disjoint from training (clr.bench.contract.check_splits).

Data: md5-checked publisher archives, content-verified caches (clr.bench._imagedata). E-B15 uses exactly the same
task / class / image selection for the same seed, on frozen CLIP ViT-B/32 features.
"""
from __future__ import annotations

import numpy as np

from . import _imagedata as D
from .contract import Capability, Episode, Rngs, regular_eval_points, resolve, seed_role

FAMILY, VERSION = "E-B13", "1"

DEFAULTS = dict(n_tasks=20, classes_per_task=5, train_per_class=450, epochs=1, batch=10, n_anchor_per_class=10,
                n_sealed_per_class=0, n_eval_points=40)

KNOBS = {
    "n_tasks": "number of tasks (n_tasks * classes_per_task <= 100)",
    "classes_per_task": "classes per task",
    "train_per_class": "training images per class (<= 450; seeded subsample below that)",
    "epochs": "passes over each task's data before the next task (1 = online)",
    "batch": "rows per public training event",
    "n_anchor_per_class": "validation images per class in the dev_anchor split",
    "n_sealed_per_class": "cap on sealed-split images per class (0 = all available)",
}

PRESETS = {"main": {}, "calib": {}, "small": dict(n_tasks=5, train_per_class=200),
           "tiny": dict(n_tasks=2, classes_per_task=5, train_per_class=20, n_anchor_per_class=2,
                        n_sealed_per_class=6)}


def select(cfg: dict, seed: int) -> dict:
    """Seeded selection shared by E-B13 and E-B15: class order, training rows per task (indices into the training
    split, in presentation order incl. epochs), evaluation rows per task and split. Returns indices only."""
    R = Rngs("E-B13", seed)                              # E-B15 deliberately uses E-B13's streams (same tasks)
    role = seed_role(seed)
    data = D.load("cifar100", allow_test=(role == "sealed"))
    T, cpt = int(cfg["n_tasks"]), int(cfg["classes_per_task"])
    if T * cpt > 100:
        raise ValueError("n_tasks * classes_per_task must be <= 100")
    order = R("class_order").permutation(100)[:T * cpt]
    tasks = [sorted(int(c) for c in order[k * cpt:(k + 1) * cpt]) for k in range(T)]
    rsub, rord = R("train_subsample"), R("train_order")
    ytr = data["y_train"]
    train_rows = []
    for cls in tasks:
        rows = []
        for c in cls:
            idx = np.flatnonzero(ytr == c)
            if cfg["train_per_class"] < len(idx):
                idx = np.sort(rsub.choice(idx, int(cfg["train_per_class"]), replace=False))
            rows.append(idx)
        rows = np.concatenate(rows)
        train_rows.append(np.concatenate([rows[rord.permutation(len(rows))] for _ in range(int(cfg["epochs"]))]))
    keep_val = D.clean_eval_pool(data["x_val"], data["x_train"])
    pools = {"val": (data["y_val"], keep_val)}
    if role == "sealed":
        # test rows duplicating a training OR validation image are dropped (sealed / dev_anchor stay disjoint)
        pools["test"] = (data["y_test"], D.clean_eval_pool(data["x_test"],
                                                           np.concatenate([data["x_train"], data["x_val"]])))
    na, ns = int(cfg["n_anchor_per_class"]), int(cfg["n_sealed_per_class"])
    eval_rows = []
    for cls in tasks:
        sp: dict = {"dev_anchor": [], "sealed": []}
        for c in cls:
            yv, kv = pools["val"]
            v = np.flatnonzero((yv == c) & kv)
            sp["dev_anchor"].append(("val", v[:na]))
            if role == "sealed":
                yt, kt = pools["test"]
                t = np.flatnonzero((yt == c) & kt)
                sp["sealed"].append(("test", t[:ns] if ns else t))
            else:
                sp["sealed"].append(("val", v[na:na + ns] if ns else v[na:]))
        eval_rows.append(sp)
    dropped = {"val": int((~keep_val).sum())}
    if role == "sealed":
        dropped["test"] = int((~pools["test"][1]).sum())
    return {"role": role, "data": data, "tasks": tasks, "train_rows": train_rows, "eval_rows": eval_rows,
            "dropped": dropped, "class_order": [int(c) for c in order]}


def build_episode(family: str, version: str, cfg: dict, seed: int, sel: dict, xmap, in_dim: int,
                  public_info: dict, protocol_extra: dict) -> Episode:
    """xmap(pool, idx) -> public inputs for rows `idx` of pool "train" | "val" | "test"."""
    data = sel["data"]
    b = int(cfg["batch"])
    events, boundaries, caps = [], [], []
    for k, rows in enumerate(sel["train_rows"]):
        if k > 0:
            boundaries.append(len(events))
        X, Y = xmap("train", rows), data["y_train"][rows].astype(np.int64)
        events += [{"x": X[s:s + b], "y": Y[s:s + b]} for s in range(0, len(rows), b)]
        splits = {}
        for name, parts in sel["eval_rows"][k].items():
            xs = [xmap(pool, idx) for pool, idx in parts]
            ys = [data[f"y_{pool}"][idx].astype(np.int64) for pool, idx in parts]
            splits[name] = (np.concatenate(xs), np.concatenate(ys))
        caps.append(Capability(f"task_{k}", len(events) - 1, "classification", splits, n_classes=100,
                               private={"classes": list(sel["tasks"][k]), "task_index": k,
                                        "eval_pool": "test" if sel["role"] == "sealed" else "val"}))
    protocol = {"metrics": ["C", "D", "G", "M"], "setting": "class-incremental (single 100-way head, no task id)",
                "task_classes": [list(c) for c in sel["tasks"]],
                "task_incremental_readout": "diagnostic: argmax restricted to protocol.task_classes[k], offline "
                                            "from items.npz outputs",
                "eval_pool": "test" if sel["role"] == "sealed" else "val",
                "dropped_eval_rows": sel["dropped"], "dataset_raw_sha256": D.RAW_SHA256["cifar-100-python.tar.gz"],
                "dataset_content_sha256": D.CONTENT_SHA256["cifar100.npz"], **protocol_extra}
    return Episode(family, version, cfg, int(seed), sel["role"], "classification", in_dim, 100, 100, events,
                   boundaries, caps, regular_eval_points(len(events), cfg["n_eval_points"]), protocol=protocol,
                   public_info=public_info, private={"class_order": sel["class_order"]})


def make(config: dict | None = None, seed: int = 0) -> Episode:
    cfg = resolve(DEFAULTS, config)
    sel = select(cfg, seed)
    data = sel["data"]

    def xmap(pool, idx):
        return np.ascontiguousarray(data[f"x_{pool}"][idx])

    return build_episode(FAMILY, VERSION, cfg, seed, sel, xmap, 3072,
                         public_info={"in_dim": 3072, "out_dim": 100, "kind": "classification",
                                      "x_layout": "uint8 pixels 0-255, CHW 3x32x32 row-major (learner kwarg "
                                                  "x_shape=[3,32,32])"},
                         protocol_extra={})
