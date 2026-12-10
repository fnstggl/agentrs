"""E-B15 — E-B13's Split CIFAR-100 stream on FROZEN CLIP ViT-B/32 image features (reviews/R8/PLAN.md §2, Q2).

Exactly the tasks, classes, training images (order, epochs, batches) and evaluation images of E-B13 for the same
seed (``eb13_split_cifar.select``), with every image replaced by its 512-d CLIP ViT-B/32 ``image_embeds`` (float32,
not normalised) precomputed ONCE by ``clr.bench.clip_features`` from the read-only shared Hugging Face snapshot and
stored in data/clip_vitb32_cifar100.npz (content sha256 pinned in ``clr.bench._imagedata.CONTENT_SHA256``; the model
file's sha256 is stored inside the npz). E-B15 vs E-B13 isolates what learning the representation costs (or buys).
Dev seeds use only the validation features; sealed seeds alone touch the test-set features.

Hidden structure: as E-B13 (class order, task boundaries, task-to-class map are evaluator-only).
"""
from __future__ import annotations

import numpy as np

from . import _imagedata as D
from .contract import Episode, resolve
from .eb13_split_cifar import DEFAULTS as _B13_DEFAULTS
from .eb13_split_cifar import KNOBS as _B13_KNOBS
from .eb13_split_cifar import build_episode, select

FAMILY, VERSION = "E-B15", "1"
FEATURES = "clip_vitb32_cifar100.npz"

DEFAULTS = dict(_B13_DEFAULTS)
KNOBS = dict(_B13_KNOBS)                   # identical knobs and selection as E-B13 for the same seed
PRESETS = {"main": {}, "calib": {}, "small": dict(n_tasks=5, train_per_class=200),
           "tiny": dict(n_tasks=2, classes_per_task=5, train_per_class=20, n_anchor_per_class=2,
                        n_sealed_per_class=6)}


def make(config: dict | None = None, seed: int = 0) -> Episode:
    cfg = resolve(DEFAULTS, config)
    sel = select(cfg, seed)
    feats = D.load_npz(FEATURES, with_test=(sel["role"] == "sealed"))
    data = sel["data"]

    def xmap(pool, idx):
        if pool == "test":
            if sel["role"] != "sealed":
                raise RuntimeError("test features are for sealed seeds only")
            return np.ascontiguousarray(feats["f_test"][data["idx_test"][idx]])
        return np.ascontiguousarray(feats["f_train"][data[f"idx_{pool}"][idx]])

    return build_episode(FAMILY, VERSION, cfg, seed, sel, xmap, 512,
                         public_info={"in_dim": 512, "out_dim": 100, "kind": "classification",
                                      "x_layout": "float32 CLIP ViT-B/32 image_embeds (512-d, unnormalised)"},
                         protocol_extra={"features": FEATURES, "features_content_sha256": D.CONTENT_SHA256[FEATURES],
                                         "features_train_content_sha256": D.TRAIN_SHA256[FEATURES],
                                         "features_file_sha256": D.CLIP_FEATURES_FILE_SHA256,
                                         "clip_model_safetensors_sha256": D.CLIP_MODEL_SAFETENSORS_SHA256,
                                         "base_family": "E-B13"})
