"""Fixed public image datasets for the R8 families (E-B13 / E-B14 / E-B15), integrity-checked.

The arrays come from the md5-checked caches written by ``dni/lab/data.py`` (data/cifar100.npz, data/mnist.npz;
data/ is gitignored). This module re-derives the SAME fixed train / validation split (tested against dni.lab.data)
and additionally returns the official row indices, which E-B15 needs to look up precomputed CLIP features.

Integrity: the CONTENT of every array (dtype, shape, bytes) is hashed and compared with the digests pinned below
(robust to zip-container differences of a rebuilt cache); the publishers' archive sha256 values are recorded too.
The official test sets are returned only with ``allow_test=True``, which only sealed-seed episodes pass
(reviews/R8 brief: dev seeds evaluate on the validation split).
"""
from __future__ import annotations

import hashlib
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DATA = os.path.join(ROOT, "data")
SPLIT_SEED = 20261210                     # dni/lab/data.py's fixed validation permutation

RAW_SHA256 = {                            # publishers' archives (data/raw/), md5 also checked by dni/lab/data.py
    "cifar-100-python.tar.gz": "85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7",
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}
# sha256 over (name, dtype, shape, bytes) of every array in the cache, sorted by name (see content_digest): checked
# when the official test arrays are needed (sealed seeds), which reads every array of the cache
CONTENT_SHA256 = {
    "cifar100.npz": "5f26d00beb1bbb3476e6ef9d3a1098506144cb51daf93a7cc4533261a0e80d3b",
    "mnist.npz": "89740cf6bfd5e4d1ce431956da4cba32e81996e9e2596868fa15e21f85f4a3e6",
    "clip_vitb32_cifar100.npz": "8736381ce1d15da7ed15d14642b03385beff23b687a85650fbdde8e10926a112",
}
# per-array digests of the TRAINING arrays only: dev seeds load and verify these without reading any test array
TRAIN_KEYS = {"cifar100.npz": ("x_train", "y_train"), "mnist.npz": ("x_train", "y_train"),
              "clip_vitb32_cifar100.npz": ("f_train",)}
TRAIN_SHA256 = {"cifar100.npz": "3222bc7bf413f90ce34da1cb488842db86ac9b71fa0461544bcc9f00e4feb5fb",
                "mnist.npz": "34126c4c25301fec49bdcb2d0b6c13774a01f1b710a03a99d0f91144d0fc9435",
                "clip_vitb32_cifar100.npz": "23382820f7eaf154880e8dfca63c8a214ea47e8e11e98560e447bea97a561ef1"}
# file sha256 of data/clip_vitb32_cifar100.npz as merged on 2026-12-10 (clr.bench.clip_features merge) and of the
# CLIP ViT-B/32 model.safetensors it was computed with (also stored inside the npz)
CLIP_FEATURES_FILE_SHA256 = "2d1c06cae0d0f6c3240288e6b07645ba79bfe4845d2c7e3eabab86dc12cfa3cf"
CLIP_MODEL_SAFETENSORS_SHA256 = "99d28a652e6ec46629ab7047a0ac82c69b1fe11e0ce672c43af65d3a9a3fc05d"
_CACHE: dict = {}


def content_digest(arrs: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(arrs):
        a = np.ascontiguousarray(arrs[k])
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def load_npz(name: str, with_test: bool = False, verify: bool = True) -> dict:
    """Arrays of data/<name> (cached per process). with_test=False reads ONLY the training arrays (TRAIN_KEYS) and
    verifies them against TRAIN_SHA256; with_test=True reads every array and verifies CONTENT_SHA256."""
    key = (name, with_test)
    if key in _CACHE:
        return _CACHE[key]
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} missing: build it first (dni/lab/data.py; clr.bench.clip_features for CLIP)")
    z = np.load(p, allow_pickle=False)
    keys = list(z.files) if with_test else [k for k in z.files if k in TRAIN_KEYS[name]]
    arrs = {k: z[k] for k in keys}
    want = CONTENT_SHA256.get(name) if with_test else TRAIN_SHA256.get(name)
    if verify and want is not None:
        got = content_digest(arrs)
        if got != want:
            raise RuntimeError(f"{name}: content sha256 {got} != pinned {want} - refusing to use it")
    _CACHE[key] = arrs
    return arrs


def val_mask(name: str, y_train_official: np.ndarray) -> np.ndarray:
    """The fixed validation hold-out of dni/lab/data.py (boolean over the OFFICIAL training rows)."""
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(y_train_official))
    m = np.zeros(len(y_train_official), bool)
    if name == "cifar100":
        for c in range(100):
            idx = perm[y_train_official[perm] == c]
            m[idx[-50:]] = True
    elif name == "mnist":
        m[perm[-5000:]] = True
    else:
        raise KeyError(name)
    return m


def load(name: str, allow_test: bool = False) -> dict:
    """{'x_train','y_train','idx_train','x_val','y_val','idx_val'[, 'x_test','y_test','idx_test']}: uint8 images
    (CIFAR (n, 3072) CHW row-major; MNIST (n, 784)), int64 labels, official row indices."""
    a = load_npz(f"{name}.npz", with_test=allow_test)
    m = val_mask(name, a["y_train"])
    idx = np.arange(len(m))
    out = {"x_train": a["x_train"][~m], "y_train": a["y_train"][~m], "idx_train": idx[~m],
           "x_val": a["x_train"][m], "y_val": a["y_train"][m], "idx_val": idx[m]}
    if allow_test:
        out.update(x_test=a["x_test"], y_test=a["y_test"], idx_test=np.arange(len(a["y_test"])))
    return out


def row_keys(x: np.ndarray) -> list:
    a = np.ascontiguousarray(x).reshape(len(x), -1)
    return [hashlib.blake2b(a[i].tobytes(), digest_size=16).digest() for i in range(len(a))]


def clean_eval_pool(x_eval: np.ndarray, x_train: np.ndarray) -> np.ndarray:
    """Boolean keep-mask over evaluation rows: drop rows whose exact bytes occur in the training split, and later
    exact repeats inside the pool (so every split is row-disjoint from training and from every other split)."""
    tr = set(row_keys(x_train))
    seen: set = set()
    keep = np.ones(len(x_eval), bool)
    for i, k in enumerate(row_keys(x_eval)):
        if k in tr or k in seen:
            keep[i] = False
        seen.add(k)
    return keep
