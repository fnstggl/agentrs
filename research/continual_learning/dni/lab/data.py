"""Dataset access for DNI discovery mode and the R8 families (CIFAR-100, MNIST), as uint8 arrays.

Safety: the raw files are downloaded, untrusted data. They are checked against the publishers' md5 sums (the values
torchvision pins) before use. The CIFAR python pickles are opened with a RESTRICTED unpickler that only reconstructs
numpy arrays / dtypes and plain containers, so a tampered pickle cannot execute code. Extracted arrays are cached as
.npz (no pickle) next to the raw files. data/ is gitignored.

Splits (fixed, public, seed-independent):
  train  = official training set minus a validation hold-out (CIFAR-100: the last 50 of each class's 500 images in a
           fixed permutation; MNIST: 5,000 images by a fixed permutation)
  val    = that hold-out: the ONLY evaluation data discovery mode may use
  test   = the official test set: confirmation mode only (evalx sealed cells). ``load(..., allow_test=True)`` must be
           passed explicitly; discovery code must never do that.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import os
import pickle
import tarfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "data", "raw")
CACHE = os.path.join(ROOT, "data")
MD5 = {"cifar-100-python.tar.gz": "eb9058c3a382ffc7106e4002c42a8d85",
       "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
       "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
       "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
       "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c"}


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _check(name: str) -> str:
    p = os.path.join(RAW, name)
    if not os.path.exists(p):
        raise FileNotFoundError(f"{p} missing (download the public dataset into data/raw first)")
    got = _md5(p)
    if got != MD5[name]:
        raise RuntimeError(f"{name}: md5 {got} != published {MD5[name]} — refusing to use it")
    return p


class _NumpyOnlyUnpickler(pickle.Unpickler):
    _OK = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
           ("numpy", "ndarray"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar"),
           ("numpy._core.multiarray", "scalar"), ("_codecs", "encode")}

    def find_class(self, module, name):
        if (module, name) in self._OK:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing to load {module}.{name} from a downloaded pickle")


def _cifar100_arrays() -> dict:
    out_p = os.path.join(CACHE, "cifar100.npz")
    if os.path.exists(out_p):
        z = np.load(out_p)
        return {k: z[k] for k in z.files}
    tar_p = _check("cifar-100-python.tar.gz")
    arr = {}
    with tarfile.open(tar_p, "r:gz") as tf:
        for split in ("train", "test"):
            m = tf.getmember(f"cifar-100-python/{split}")
            d = _NumpyOnlyUnpickler(io.BytesIO(tf.extractfile(m).read()), encoding="bytes").load()
            arr[f"x_{split}"] = np.asarray(d[b"data"], np.uint8)                   # (n, 3072), CHW row-major
            arr[f"y_{split}"] = np.asarray(d[b"fine_labels"], np.int64)
            arr[f"coarse_{split}"] = np.asarray(d[b"coarse_labels"], np.int64)
    np.savez(out_p, **arr)
    return arr


def _idx(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        b = f.read()
    ndim = b[3]
    shape = tuple(int.from_bytes(b[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim))
    return np.frombuffer(b, np.uint8, offset=4 + 4 * ndim).reshape(shape)


def _mnist_arrays() -> dict:
    out_p = os.path.join(CACHE, "mnist.npz")
    if os.path.exists(out_p):
        z = np.load(out_p)
        return {k: z[k] for k in z.files}
    arr = {"x_train": _idx(_check("train-images-idx3-ubyte.gz")).reshape(-1, 784).copy(),
           "y_train": _idx(_check("train-labels-idx1-ubyte.gz")).astype(np.int64),
           "x_test": _idx(_check("t10k-images-idx3-ubyte.gz")).reshape(-1, 784).copy(),
           "y_test": _idx(_check("t10k-labels-idx1-ubyte.gz")).astype(np.int64)}
    np.savez(out_p, **arr)
    return arr


def load(name: str, allow_test: bool = False) -> dict:
    """{'x_train','y_train','x_val','y_val'[, 'x_test','y_test']} as uint8 / int64 arrays (images flattened:
    CIFAR (n, 3072) in CHW order, MNIST (n, 784)). The validation hold-out is fixed and public."""
    if name == "cifar100":
        a = _cifar100_arrays()
        y = a["y_train"]
        perm = np.random.default_rng(20261210).permutation(len(y))
        val = np.zeros(len(y), bool)
        for c in range(100):
            idx = perm[y[perm] == c]
            val[idx[-50:]] = True
    elif name == "mnist":
        a = _mnist_arrays()
        perm = np.random.default_rng(20261210).permutation(len(a["y_train"]))
        val = np.zeros(len(perm), bool)
        val[perm[-5000:]] = True
    else:
        raise KeyError(name)
    out = {"x_train": a["x_train"][~val], "y_train": a["y_train"][~val],
           "x_val": a["x_train"][val], "y_val": a["y_train"][val]}
    if name == "cifar100":
        out["coarse_train"], out["coarse_val"] = a["coarse_train"][~val], a["coarse_train"][val]
    if allow_test:
        out["x_test"], out["y_test"] = a["x_test"], a["y_test"]
        if name == "cifar100":
            out["coarse_test"] = a["coarse_test"]
    return out
