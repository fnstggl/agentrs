"""Shared helpers for theory/checks. Every check prints lines of the form
    CHECK <result-id> | <description> | <measured> | <criterion> | PASS/FAIL
so that run_all.sh can collect them into RESULTS.md.  No GPU, <= 4 threads.
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np  # noqa: E402

_RESULTS = []


def torch_setup():
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    torch.set_default_dtype(torch.float64)
    return torch


def check(rid, desc, measured, criterion, ok):
    status = "PASS" if ok else "FAIL"
    if isinstance(measured, float):
        measured = f"{measured:.4g}"
    line = f"CHECK {rid} | {desc} | {measured} | {criterion} | {status}"
    print(line, flush=True)
    _RESULTS.append(ok)
    return ok


def info(msg):
    print(f"INFO  {msg}", flush=True)


def finish():
    n = len(_RESULTS)
    k = sum(bool(r) for r in _RESULTS)
    print(f"SUMMARY {k}/{n} checks passed", flush=True)
    sys.exit(0 if k == n else 1)


def rng(seed=0):
    return np.random.default_rng(seed)
