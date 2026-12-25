"""Bounded worker processes. Every candidate program is evaluated in a child process with address-space and CPU limits."""
from __future__ import annotations

import multiprocessing as mp
import os
import resource
import traceback

NPROC = int(os.environ.get("DISCOVERY_PROCS", "4"))
MEM = 5 * 2 ** 30


def _init(cpu_s):
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    resource.setrlimit(resource.RLIMIT_AS, (MEM, MEM))
    if cpu_s:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 30))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    import warnings
    warnings.filterwarnings("ignore")


def _call(a):
    f, args, kw = a
    try:
        return True, f(*args, **kw)
    except Exception as e:                                                     # a failed branch is an outcome, not a crash of the driver
        return False, f"{type(e).__name__}: {e} | {traceback.format_exc(limit=3)[-600:]}"


_POOL = None


def shutdown():
    global _POOL
    if _POOL is not None:
        _POOL.terminate()
        _POOL = None


def pmap(f, jobs, chunk=1, nproc=None, cpu_s=0, **kw):
    """Ordered results of f(*job, **kw); failures come back as (False, message). Without a CPU limit one pool is kept, so that workers reuse cached worlds."""
    global _POOL
    jobs = [(f, j if isinstance(j, tuple) else (j,), kw) for j in jobs]
    n = min(nproc or NPROC, max(1, len(jobs)))
    if n == 1 or os.environ.get("DISCOVERY_SERIAL"):
        return [_call(j) for j in jobs]
    if cpu_s or nproc:
        with mp.get_context("fork").Pool(n, _init, (cpu_s,)) as p:
            return p.map(_call, jobs, chunksize=chunk)
    if _POOL is None:
        _POOL = mp.get_context("fork").Pool(NPROC, _init, (0,), maxtasksperchild=400)
    return _POOL.map(_call, jobs, chunksize=chunk)
