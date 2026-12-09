"""REHAB-C-VERIFY shared helpers (reviewer code; never imports REHAB-C's analysis scripts or ckit).

Paths, atomic JSON, resumable cells with DONE / FAILED markers, an in-process learner handle that passes every payload
through a pickle round-trip (the agent never holds references to evaluator objects), and my own statistics.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import platform
import sys
import time
import traceback
from typing import Any, Callable, Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))      # research/continual_learning
OUT_ROOT = os.path.join(ROOT, "results", "cam_rehab", "VERIFY-C")
EXPERIMENTS = os.path.join(ROOT, "experiments")
VC_REGISTRY = os.path.join(EXPERIMENTS, "CAM-REHAB-VC", "REGISTRY.jsonl")
REHABC_RESULTS = os.path.join(ROOT, "results", "cam_rehab", "C")

# read-only import paths (the system under test): REHAB-A common copy, REHAB-B, REHAB-C package, clr
for p in (os.path.join(ROOT, "cam_rehab", "common"), os.path.join(ROOT, "src"), os.path.join(ROOT, "cam_rehab", "C"),
          os.path.join(ROOT, "cam_rehab", "B"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)


def atomic_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, default=_jdefault)
    os.replace(tmp, path)


def _jdefault(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def env_info() -> dict:
    import scipy
    import torch
    return {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "torch": torch.__version__, "affinity": sorted(os.sched_getaffinity(0)),
            "omp": os.environ.get("OMP_NUM_THREADS"), "torch_threads": torch.get_num_threads(),
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def file_sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def code_digest(paths: List[str]) -> Dict[str, str]:
    out = {}
    for base in paths:
        d = os.path.join(ROOT, base)
        for f in sorted(os.listdir(d)):
            if f.endswith(".py"):
                out[f"{base}/{f}"] = file_sha(os.path.join(d, f))
    return out


class InprocHandle:
    """Same call interface as camrehab.harness.LearnerHandle; payloads and results are pickle round-tripped so that the
    agent and the evaluator never share mutable objects (data separation; not OS-process separation)."""

    def __init__(self, agent):
        self.agent = agent
        self.n_calls = 0

    def call(self, method: str, payload: Any = None) -> Any:
        self.n_calls += 1
        res = getattr(self.agent, method)(pickle.loads(pickle.dumps(payload)))
        return pickle.loads(pickle.dumps(res))

    def close(self):
        pass


def run_cell(out_dir: str, fn: Callable[[str], dict], log=print) -> dict:
    """Resumable cell: skip if DONE.json exists; result.json then DONE.json written atomically; failures recorded."""
    done = os.path.join(out_dir, "DONE.json")
    if os.path.exists(done):
        log(f"[skip] {out_dir}")
        with open(os.path.join(out_dir, "result.json")) as f:
            return json.load(f)
    os.makedirs(out_dir, exist_ok=True)
    lock = os.path.join(out_dir, "RUNNING.lock")
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except FileExistsError:
        try:
            pid = int(open(lock).read().strip() or 0)
            os.kill(pid, 0)                      # existence probe of my own lane's pid only (signal 0 sends nothing)
            log(f"[busy] {out_dir} (pid {pid})")
            return {"busy": True}
        except (ValueError, ProcessLookupError, PermissionError):
            with open(lock, "w") as f:
                f.write(str(os.getpid()))
    t0 = time.time()
    try:
        res = fn(out_dir)
        res["_seconds"] = time.time() - t0
        res["_env"] = env_info()
        atomic_json(os.path.join(out_dir, "result.json"), res)
        atomic_json(done, {"seconds": time.time() - t0, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        if os.path.exists(os.path.join(out_dir, "FAILED.json")):
            os.remove(os.path.join(out_dir, "FAILED.json"))
        log(f"[done] {out_dir} {time.time() - t0:.0f}s")
        return res
    except Exception:  # noqa: BLE001
        atomic_json(os.path.join(out_dir, "FAILED.json"), {"trace": traceback.format_exc()[-4000:],
                                                          "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        log(f"[fail] {out_dir}\n{traceback.format_exc()[-2000:]}")
        return {"failed": True}
    finally:
        try:
            os.remove(lock)
        except FileNotFoundError:
            pass


# ------------------------------------------------------------------------------------------------ statistics (own)
def t_ci(x, level: float = 0.95) -> dict:
    """Mean and two-sided t-interval over independent units (seeds)."""
    from scipy import stats
    x = np.asarray([v for v in x if v is not None and not (isinstance(v, float) and math.isnan(v))], float)
    n = len(x)
    if n == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    m = float(x.mean())
    if n == 1:
        return {"n": 1, "mean": m, "lo": None, "hi": None}
    se = float(x.std(ddof=1) / math.sqrt(n))
    q = float(stats.t.ppf(0.5 + level / 2, n - 1))
    return {"n": n, "mean": m, "lo": m - q * se, "hi": m + q * se, "sd": float(x.std(ddof=1))}


def signflip_p(x, max_exact: int = 20, n_mc: int = 200_000, seed: int = 0) -> Optional[float]:
    """Two-sided paired sign-flip (randomisation) p-value for mean(x) = 0; exact enumeration for n <= max_exact."""
    x = np.asarray([v for v in x if v is not None], float)
    n = len(x)
    if n == 0:
        return None
    obs = abs(x.mean())
    if n <= max_exact:
        signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)[None]) & 1) * 2 - 1
        means = np.abs((signs * x[None]).mean(1))
        return float((means >= obs - 1e-12).mean())
    r = np.random.default_rng(seed)
    s = r.choice([-1.0, 1.0], size=(n_mc, n))
    return float(((np.abs((s * x).mean(1)) >= obs - 1e-12).sum() + 1) / (n_mc + 1))


def boot_ratio(num, den, n_boot: int = 20_000, seed: int = 0) -> dict:
    """Percentile bootstrap (over seeds, paired) of mean(num) / mean(den)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    r = np.random.default_rng(seed)
    n = len(num)
    idx = r.integers(0, n, (n_boot, n))
    dm = den[idx].mean(1)
    ok = np.abs(dm) > 1e-9
    rat = num[idx].mean(1)[ok] / dm[ok]
    return {"ratio": float(num.mean() / den.mean()) if abs(den.mean()) > 1e-12 else None,
            "lo": float(np.percentile(rat, 2.5)), "hi": float(np.percentile(rat, 97.5)), "n_boot_ok": int(ok.sum())}


def fmt_ci(c: dict, d: int = 2) -> str:
    if c.get("mean") is None:
        return "—"
    if c.get("lo") is None:
        return f"{c['mean']:+.{d}f} (n={c['n']})"
    return f"{c['mean']:+.{d}f} [{c['lo']:+.{d}f}, {c['hi']:+.{d}f}] (n={c['n']})"
