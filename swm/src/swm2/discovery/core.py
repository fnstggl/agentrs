"""Seeds, cost ledger, atomic files. Trusted."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
import time

import numpy as np


def seed_of(*parts) -> int:
    """A seed that depends only on names. Splits are names, so no two splits can share a world."""
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little") & 0x7FFFFFFFFFFFFFFF


def rng_of(*parts) -> np.random.Generator:
    return np.random.default_rng(seed_of(*parts))


class Ledger:
    """Counts and CPU seconds by category. ``merge`` adds the ledger of a worker process."""

    def __init__(self, d: dict | None = None):
        self.n: dict[str, float] = dict((d or {}).get("n", {}))
        self.cpu: dict[str, float] = dict((d or {}).get("cpu", {}))
        self._stack: list[str] = []

    def add(self, name: str, k: float = 1.0) -> None:
        self.n[name] = self.n.get(name, 0.0) + k

    @contextlib.contextmanager
    def time(self, name: str):
        """Exclusive time: time inside a nested category is charged to that category only."""
        t0 = time.process_time()
        self._stack.append(name)
        inner0 = getattr(self, "_inner", 0.0)
        self._inner = 0.0
        try:
            yield
        finally:
            dt = time.process_time() - t0
            self.cpu[name] = self.cpu.get(name, 0.0) + max(0.0, dt - self._inner)
            self._inner = inner0 + dt
            self._stack.pop()

    def merge(self, d: dict) -> None:
        for k, v in d.get("n", {}).items():
            self.n[k] = self.n.get(k, 0.0) + v
        for k, v in d.get("cpu", {}).items():
            self.cpu[k] = self.cpu.get(k, 0.0) + v

    def dump(self) -> dict:
        return {"n": {k: round(v, 3) for k, v in sorted(self.n.items())}, "cpu": {k: round(v, 3) for k, v in sorted(self.cpu.items())}}

    def total_cpu(self) -> float:
        return float(sum(self.cpu.values()))


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def dumps(x, **kw) -> str:
    return json.dumps(x, default=_default, sort_keys=True, **kw)


def write_json(path: str, x, indent: int | None = 1) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".")
    with os.fdopen(fd, "w") as f:
        f.write(dumps(x, indent=indent))
    os.replace(tmp, path)


def read_json(path: str):
    with open(path) as f:
        return json.load(f)


def digest(x) -> str:
    return hashlib.sha256(dumps(x).encode()).hexdigest()[:16]
