"""Process separation between the sealed evaluator and the learner (src/clr/evalx/PROTOCOL.md §2).

``LearnerHandle("subprocess", ...)`` starts the agent in a separate OS process (multiprocessing spawn) and talks to
it over a pipe: the learner process receives only the public payloads of ``Evaluator`` calls and never holds the
world, the variants, sealed seeds or scores. ``"inproc"`` (same API) is for tests only.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from typing import Any, Optional


def _child(conn, condition: str, agent_kw: dict, cpu: Optional[int], paths: list) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    if cpu is not None:
        try:
            os.sched_setaffinity(0, {int(cpu)})
        except Exception:  # noqa: BLE001
            pass
    for p in paths:
        if p not in sys.path:
            sys.path.insert(0, p)
    import torch
    torch.set_num_threads(1)
    from camrehab.agents import make_agent
    try:
        agent = make_agent(condition, **agent_kw)
        conn.send(("ok", None))
    except Exception:  # noqa: BLE001
        conn.send(("error", traceback.format_exc()))
        return
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg is None:
            return
        method, payload = msg
        try:
            res = getattr(agent, method)(payload)
            conn.send(("ok", res))
        except Exception:  # noqa: BLE001
            conn.send(("error", traceback.format_exc()))


class LearnerHandle:
    def __init__(self, mode: str, condition: str, agent_kw: Optional[dict] = None, cpu: Optional[int] = None):
        self.mode, self.condition = mode, condition
        agent_kw = dict(agent_kw or {})
        self.n_calls = 0
        if mode == "inproc":
            from camrehab.agents import make_agent
            self.agent = make_agent(condition, **agent_kw)
            return
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))           # cam_rehab/common
        src = os.path.join(os.path.dirname(os.path.dirname(here)), "src")
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_child, args=(child, condition, agent_kw, cpu, [here, src]), daemon=True)
        self.proc.start()
        st, err = self._recv("start")
        if st != "ok":
            raise RuntimeError(f"learner process failed to start:\n{err}")

    def _recv(self, what: str, timeout_s: float = 3600.0):
        """Wait for the learner's reply; fail (instead of blocking) if the learner process died."""
        t0 = time.time()
        while not self.conn.poll(1.0):
            if not self.proc.is_alive():
                raise RuntimeError(f"learner process died during {what} (exit code {self.proc.exitcode})")
            if time.time() - t0 > timeout_s:
                raise TimeoutError(f"learner call {what} exceeded {timeout_s} s")
        return self.conn.recv()

    def call(self, method: str, payload: Any = None) -> Any:
        self.n_calls += 1
        if self.mode == "inproc":
            return getattr(self.agent, method)(payload)
        self.conn.send((method, payload))
        st, res = self._recv(method)
        if st != "ok":
            raise RuntimeError(f"learner call {method} failed:\n{res}")
        return res

    def close(self) -> None:
        if self.mode == "inproc":
            return
        try:
            self.conn.send(None)
        except Exception:  # noqa: BLE001
            pass
        self.proc.join(timeout=10)
        if self.proc.is_alive():
            self.proc.terminate()


def atomic_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, path)


def numerical_env() -> dict:
    import numpy as np
    import torch
    return {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
            "threads": torch.get_num_threads(), "affinity": sorted(os.sched_getaffinity(0)),
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
