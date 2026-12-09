"""Learner process separation for REHAB-C (same protocol as camrehab.harness, with REHAB-C's agent factory).

``LearnerHandle("subprocess", condition, agent_kw, cpu)`` starts the agent in a separate spawned OS process that
receives only the public payloads of the evaluator's calls; ``"inproc"`` is for tests.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import sys
import time
import traceback
from typing import Any, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
C_DIR = os.path.dirname(HERE)                                         # cam_rehab/C
ROOT = os.path.abspath(os.path.join(C_DIR, "..", ".."))               # research/continual_learning
PATHS = [os.path.join(ROOT, "cam_rehab", "common"), os.path.join(ROOT, "src"), C_DIR, os.path.join(ROOT, "cam_rehab", "B")]


def ensure_paths() -> None:
    for p in PATHS:
        if p not in sys.path:
            sys.path.insert(0, p)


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
    from rehab_c.agents_c import make_agent_c
    try:
        agent = make_agent_c(condition, **agent_kw)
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
            ensure_paths()
            from rehab_c.agents_c import make_agent_c
            self.agent = make_agent_c(condition, **agent_kw)
            return
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_child, args=(child, condition, agent_kw, cpu, PATHS), daemon=True)
        self.proc.start()
        st, err = self._recv("start")
        if st != "ok":
            raise RuntimeError(f"learner process failed to start:\n{err}")

    def _recv(self, what: str, timeout_s: float = 7200.0):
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
        self.proc.join(timeout=20)
        if self.proc.is_alive():
            self.proc.terminate()

    def kill(self) -> None:
        """Hard kill of the learner process (fresh-process persistence checks)."""
        if self.mode == "inproc":
            return
        self.proc.kill()
        self.proc.join(timeout=20)
