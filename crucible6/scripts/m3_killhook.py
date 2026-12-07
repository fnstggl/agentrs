"""E12/v2 internal kill hooks for m3_pilot train (R2 crash resume). INERT unless CRUCIBLE6_E12V2_KILL is set.

The variable is set only by the E12/v2 orchestrator (crucible6.evalx.proc_e12v2), and only for interrupted executions.
It never enters identity.json or any compared file. Its value is "<stage>:<k>[:<frac>]". The process SIGKILLs itself
at the k-th occurrence (1-based) of <stage> in this process:

  mid_update      a timer thread fires frac x (the fastest chunk so far in this process, or 5 s) after the k-th
                  chunk computation starts, i.e. while XLA executes the update scan (the first chunks of a process
                  include compilation, so the orchestrator uses k >= 4)
  curve_partial   after frac of the k-th chunk's curve bytes are written, before fsync
  curve_synced    after the k-th chunk's curve rows are fsynced, before any checkpoint write
  ckpt_partial    after frac of the k-th checkpoint FILE's bytes are written to its .tmp, before fsync / rename
  ckpt_renamed    after the k-th checkpoint's files are renamed into place (directory fsynced), before its commit record
  ckpt_committed  right after the k-th commit record is fsynced
  resume_loaded   in a RE-INVOKED process (identity.json existed), after the newest committed checkpoint is restored
                  (or the initial state, when none is committed) and the curve truncated, before any new chunk

When the variable is unset, _PLAN is None and every function below returns at its first statement. No thread is
started, no state is kept and nothing is written. tests/test_m3_resume.py checks that outputs are byte-identical to
a build with these calls stubbed out.
"""
from __future__ import annotations

import os
import signal
import threading

ENV = "CRUCIBLE6_E12V2_KILL"
STAGES = ("mid_update", "curve_partial", "curve_synced", "ckpt_partial", "ckpt_renamed", "ckpt_committed",
          "resume_loaded")


def _parse(spec: str | None):
    if not spec:
        return None
    parts = spec.split(":")
    if parts[0] not in STAGES or len(parts) not in (2, 3):
        raise ValueError(f"{ENV}={spec!r}: expected <stage>:<k>[:<frac>] with stage in {STAGES}")
    k = int(parts[1])
    frac = float(parts[2]) if len(parts) == 3 else 0.5
    if k < 1 or not 0.0 <= frac <= 1.0:
        raise ValueError(f"{ENV}={spec!r}: k >= 1 and 0 <= frac <= 1")
    return {"stage": parts[0], "k": k, "frac": frac}


_PLAN = _parse(os.environ.get(ENV))
_COUNT: dict = {}


def active() -> bool:
    return _PLAN is not None


def _hit(stage: str) -> bool:
    if _PLAN is None or _PLAN["stage"] != stage:
        return False
    _COUNT[stage] = _COUNT.get(stage, 0) + 1
    return _COUNT[stage] == _PLAN["k"]


def die() -> None:
    os.kill(os.getpid(), signal.SIGKILL)


def at(stage: str) -> None:
    """Kill now if this is the planned occurrence of `stage`."""
    if _PLAN is None:
        return
    if _hit(stage):
        die()


def partial(stage: str):
    """The fraction of bytes to write before dying at this occurrence of `stage`, or None."""
    if _PLAN is None:
        return None
    return _PLAN["frac"] if _hit(stage) else None


def chunk_started(expected_s: float | None) -> None:
    """mid_update: arm a timer at the planned chunk."""
    if _PLAN is None:
        return
    if _hit("mid_update"):
        delay = _PLAN["frac"] * (expected_s if expected_s and expected_s > 0 else 5.0)
        t = threading.Timer(delay, die)
        t.daemon = True
        t.start()
