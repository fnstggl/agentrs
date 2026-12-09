"""The learner process (PROTOCOL §2) and the evaluator-side handle that drives it.

Child: `python -m clr.evalx.learner_proc` reads pickle-free requests (clr.evalx.codec) on stdin and answers on the
ORIGINAL stdout file descriptor; fd 1 is redirected to stderr first, so a learner that prints cannot corrupt the
channel. The child is started by `LearnerHandle` with
  * a scrubbed environment (no CLR_SEALED_DIR, no credentials; only PATH, PYTHONPATH, thread variables),
  * cwd = a per-run scratch directory that holds nothing but the learner's own saved states,
  * when the evaluator runs as root: uid/gid 65534 (nobody), so the sealed directory (mode 0700, root) and the
    evaluator's files are unreadable at the OS level ("uid" isolation). Otherwise "process" isolation only, which
    the run records (a same-uid learner could read files it knows the path of; canaries still detect use of answers).
The child never receives evaluation targets, sealed seeds, generator objects, Capability.private or scores: the
handle has no request type that carries them.
"""
from __future__ import annotations

import os
import select
import signal
import subprocess
import sys
import time
import traceback
from typing import Any, Optional

import numpy as np

from .accounting import CpuMeter
from .codec import read_msg, write_msg

SRC_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NOBODY = 65534
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def read_only_pycache_prefix() -> Optional[str]:
    """evalx v1.4: optional pre-compiled bytecode cache for the learner child (``$CLR_LEARNER_PYCACHE_PREFIX``).
    The shared venv ships no .pyc for torch._dynamo / sympy / torch.distributed, which torch.optim imports on first
    use: ~7 s of CPU per learner process spent in compile(). The prefix tree is used READ-ONLY by the child
    (PYTHONDONTWRITEBYTECODE=1 stays set) and only if it is owned by the evaluator's uid and not writable by group /
    others, so a learner cannot plant bytecode or use it as a side channel. Results are unaffected (same sources)."""
    p = os.environ.get("CLR_LEARNER_PYCACHE_PREFIX")
    if not p:
        return None
    try:
        st = os.stat(p)
    except OSError:
        return None
    if not os.path.isdir(p) or st.st_uid != os.geteuid() or st.st_mode & 0o022:
        return None
    return os.path.realpath(p)


class LearnerError(RuntimeError):
    """The learner raised inside the child (message carries the child's traceback)."""


class LearnerDied(RuntimeError):
    """The child process exited, was killed or timed out."""


# =====================================================================================================================
# Child side
# =====================================================================================================================
def _resolve(ref: str):
    import importlib
    mod, _, qn = ref.partition(":")
    obj: Any = importlib.import_module(mod)
    for part in qn.split("."):
        obj = getattr(obj, part)
    return obj


class _Server:
    def __init__(self) -> None:
        self.learner = None
        self.factory = None
        self.kwargs: dict = {}
        self.public_spec: dict = {}

    def _build(self) -> None:
        self.learner = _resolve(self.factory)(dict(self.public_spec), **self.kwargs)
        torch = sys.modules.get("torch")
        if torch is not None:
            torch.set_num_threads(1)

    def _observe(self, ev: dict) -> None:
        L = self.learner
        tid = ev.get("task_id")
        if hasattr(L, "observe_event") and set(ev) - {"x", "y", "task_id"}:
            L.observe_event(ev)
        else:
            L.observe(ev["x"], ev["y"], task_id=tid)

    def handle(self, req: dict) -> dict:
        op = req.get("op")
        L = self.learner
        if op == "init":
            self.factory, self.kwargs, self.public_spec = req["factory"], dict(req.get("kwargs") or {}), \
                dict(req.get("public_spec") or {})
            self._build()
            L = self.learner
            opt = [m for m in ("observe_event", "predict_uncertainty", "integrity_manifest", "diagnostics", "route")
                   if hasattr(L, m)]
            return {"name": str(getattr(L, "name", type(L).__name__)), "optional": opt, "pid": os.getpid(),
                    "uid": os.getuid()}
        if L is None:
            raise RuntimeError("learner not initialised")
        if op == "reset":
            self._build()
            return {}
        if op == "observe":
            self._observe(req["event"])
            return {}
        if op == "observe_many":
            for ev in req["events"]:
                self._observe(ev)
            return {"n": len(req["events"])}
        if op == "end_task":
            L.end_task(req.get("task_id"))
            return {}
        if op == "predict":
            return {"y": np.asarray(L.predict(req["x"], task_id=req.get("task_id")))}
        if op == "predict_rows":
            x = req["x"]
            outs = [np.asarray(L.predict(x[i:i + 1], task_id=req.get("task_id"))) for i in range(len(x))]
            return {"y": np.concatenate(outs, axis=0)}
        if op == "route":
            return {"r": np.asarray(L.route(req["x"]))}
        if op == "save":
            from clr.verify import save_state
            return {"sha256": save_state(L.state_dict(), req["path"])}
        if op == "load":
            from clr.verify import load_state
            L.load_state_dict(load_state(req["path"]))
            return {}
        if op == "state_digest":
            from clr.verify import tree_digest
            return {"digest": tree_digest(L.state_dict())}
        if op == "resources":
            return {"r": _jsonable(L.resources())}
        if op == "integrity_manifest":
            return {"m": _jsonable(L.integrity_manifest())}
        if op == "diagnostics":
            return {"d": _jsonable(L.diagnostics(req["x"]) if "x" in req else L.diagnostics())}
        if op == "env":
            from clr.verify import numerical_env
            return {"env": numerical_env()}
        if op == "ping":
            return {"pid": os.getpid()}
        raise ValueError(f"unknown op {op!r}")


def _jsonable(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o if o.dtype.kind in "biufc" else o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, (bool, int, float, str)) or o is None:
        return o
    t = sys.modules.get("torch")
    if t is not None and isinstance(o, t.Tensor):
        return o.detach().cpu().numpy()
    return repr(o)


def child_main() -> int:
    proto_out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)                                     # learner prints go to stderr (the run's learner.log)
    sys.stdout = sys.stderr
    proto_in = os.fdopen(os.dup(0), "rb", buffering=0)
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    srv = _Server()
    while True:
        try:
            req = read_msg(proto_in)
        except EOFError:
            return 0
        if req.get("op") == "shutdown":
            write_msg(proto_out, {"ok": True})
            return 0
        try:
            rep = srv.handle(req)
            rep["ok"] = True
        except BaseException as e:  # noqa: BLE001 - every learner failure is reported, never swallowed
            rep = {"ok": False, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-6000:]}
        write_msg(proto_out, rep)


# =====================================================================================================================
# Evaluator side
# =====================================================================================================================
def _drop_privileges() -> None:  # pragma: no cover - runs in the child between fork and exec
    os.setgroups([])
    os.setgid(NOBODY)
    os.setuid(NOBODY)
    os.umask(0o002)


class LearnerHandle:
    """Owns one learner child process. `call(op, **kw)` sends one request and returns the reply (raises
    LearnerError if the learner raised, LearnerDied if the process exited / timed out)."""

    def __init__(self, scratch: str, isolation: str = "auto", timeout: float = 900.0,
                 python: Optional[str] = None, log_path: Optional[str] = None):
        if isolation == "auto":
            isolation = "uid" if os.geteuid() == 0 else "process"
        if isolation not in ("uid", "process"):
            raise ValueError(isolation)
        self.scratch, self.isolation, self.timeout = scratch, isolation, float(timeout)
        self.python = python or sys.executable
        self.log_path = log_path
        self.proc: Optional[subprocess.Popen] = None
        self.n_calls = 0
        self.info: dict = {}
        self.cpu = CpuMeter()                 # evaluator-measured CPU of this learner process (evalx v1.4)
        os.makedirs(scratch, exist_ok=True)
        if isolation == "uid":
            os.chown(scratch, NOBODY, NOBODY)
            os.chmod(scratch, 0o770)

    # -- lifecycle ---------------------------------------------------------------------------------------------------
    def _env(self) -> dict:
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONPATH": SRC_ROOT, "HOME": self.scratch,
               "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1"}
        for k in THREAD_VARS:
            env[k] = "1"
        pfx = read_only_pycache_prefix()
        if pfx:
            env["PYTHONPYCACHEPREFIX"] = pfx
        return env

    def start(self, factory: str, kwargs: dict, public_spec: dict) -> dict:
        if self.proc is not None:
            raise RuntimeError("learner already running")
        log = open(self.log_path, "ab") if self.log_path else subprocess.DEVNULL
        try:
            self.proc = subprocess.Popen(
                [self.python, "-m", "clr.evalx.learner_proc"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, cwd=self.scratch, env=self._env(),
                preexec_fn=_drop_privileges if self.isolation == "uid" else None, close_fds=True)
        finally:
            if log is not subprocess.DEVNULL:
                log.close()
        self.info = self.call("init", factory=factory, kwargs=kwargs, public_spec=public_spec)
        if self.isolation == "uid" and self.info.get("uid") != NOBODY:
            self.kill()
            raise LearnerDied("uid isolation requested but the learner does not run as nobody")
        return self.info

    @property
    def pid(self) -> Optional[int]:
        return self.proc.pid if self.proc is not None else None

    def kill(self) -> None:
        """SIGKILL (no chance to flush anything) and reap."""
        if self.proc is None:
            return
        self.cpu.finish(self.proc.pid)        # totals must be read before the process is reaped
        try:
            self.proc.send_signal(signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:  # pragma: no cover
            pass
        for s in (self.proc.stdin, self.proc.stdout):
            try:
                s.close()
            except Exception:
                pass
        self.proc = None

    def close(self) -> None:
        if self.proc is None:
            return
        self.cpu.finish(self.proc.pid)
        try:
            self.call("shutdown", _timeout=30)
            self.proc.wait(timeout=30)
        except Exception:
            pass
        self.kill()

    # -- request / reply ---------------------------------------------------------------------------------------------
    def call(self, op: str, _timeout: Optional[float] = None, **kw) -> dict:
        if self.proc is None:
            raise LearnerDied("learner process not running")
        kw["op"] = op
        pid = self.proc.pid
        self.cpu.before(pid)
        try:
            write_msg(self.proc.stdin, kw)
        except (BrokenPipeError, OSError) as e:
            rc = self.proc.poll()
            self.kill()
            raise LearnerDied(f"learner process gone (exit {rc}) while sending {op}: {e}") from e
        deadline = time.time() + (_timeout or self.timeout)
        fd = self.proc.stdout.fileno()
        while True:
            left = deadline - time.time()
            if left <= 0:
                self.kill()
                raise LearnerDied(f"learner timed out on {op!r} after {_timeout or self.timeout:.0f}s")
            r, _, _ = select.select([fd], [], [], min(left, 5.0))
            if r:
                break
            if self.proc.poll() is not None:
                rc = self.proc.returncode
                self.kill()
                raise LearnerDied(f"learner process exited with code {rc} during {op!r}")
        try:
            rep = read_msg(self.proc.stdout)
        except (EOFError, OSError) as e:
            rc = self.proc.poll()
            self.kill()
            raise LearnerDied(f"learner process closed the channel during {op!r} (exit {rc})") from e
        self.n_calls += 1
        self.cpu.mark(pid, op)
        if not rep.get("ok"):
            raise LearnerError(f"{op}: {rep.get('error')}\n{rep.get('traceback', '')}")
        return rep


if __name__ == "__main__":
    sys.exit(child_main())
