"""Program hypotheses run only inside ``swm2.sandbox`` (never in the world model's own process).

A program hypothesis is LLM-written Python (``applies(state, action, args)`` / ``predict(state, action, args)``).
The parent validates its AST (``hypothesis.validate_program``: no imports, dunders, loops, mutation, unsafe calls)
but never executes it. Execution happens in a sandboxed worker process (``program_child.py``) started through the
project's namespace sandbox (``swm2.sandbox.runner.popen``):

* no network (own network namespace, loopback only), read-only root (``/usr`` and a minimal ``/etc`` only; the
  only writable places are a private 4 MB tmpfs ``/work`` and ``/tmp``), a scrubbed environment (PATH, LANG, HOME
  only), its own pid namespace, death with the parent;
* rlimits: address space, CPU, one process (no fork, no threads), open files, file size; cgroup memory and pids
  caps where the host allows; a per-call CPU timer inside the child; a wall-clock timeout per request on the parent
  side, after which the worker is killed.

**Batching.** One worker evaluates many hypotheses on one query per request (a JSON line each way), so scoring a
proposal batch against the whole transition log is one process start plus one round trip per transition. Queries
are sent strictly one at a time, in the order the outcomes arrived, and the child keeps none: a program that
escaped the dialect still cannot look ahead at later transitions while being scored on earlier ones (the parent
also caches per-transition results, so later re-scoring never re-asks a worker that has seen later queries).

**Failure is a verdict, not a crash.** An exception, a CPU-timer expiry, a memory error, an oversized or malformed
reply, a request timeout or a dead worker are all reported as ``("e", reason)`` for the program(s) concerned. When
a worker dies while evaluating several programs, each is re-run alone in a fresh worker so the culprit is
identified and the others still get their results. The world model counts these as evaluation errors (a program
with errors is rejected by the admission gate, and retired if it errs later).

If the sandbox cannot start on this host, every evaluation reports ``("e", "sandbox unavailable")``: programs are
then refused, never run in-process.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import os
import select
import subprocess
import time
import weakref
from pathlib import Path
from typing import Any, Iterable

CHILD = Path(__file__).resolve().with_name("program_child.py")
CHILD_INSIDE = "/wmprog/child.py"

Result = tuple  # ("v", value) | ("s",) | ("e", reason)


@dataclasses.dataclass
class ProgramLimits:
    call_cpu_s: float = 0.05      # CPU budget of one applies/predict call (ITIMER_PROF in the child)
    load_timeout_s: float = 10.0  # parent-side wall clock for a load request (includes worker start)
    msg_timeout_s: float = 5.0    # parent-side wall clock for one eval request; on expiry the worker is killed
    cpu_s: int = 300              # RLIMIT_CPU of a worker (cumulative; a worker that hits it is restarted)
    as_mb: int = 512              # RLIMIT_AS of the interpreter
    mem_mb: int = 256             # cgroup memory of the sandbox (privileged mode)
    nproc: int = 1                # RLIMIT_NPROC: the interpreter itself, no fork, no threads
    pids: int = 8                 # cgroup pids.max
    nofile: int = 32
    fsize_mb: int = 1
    tmp_mb: int = 4
    max_line_bytes: int = 1 << 20
    max_result_chars: int = 20000
    max_isolation_retries: int = 16  # per failed batch: programs re-run alone to find the culprit


class WorkerDied(RuntimeError):
    pass


class _Worker:
    """One sandboxed child process (``program_child.py``) and the two pipes to it."""

    def __init__(self, limits: ProgramLimits, record_dir: str | None = None) -> None:
        from swm2.sandbox.runner import Limits, SandboxSpec, popen  # lazy: only when a program is evaluated

        python = os.path.realpath("/usr/bin/python3")
        self.limits = limits
        to_parent_r, to_parent_w = os.pipe()
        to_child_r, to_child_w = os.pipe()
        os.set_inheritable(to_parent_w, True)
        os.set_inheritable(to_child_r, True)
        spec = SandboxSpec(
            argv=[python, "-I", "-S", "-B", CHILD_INSIDE, str(to_parent_w), str(to_child_r),
                  repr(float(limits.call_cpu_s)), str(int(limits.max_result_chars))],
            binds=[(str(CHILD), CHILD_INSIDE, False)], proc=False, network=False,
            env={"PATH": "/usr/bin", "LANG": "C.UTF-8", "HOME": "/work", "TMPDIR": "/work"},
            limits=Limits(wall_s=None, cpu_s=limits.cpu_s, mem_mb=limits.mem_mb, as_mb=limits.as_mb,
                          nproc=limits.nproc, pids=limits.pids, fsize_mb=limits.fsize_mb, nofile=limits.nofile,
                          tmp_mb=limits.tmp_mb),
            pass_fds=(to_parent_w, to_child_r), record_dir=record_dir)
        self.proc = popen(spec, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        os.close(to_parent_w)
        os.close(to_child_r)
        self.rfd = to_parent_r
        self.wfd = to_child_w
        self.buf = b""
        self.loaded: set[str] = set()
        self.dead = False
        self.started = time.time()
        self.seq = 0

    def request(self, msg: dict[str, Any], timeout: float) -> dict[str, Any]:
        """One request, one reply line. The reply must echo the request's sequence number: a stray or forged line
        (a program writing to the pipe) desynchronises the stream, and the worker is then killed, not trusted."""
        if self.dead:
            raise WorkerDied("worker already dead")
        self.seq += 1
        msg = {**msg, "n": self.seq}
        data = (json.dumps(msg) + "\n").encode()
        try:
            view = memoryview(data)
            while view:
                n = os.write(self.wfd, view)
                view = view[n:]
        except OSError as e:
            self.kill()
            raise WorkerDied(f"write failed: {e}") from e
        deadline = time.time() + timeout
        while b"\n" not in self.buf:
            left = deadline - time.time()
            if left <= 0:
                self.kill()
                raise WorkerDied("request timed out")
            ready, _, _ = select.select([self.rfd], [], [], left)
            if not ready:
                continue
            chunk = os.read(self.rfd, 65536)
            if not chunk:
                self.kill()
                raise WorkerDied(f"worker exited: {self.stderr_tail()}")
            self.buf += chunk
            if len(self.buf) > self.limits.max_line_bytes:
                self.kill()
                raise WorkerDied("oversized reply")
        line, self.buf = self.buf.split(b"\n", 1)
        try:
            out = json.loads(line)
        except ValueError as e:
            self.kill()
            raise WorkerDied("malformed reply") from e
        if not isinstance(out, dict) or out.get("n") != self.seq or self.buf:
            self.kill()
            raise WorkerDied("malformed or out-of-sequence reply")
        return out

    def stderr_tail(self) -> str:
        try:
            self.proc.wait(timeout=2)
            return (self.proc.stderr.read() or b"").decode(errors="replace")[-300:]
        except Exception:  # noqa: BLE001
            return ""

    def kill(self) -> None:
        if self.dead:
            return
        self.dead = True
        for fd in (self.wfd, self.rfd):
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            self.proc.kill()
            self.proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            pass
        try:
            if self.proc.stderr:
                self.proc.stderr.close()
        except Exception:  # noqa: BLE001
            pass


class ProgramSandbox:
    """Evaluates program hypotheses in sandboxed workers. ``persistent`` serves live evaluation (newest
    transitions, hypothetical queries); ``evaluate(..., fresh=True)`` uses a worker of its own, closed afterwards
    (admission and re-scoring of past transitions)."""

    def __init__(self, limits: ProgramLimits | None = None, record_dir: str | None = None) -> None:
        self.limits = limits or ProgramLimits()
        self.record_dir = record_dir
        self._worker: _Worker | None = None
        self.counters = {"workers_started": 0, "requests": 0, "evaluations": 0, "errors": 0, "worker_deaths": 0,
                         "isolation_runs": 0, "seconds": 0.0}
        self.unavailable: str | None = None
        self.quarantine: dict[str, str] = {}  # program id -> why it is no longer run (load failure, killed a worker)
        self._finalizer = weakref.finalize(self, ProgramSandbox._kill_worker, [None])

    # ------------------------------------------------------------------ lifecycle
    @staticmethod
    def _kill_worker(box: list) -> None:
        if box and box[0] is not None:
            box[0].kill()

    def _start(self) -> _Worker | None:
        """A new worker that answered a ping, or None. If no worker has ever started, the sandbox is marked
        unavailable for good (programs are then refused); later start failures are treated as transient."""
        if self.unavailable:
            return None
        try:
            w = _Worker(self.limits, self.record_dir)
            if not w.request({"op": "drop", "ids": []}, self.limits.load_timeout_s).get("ok"):
                w.kill()
                raise WorkerDied("worker did not answer its ping")
        except Exception as e:  # noqa: BLE001 -- no sandbox, no programs (never fall back to in-process)
            if not self.counters["workers_started"]:
                self.unavailable = f"{type(e).__name__}: {e}"[:300]
            return None
        self.counters["workers_started"] += 1
        return w

    def _persistent(self) -> _Worker | None:
        if self._worker is None or self._worker.dead:
            self._worker = self._start()
            self._finalizer.detach()
            self._finalizer = weakref.finalize(self, ProgramSandbox._kill_worker, [self._worker])
        return self._worker

    def close(self) -> None:
        if self._worker is not None:
            self._worker.kill()
        self._worker = None

    def __deepcopy__(self, memo: dict) -> "ProgramSandbox":
        return ProgramSandbox(copy.deepcopy(self.limits), self.record_dir)

    def __getstate__(self) -> dict[str, Any]:
        return {"limits": self.limits, "record_dir": self.record_dir}

    def __setstate__(self, st: dict[str, Any]) -> None:
        self.__init__(st["limits"], st["record_dir"])

    # ------------------------------------------------------------------ evaluation
    def evaluate(self, programs: dict[str, str], queries: Iterable[tuple[Iterable[str], dict[str, Any]]],
                 fresh: bool = False, stop_on_error: bool = True) -> list[dict[str, Result]]:
        """``programs``: id -> source (validated by the caller; nothing here depends on it). ``queries``: (ids to
        evaluate, query dict ``{pre, action, args, t}``) in the order they must be shown. Returns one
        ``{id: result}`` per query. Queries are sent one at a time (lock-step). With ``stop_on_error`` a program
        that errs is not asked again in this call (an error already makes it invalid)."""
        t0 = time.time()
        worker = self._start() if fresh else self._persistent()
        out: list[dict[str, Result]] = []
        bad = self.quarantine  # programs that failed to load or killed a worker: errors from now on
        failed: dict[str, str] = {}
        try:
            for ids, q in queries:
                ids = list(dict.fromkeys(ids))
                res: dict[str, Result] = {i: ("e", bad[i]) for i in ids if i in bad}
                res.update({i: ("e", "not run after an earlier error: " + failed[i])[:200]
                            for i in ids if i in failed and i not in res})
                todo = [i for i in ids if i not in res]
                if todo:
                    worker, got = self._eval_batch(worker, programs, todo, q, bad, fresh)
                    res.update(got)
                    if stop_on_error:
                        failed.update({i: str(r[1]) for i, r in got.items() if r[0] == "e"})
                out.append(res)
        finally:
            if fresh and worker is not None:
                worker.kill()
            self.counters["seconds"] += time.time() - t0
        return out

    def _ensure_loaded(self, worker: _Worker, programs: dict[str, str], ids: list[str],
                       bad: dict[str, str]) -> None:
        for i in ids:
            if i in worker.loaded or i in bad:
                continue
            rep = worker.request({"op": "load", "id": i, "code": programs[i]}, self.limits.load_timeout_s)
            if rep.get("ok"):
                worker.loaded.add(i)
            else:
                bad[i] = "load failed: " + str(rep.get("error", ""))[:200]

    def _eval_batch(self, worker: _Worker | None, programs: dict[str, str], ids: list[str], q: dict[str, Any],
                    bad: dict[str, str], fresh: bool) -> tuple[_Worker | None, dict[str, Result]]:
        if worker is None or worker.dead:
            worker = self._start() if fresh else self._persistent()
        if worker is None:
            return None, {i: ("e", "sandbox unavailable: " + (self.unavailable or "")) for i in ids}
        try:
            self._ensure_loaded(worker, programs, ids, bad)
            live = [i for i in ids if i not in bad]
            got: dict[str, Result] = {i: ("e", bad[i]) for i in ids if i in bad}
            if live:
                self.counters["requests"] += 1
                rep = worker.request({"op": "eval", "ids": live, "q": q}, self.limits.msg_timeout_s)
                r = rep.get("r")
                if not isinstance(r, list) or len(r) != len(live):
                    worker.kill()
                    raise WorkerDied("malformed eval reply")
                for i, x in zip(live, r):
                    got[i] = _parse_result(x)
            self._count(got)
            return worker, got
        except WorkerDied as e:
            self.counters["worker_deaths"] += 1
            reason = str(e)
            if len(ids) == 1:  # this program alone killed (or hung) the worker: it is the culprit
                bad[ids[0]] = f"killed the evaluator: {reason}"[:200]
                got = {ids[0]: ("e", bad[ids[0]])}
                self._count(got)
                return None, got
            # several programs in the request: re-run each alone in a fresh worker to find the culprit(s)
            got = {}
            for k, i in enumerate(ids):
                if k >= self.limits.max_isolation_retries:
                    got[i] = ("e", f"not isolated after a crash: {reason}"[:200])
                    continue
                self.counters["isolation_runs"] += 1
                w = self._start()
                if w is None:
                    got[i] = ("e", "sandbox unavailable")
                    continue
                try:
                    _w, one = self._eval_batch(w, programs, [i], q, bad, True)
                    got.update(one)
                finally:
                    w.kill()
            return None, got

    def _count(self, got: dict[str, Result]) -> None:
        self.counters["evaluations"] += len(got)
        self.counters["errors"] += sum(1 for r in got.values() if r[0] == "e")


def _parse_result(x: Any) -> Result:
    if isinstance(x, list) and x:
        if x[0] == "v" and len(x) == 2:
            return ("v", x[1])
        if x[0] == "s":
            return ("s",)
        if x[0] == "e":
            return ("e", str(x[1] if len(x) > 1 else "")[:200])
    return ("e", "malformed result")


def query_dict(q: Any) -> dict[str, Any]:
    """The only things a program sees: the observable pre-state, the action, its arguments, the time."""
    return {"pre": q.pre, "action": q.action, "args": q.args or {}, "t": q.t}
