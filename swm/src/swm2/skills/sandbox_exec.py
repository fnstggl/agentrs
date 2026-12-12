"""Stage 6: execute a skill behind an effect broker (diagnosis §4.3; audit §4), in swm2.sandbox (backend
``nsbox``, Linux) or in the dialect interpreter (backends ``interp`` / ``interp-proc``, any OS); see "backends" below.

Thin adapter over the sandbox team's public API (``swm2.sandbox.runner.SandboxSpec/Limits/popen`` and
``swm2.sandbox.skills.Broker/SkillLimits/SkillRun``); swm2.sandbox is not modified. Two gaps of that API are bridged
here (reported to the integration team):

1. ``run_skill`` always runs ``sandbox/skill_child.py``, whose builtins are v1's list (no ``next``, ``iter``,
   ``json_dumps``, ``IndexError``, ``StopIteration``). ``run_sandboxed`` runs ``_child.py`` instead -- the same JSON
   lines protocol, the namespace sent by the parent from ``dialect.NAMESPACES`` -- with the same sandbox policy as
   ``run_skill`` (no network, /usr read-only, private /work tmpfs, scrubbed env, rlimits, cgroup pids/memory, wall
   clock). The RPC loop mirrors ``run_skill``'s.
2. ``Broker`` grants by action *name*; on AutomationBench every call is ``api_fetch``. ``EffectBroker`` grants by
   capability template (``METHOD host/path-template``; ``{}`` = text inside one path segment; or a tool name),
   checked on every request before it reaches the environment; anything else is refused and logged. It also
   implements a read-only dry-run mode (the first write is stopped, never executed: the ``pre`` check of routing)
   and keeps each observation (for request equivalence and read-back probes).
3. Review 3 (ARCHITECTURE_V2 §14 R2.8b): given a ``contract`` (contract.py, recorded at admission from the broker
   logs of the passing validation cases) and the skill's arguments, the broker refuses every write outside the
   contract before it reaches the environment and logs "contract violation: ..." (the run fails; the plugin marks
   the skill suspect). Coverage and effects are what the broker logged; nothing the child reports about itself (the
   call-site report of review 2 fix 6 is removed) is kept. ``obs_filter`` is validation-only: the counterfactual
   read-back run of admission.py answers the skill's reads after its write as if the write had had no effect.

Every brokered action is executed through the ``execute`` function given: in an episode that is
``ctx.execute(action, args, source="skill:<name>")`` so the runtime's transition log, accounting and plugin hooks see
it (plugin.py); in validation it is a fresh environment instance's ``execute``.
"""
from __future__ import annotations

import dataclasses
import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from swm2.sandbox.runner import Limits, SandboxSpec, SandboxUnavailable, popen, unavailable_reason
from swm2.sandbox.skills import PYTHON, Broker, SkillLimits, SkillRun

from .dialect import DIALECT_HELPERS, NAMESPACES, SWM2_BUILTINS, V1_RUNTIME_NAMES, capability_matches
from .interp import InterpLimits, run_interp

CHILD = Path(__file__).resolve().with_name("_child.py")
CHILD_INSIDE = "/skill/child.py"
DRY_RUN_STOP = "dry run: stopped before the first write (not executed)"


class EffectBroker(Broker):
    """A ``swm2.sandbox.skills.Broker`` that grants capability templates instead of action names."""

    def __init__(self, execute: Callable[[str, dict], "tuple[bool, Any]"], capabilities: Iterable[str], *,
                 key_fn: Callable[[str, dict], str], is_write: Callable[[str, dict], bool],
                 max_actions: int = 40, max_obs_chars: int = 20000, dry_run: bool = False,
                 contract: dict | None = None, skill_args: dict | None = None,
                 normalize: Callable[[str, dict], Any] | None = None,
                 obs_filter: Callable[[str, dict, bool, Any, list], Any] | None = None):
        caps = list(dict.fromkeys(capabilities))
        super().__init__(execute, allowed_actions=caps, max_actions=max_actions, max_obs_chars=max_obs_chars)
        self.capabilities = caps
        self.key_fn = key_fn
        self.is_write_fn = is_write
        self.dry_run = dry_run
        self.reached_write = False
        # review 3 (R2.8b i): the runtime effect contract; every write outside it is refused before it executes
        self.checker = None
        if contract is not None:
            from .contract import ContractChecker
            self.checker = ContractChecker(contract, skill_args or {}, caps,
                                           normalize or (lambda a, x: {"key": key_fn(a, x), "args": x}))
        self.contract_violations: list[str] = []
        # review 3 (R2.8b iv): validation only -- what the skill reads in the counterfactual read-back run
        self.obs_filter = obs_filter

    def handle(self, action: Any, args: Any) -> dict:
        if not isinstance(action, str) or not isinstance(args, dict):
            return self._refuse(str(action), {}, "malformed request")
        try:
            key = self.key_fn(action, args)
            write = bool(self.is_write_fn(action, args))
        except Exception as exc:  # noqa: BLE001 -- an unparsable request is refused
            return self._refuse(action, args, f"unparsable request: {type(exc).__name__}")
        if not any(capability_matches(c, key) for c in self.capabilities):
            return self._refuse(action, args, f"undeclared effect {key!r} (granted: {self.capabilities})")
        if write and self.checker is not None:
            why = self.checker.check(action, args, key)
            if why:
                self.contract_violations.append(why)
                self.log.append({"action": action, "args": args, "verdict": "refused", "ok": False, "key": key,
                                 "write": True, "obs": "", "reason": "contract violation: " + why})
                return {"refused": "contract violation: " + why}
        if self.dry_run and write:
            self.reached_write = True
            self.log.append({"action": action, "args": args, "verdict": "dry_run_stop", "ok": False, "key": key,
                             "write": True, "obs": ""})
            return {"refused": DRY_RUN_STOP}
        if self.executed >= self.max_actions:
            return self._refuse(action, args, f"action budget of {self.max_actions} exhausted")
        self.executed += 1
        try:
            ok, obs = self.execute(action, args)
        except Exception as exc:  # noqa: BLE001 - an env bug is a failed action
            ok, obs = False, f"{type(exc).__name__}: {exc}"
        if not isinstance(obs, (str, int, float, bool, type(None), list, dict)):
            obs = str(obs)
        if self.obs_filter is not None:
            obs = self.obs_filter(action, args, bool(ok), obs, self.log)
        text = obs if isinstance(obs, str) else json.dumps(obs, default=str)
        if len(text) > self.max_obs_chars:
            obs = text[:self.max_obs_chars] + "...[truncated]"
        self.log.append({"action": action, "args": args, "verdict": "executed", "ok": bool(ok), "key": key,
                         "write": write, "obs": text[:self.max_obs_chars]})
        if self.checker is not None:
            self.checker.record(action, args, bool(ok), text[:self.max_obs_chars], write, key)
        return {"ok": bool(ok), "obs": obs}


# ----------------------------------------------------------------------------------------------- backends
# Three executors behind one interface (``run_sandboxed``); every one of them sends every action to ``broker.handle``
# in THIS process, so capabilities, the action budget, the dry run and the effect contract are enforced identically.
#
#   nsbox        ``_child.py`` (exec of the skill source: full Python) inside swm2.sandbox (Linux namespaces). The
#                isolation is the kernel's. Linux only.
#   interp       ``interp.py`` (a tree-walking interpreter of the dialect: no exec / eval, plain data only, fuel and
#                size limits) in this process. Any OS. No OS isolation: the guarantee is the interpreter's.
#   interp-proc  the same interpreter in a child process (``_interp_child.py``): scrubbed environment, own rlimits,
#                wall-clock kill by this process and, on macOS, a ``sandbox-exec`` deny-default profile (no network,
#                no file writes, no fork / exec). A second layer under the interpreter; opt-in.
#
# Selection (``select_backend``): the ``backend`` argument, else ``set_backend(...)``, else $SWM2_SKILL_BACKEND, else
# nsbox where a probe run works, else interp. A backend that was asked for by name and cannot run is an error
# recorded on the run (``error_type == "SandboxUnavailable"``, fail closed); there is never a fallback to exec in
# this process. The two interpreter backends run the same semantics (one validation "family"); nsbox runs real
# Python. A skill validated under one family is re-validated before it runs under the other (admission.py records
# ``meta["validated_backend"]``; plugin.py refuses on a mismatch).
BACKENDS = ("nsbox", "interp", "interp-proc")
BACKEND_ENV = "SWM2_SKILL_BACKEND"
UNAVAILABLE = "SandboxUnavailable"
INTERP_CHILD = Path(__file__).resolve().with_name("_interp_child.py")
INTERP_SOURCE = Path(__file__).resolve().with_name("interp.py")
SANDBOX_EXEC = "/usr/bin/sandbox-exec"
_configured: str | None = None
_probe_cache: dict[str, tuple[bool, str]] = {}


def set_backend(name: str | None) -> None:
    """Process-wide override (config); ``None`` returns to $SWM2_SKILL_BACKEND / automatic selection."""
    global _configured
    if name is not None and name not in BACKENDS:
        raise ValueError(f"unknown skill backend {name!r} (known: {BACKENDS})")
    _configured = name


def backend_family(name: str | None) -> str:
    """Backends with the same execution semantics validate for each other: "python" (nsbox) or "interp"."""
    return "interp" if name in ("interp", "interp-proc") else "python"


def _null_broker() -> Broker:
    return Broker(lambda a, k: (False, "probe"), ())


def backend_status(name: str) -> tuple[bool, str]:
    """(usable, reason when not) for one backend, by running ``def f(): return 1`` through it once per process."""
    if name not in BACKENDS:
        return False, f"unknown skill backend {name!r} (known: {BACKENDS})"
    if name == "interp":
        return True, ""
    if name not in _probe_cache:
        reason = unavailable_reason() if name == "nsbox" else ""
        if not reason:
            try:
                run = SkillRun("f", {}, False)
                (_run_nsbox if name == "nsbox" else _run_interp_proc)(
                    run, {"f": "def f():\n    return 1\n"}, "f", {}, _null_broker(), "swm2",
                    SkillLimits(wall_s=10, cpu_s=5), None)
                if not (run.claimed_ok and run.result == 1):
                    reason = f"probe run failed: {run.error_type} {run.error[:300]}".strip()
            except Exception as e:  # noqa: BLE001 -- a backend that cannot even start is unavailable
                reason = f"probe run failed: {type(e).__name__}: {e}"[:400]
        _probe_cache[name] = (not reason, reason)
    return _probe_cache[name]


def requested_backend(backend: str | None = None) -> str | None:
    name = backend or _configured or os.environ.get(BACKEND_ENV) or None
    if name is not None and name not in BACKENDS:
        raise ValueError(f"unknown skill backend {name!r} (known: {BACKENDS}; from the backend argument, "
                         f"set_backend() or ${BACKEND_ENV})")
    return name


def select_backend(backend: str | None = None) -> str:
    """The backend ``run_sandboxed`` will use: the one asked for (whether or not it can run here -- a run then
    fails closed with ``SandboxUnavailable``), else nsbox when it works on this host, else interp."""
    return requested_backend(backend) or ("nsbox" if backend_status("nsbox")[0] else "interp")


def _interp_limits(limits: SkillLimits) -> InterpLimits:
    d = InterpLimits()
    return InterpLimits(fuel=getattr(limits, "fuel", d.fuel), max_depth=getattr(limits, "max_depth", d.max_depth),
                        max_str=getattr(limits, "max_str_chars", d.max_str),
                        max_collection=getattr(limits, "max_collection", d.max_collection),
                        max_int_bits=getattr(limits, "max_int_bits", d.max_int_bits),
                        max_alloc=getattr(limits, "max_alloc", d.max_alloc), wall_s=float(limits.wall_s))


def run_sandboxed(sources: dict[str, str], entry: str, args: dict[str, Any], broker: Broker, *,
                  namespace: str = "swm2", limits: SkillLimits | None = None,
                  record_dir: str | None = None, backend: str | None = None) -> SkillRun:
    """Run ``entry`` of ``sources`` with JSON ``args``; every action goes through ``broker``.
    ``namespace``: "swm2" (the dialect's runtime) or "v1" (v1's runtime, for counterfactuals and parity).
    ``backend``: see ``select_backend``; ``SkillRun.backend`` says which one ran. A backend that cannot run here
    gives a failed run with ``error_type == "SandboxUnavailable"`` (nothing is executed)."""
    limits = limits or SkillLimits()
    if namespace not in NAMESPACES:
        raise ValueError(f"unknown namespace {namespace!r}")
    name = select_backend(backend)
    run = SkillRun(entry, dict(args), False, backend=name)
    started = time.time()
    if entry not in sources:
        run.error, run.error_type = f"skill {entry!r} not in the sources", "SkillValidationError"
        return run
    usable, why = (True, "") if name == "interp" else \
        ((not unavailable_reason(), unavailable_reason()) if name == "nsbox" else backend_status(name))
    if not usable:
        # fail closed: asked for by name, cannot run, and there is no fallback to exec in this process
        run.error_type = UNAVAILABLE
        run.error = (f"sandbox unavailable: skill backend {name!r} was requested but cannot run on this host "
                     f"({why}); nothing was executed (use backend 'interp', or unset ${BACKEND_ENV})")
    elif name == "interp":
        _run_interp(run, sources, entry, args, broker, namespace, limits)
    elif name == "nsbox":
        _run_nsbox(run, sources, entry, args, broker, namespace, limits, record_dir)
    else:
        _run_interp_proc(run, sources, entry, args, broker, namespace, limits, record_dir)
    run.wall_s = round(time.time() - started, 3)
    run.actions = list(broker.log)
    run.violations += [f"refused {e['action']}: {e['reason']}" for e in broker.refusals]
    run.ok = run.claimed_ok and not run.violations
    return run


def _run_interp(run: SkillRun, sources: dict[str, str], entry: str, args: dict[str, Any], broker: Broker,
                namespace: str, limits: SkillLimits) -> None:
    run.isolation = "interpreter (in process; no OS isolation)"
    out = run_interp(sources, entry, args, broker.handle, names=NAMESPACES[namespace],
                     limits=_interp_limits(limits))
    # recorded by the interpreter itself at the failing check(): the skill's own try/except cannot remove it
    run.violations += [f"check failed: {m[:200]}" for m in out["check_failed"]]
    run.claimed_ok = bool(out["ok"])
    run.result = out["result"]
    run.error, run.error_type = out["error"], out["error_type"]
    run.timed_out = bool(out["timed_out"])


def _sandbox_exec_profile(python: str) -> str:
    """macOS seatbelt profile of the interp-proc child: everything denied except executing that one interpreter
    and reading the Python installation, the system libraries and the two source files."""
    def q(p: str) -> str:
        return '"' + p.replace("\\", "\\\\").replace('"', '\\"') + '"'
    prefix = os.path.realpath(sys.base_prefix)
    reads = [f"(subpath {q(prefix)})", f"(subpath {q(os.path.dirname(os.path.dirname(python)))})",
             '(subpath "/usr/lib")', '(subpath "/System")', '(subpath "/Library/Apple")',
             '(subpath "/private/var/db/dyld")', '(literal "/")', '(literal "/dev/urandom")',
             '(literal "/dev/null")', '(literal "/dev/dtracehelper")',
             f"(literal {q(os.path.realpath(INTERP_CHILD))})", f"(literal {q(os.path.realpath(INTERP_SOURCE))})"]
    return ("(version 1)(deny default)"
            f"(allow process-exec (literal {q(python)}))"
            f"(allow file-read* {' '.join(reads)})"
            "(allow file-read-metadata)(allow sysctl-read)")


def _run_interp_proc(run: SkillRun, sources: dict[str, str], entry: str, args: dict[str, Any], broker: Broker,
                     namespace: str, limits: SkillLimits, record_dir: str | None) -> None:
    python = os.path.realpath(sys.executable)
    argv = [python, "-I", "-S", "-B", os.path.realpath(INTERP_CHILD)]
    if sys.platform == "darwin":
        if not os.path.exists(SANDBOX_EXEC):
            run.error_type, run.error = UNAVAILABLE, f"sandbox unavailable: {SANDBOX_EXEC} does not exist"
            return
        argv = [SANDBOX_EXEC, "-p", _sandbox_exec_profile(python)] + argv
        run.isolation = "interpreter in a child process (sandbox-exec deny-default, rlimits, scrubbed env)"
    else:
        run.isolation = "interpreter in a child process (rlimits, scrubbed env; no OS sandbox)"
    lim = _interp_limits(limits)
    job = {"sources": sources, "entry": entry, "args": args, "names": sorted(NAMESPACES[namespace]),
           "limits": dataclasses.asdict(lim),
           "rlimits": {"cpu_s": limits.cpu_s, "nofile": limits.nofile, "fsize_mb": 0}}

    def start(to_parent_w: int, to_child_r: int) -> subprocess.Popen:
        return subprocess.Popen(argv + [str(to_parent_w), str(to_child_r), os.path.realpath(INTERP_SOURCE)],
                                pass_fds=(to_parent_w, to_child_r), stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, cwd="/",
                                env={"LANG": "C.UTF-8", "PATH": "/usr/bin:/bin"}, start_new_session=True)
    _rpc(run, start, job, broker, limits, grace_s=2.0, timeout_code=None)


def _run_nsbox(run: SkillRun, sources: dict[str, str], entry: str, args: dict[str, Any], broker: Broker,
               namespace: str, limits: SkillLimits, record_dir: str | None) -> None:
    run.isolation = "linux-namespaces"
    builtins = list(SWM2_BUILTINS) if namespace == "swm2" else sorted(V1_RUNTIME_NAMES - set(DIALECT_HELPERS))
    helpers = list(DIALECT_HELPERS) if namespace == "swm2" else [h for h in DIALECT_HELPERS if h != "json_dumps"]
    job = {"sources": sources, "entry": entry, "args": args, "builtins": builtins, "helpers": helpers}

    def start(to_parent_w: int, to_child_r: int) -> subprocess.Popen:
        spec = SandboxSpec(
            argv=[PYTHON, "-I", "-S", "-B", CHILD_INSIDE, str(to_parent_w), str(to_child_r)],
            binds=[(str(CHILD), CHILD_INSIDE, False)], proc=False, inside_uid=None,
            env={"PATH": "/usr/bin", "LANG": "C.UTF-8", "HOME": "/work", "TMPDIR": "/work"},
            limits=Limits(wall_s=limits.wall_s, cpu_s=limits.cpu_s, mem_mb=limits.mem_mb, as_mb=limits.as_mb,
                          nproc=limits.nproc, pids=limits.pids, fsize_mb=limits.fsize_mb, nofile=limits.nofile,
                          tmp_mb=limits.tmp_mb),
            pass_fds=(to_parent_w, to_child_r), record_dir=record_dir)
        return popen(spec, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    _rpc(run, start, job, broker, limits, grace_s=5.0, timeout_code=124)


def _rpc(run: SkillRun, start: Callable[[int, int], subprocess.Popen], job: dict, broker: Broker,
         limits: SkillLimits, *, grace_s: float, timeout_code: int | None) -> None:
    """Start the child with the two pipe ends it inherits and serve its requests (the loop of
    ``swm2.sandbox.skills.run_skill``). ``timeout_code``: the exit code that means the sandbox's own wall clock
    fired (nsbox: 124); ``None``: this process is the wall clock (the child is killed at the deadline)."""
    to_parent_r, to_parent_w = os.pipe()
    to_child_r, to_child_w = os.pipe()
    started = time.time()
    try:
        os.set_inheritable(to_parent_w, True)
        os.set_inheritable(to_child_r, True)
        proc = start(to_parent_w, to_child_r)
    except BaseException as exc:                          # noqa: BLE001 -- no pipe end survives a failed start
        for fd in (to_parent_r, to_parent_w, to_child_r, to_child_w):
            try:
                os.close(fd)
            except OSError:
                pass
        if isinstance(exc, (SandboxUnavailable, OSError)):
            run.error_type = UNAVAILABLE
            run.error = f"sandbox unavailable: {type(exc).__name__}: {exc}; nothing was executed"
            return
        raise
    os.close(to_parent_w)
    os.close(to_child_r)
    reader = os.fdopen(to_parent_r, "rb")
    writer = os.fdopen(to_child_w, "wb", buffering=0)
    deadline = started + limits.wall_s + grace_s
    final: dict | None = None
    messages = 0
    killed = False
    try:
        try:
            writer.write((json.dumps(job, default=str) + "\n").encode())
        except BrokenPipeError:
            pass
        buf = b""
        while final is None:
            left = deadline - time.time()
            if left <= 0:
                run.violations.append("broker deadline passed")
                killed = True
                break
            ready, _, _ = select.select([reader], [], [], left)
            if not ready:
                continue
            chunk = os.read(to_parent_r, 65536)
            if not chunk:
                break
            buf += chunk
            if len(buf) > limits.max_line_bytes and b"\n" not in buf:
                run.violations.append("oversized message")
                break
            while b"\n" in buf and final is None:
                line, buf = buf.split(b"\n", 1)
                messages += 1
                if messages > limits.max_messages:
                    run.violations.append("too many messages")
                    final = {}
                    break
                try:
                    msg = json.loads(line)
                except ValueError:
                    run.violations.append("malformed message")
                    final = {}
                    break
                op = msg.get("op") if isinstance(msg, dict) else None
                if op == "call":
                    # review 3 (R2.8b ii): only the request is read; nothing else the child says is kept
                    reply = broker.handle(msg.get("action"), msg.get("args"))
                    try:
                        writer.write((json.dumps(reply, default=str) + "\n").encode())
                    except BrokenPipeError:
                        final = {}
                elif op == "check_failed":
                    run.violations.append(f"check failed: {str(msg.get('msg'))[:200]}")
                elif op == "result":
                    final = msg
                else:
                    run.violations.append(f"unknown message op {op!r}")
                    final = {}
    finally:
        for f in (writer, reader):
            try:
                f.close()
            except OSError:
                pass
        if killed or not final:
            # no result (deadline, protocol abuse, or a child that died): a child that is still alive is killed
            # now when this process is its wall clock; nsbox's own monitor gets its grace period first
            if timeout_code is None and proc.poll() is None:
                proc.kill()
        try:
            _, err = proc.communicate(timeout=max(1.0, deadline - time.time() + 2))
        except subprocess.TimeoutExpired:
            proc.kill()
            _, err = proc.communicate()
    run.exit_code = proc.returncode
    run.timed_out = (proc.returncode == timeout_code) if timeout_code is not None else killed
    run.stderr_tail = (err or b"").decode(errors="replace")[-2000:]
    if final:
        run.claimed_ok = bool(final.get("ok"))
        run.result = final.get("result")
        run.error = str(final.get("error") or "")
        run.error_type = str(final.get("error_type") or "")
        if run.error_type == "DeadlineExceeded":
            run.timed_out = True
    elif not run.error:
        run.error_type = "Timeout" if run.timed_out else "SandboxError"
        run.error = ("wall-clock limit reached" if run.timed_out else
                     f"sandbox exited {proc.returncode} without a result: {run.stderr_tail[-300:]}")


def broker_for(adapter: Any, execute: Callable[[str, dict], "tuple[bool, Any]"], capabilities: Iterable[str], *,
               max_actions: int = 40, dry_run: bool = False, contract: dict | None = None,
               skill_args: dict | None = None) -> EffectBroker:
    return EffectBroker(execute, capabilities, key_fn=adapter.action_key, is_write=adapter.is_write,
                        max_actions=max_actions, dry_run=dry_run, contract=contract, skill_args=skill_args,
                        normalize=adapter.normalize_request)


__all__ = ["EffectBroker", "run_sandboxed", "broker_for", "DRY_RUN_STOP", "CHILD", "BACKENDS", "BACKEND_ENV",
           "UNAVAILABLE", "set_backend", "select_backend", "requested_backend", "backend_status", "backend_family"]
