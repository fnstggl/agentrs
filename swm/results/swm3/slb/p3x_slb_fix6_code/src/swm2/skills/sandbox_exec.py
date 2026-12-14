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
import logging
import os
import select
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from swm2.sandbox.runner import Limits, SandboxSpec, SandboxUnavailable, popen, unavailable_reason
from swm2.sandbox.skills import (PYTHON, BoundedTail, Broker, SkillLimits, SkillRun, finish_child, loggable_args,
                                 unclean_exit, wait_readable)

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
                 obs_filter: Callable[[str, dict, bool, Any, list], Any] | None = None,
                 read_only: bool = False):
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
        # SWM3 thick skills: a READ-ONLY skill (a gather skill; any record without a declared write) gets no write
        # through, whatever capability matches: the request is refused before it reaches the environment
        self.read_only = bool(read_only)
        self.write_attempts: list[str] = []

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
        if write and self.read_only:
            self.write_attempts.append(str(key)[:200])
            self.contract_violations.append(f"read-only skill attempted the write {str(key)[:200]}")
            self.log.append({"action": action, "args": loggable_args(args), "verdict": "refused", "ok": False,
                             "key": str(key)[:500], "write": True, "obs": "",
                             "reason": "read-only skill: writes are refused"})
            return {"refused": "read-only skill: writes are refused"}
        if write and self.checker is not None:
            why = self.checker.check(action, args, key)
            if why:
                self.contract_violations.append(why)
                self.log.append({"action": action, "args": loggable_args(args), "verdict": "refused", "ok": False,
                                 "key": str(key)[:500], "write": True, "obs": "",
                                 "reason": ("contract violation: " + why)[:2000]})
                return {"refused": "contract violation: " + why}
        if self.dry_run and write:
            self.reached_write = True
            self.log.append({"action": action, "args": loggable_args(args), "verdict": "dry_run_stop", "ok": False,
                             "key": key, "write": True, "obs": ""})
            return {"refused": DRY_RUN_STOP}
        if self.executed >= self.max_actions:
            return self._refuse(action, args, f"action budget of {self.max_actions} exhausted")
        self.executed += 1
        # audit INT-7 / INT2-7: the action is in the log BEFORE the environment is called, so nothing the
        # environment returns or raises -- an observation that cannot be used, an ``ok`` whose bool() raises, a
        # BaseException (cancellation, KeyboardInterrupt) after it wrote -- can leave an executed write out of it
        # (contract checking, read-back, accounting). ``ok`` / ``obs`` are filled in afterwards.
        entry = {"action": action, "args": args, "verdict": "executed", "ok": False, "key": key, "write": write,
                 "obs": ""}
        self.log.append(entry)
        unusable = ""
        try:
            ok, obs = self.execute(action, args)
        except Exception as exc:  # noqa: BLE001 - an env bug is a failed action
            ok, obs = False, f"{type(exc).__name__}: {exc}"
        except BaseException as exc:
            entry["obs"] = f"<interrupted: {type(exc).__name__}>"
            raise
        try:
            ok = bool(ok)
        except Exception as exc:  # noqa: BLE001 -- e.g. an array: "the truth value ... is ambiguous"
            ok, unusable, obs = False, f"ok flag: {type(exc).__name__}", ""
        entry["ok"] = ok
        try:
            if not isinstance(obs, (str, int, float, bool, type(None), list, dict)):
                obs = str(obs)
        except Exception as exc:  # noqa: BLE001 -- an object whose str() raises
            unusable, obs = type(exc).__name__, ""
        if self.obs_filter is not None:
            obs = self.obs_filter(action, args, ok, obs, [e for e in self.log if e is not entry])
        try:
            text = obs if isinstance(obs, str) else json.dumps(obs, default=str)
        except Exception as exc:  # noqa: BLE001 -- non-JSON keys, a cycle, too deep, an int json refuses
            unusable, text = type(exc).__name__, ""
        if unusable:
            text = obs = f"<unusable observation: {unusable}>"
        if len(text) > self.max_obs_chars:
            obs = text[:self.max_obs_chars] + "...[truncated]"
        entry["obs"] = text[:self.max_obs_chars]
        if self.checker is not None:
            self.checker.record(action, args, ok, text[:self.max_obs_chars], write, key)
        if unusable:                                    # fail safe: the action ran and is logged; the run stops
            return {"refused": f"{action} was executed but its observation cannot be serialised ({unusable})"}
        return {"ok": ok, "obs": obs}


# ----------------------------------------------------------------------------------------------- backends
# Three executors behind one interface (``run_sandboxed``); every one of them sends every action to ``broker.handle``
# in THIS process, so capabilities, the action budget, the dry run and the effect contract are enforced identically.
#
#   nsbox        ``_child.py`` (exec of the skill source: full Python) inside swm2.sandbox (Linux namespaces). The
#                isolation is the kernel's. Linux only.
#   interp       ``interp.py`` (a tree-walking interpreter of the dialect: no exec / eval, plain data only, fuel and
#                size limits) in this process. Any OS. No OS isolation: the guarantee is the interpreter's.
#   interp-proc  the same interpreter in a child process (``_interp_child.py``): scrubbed environment, own rlimits,
#                wall-clock kill and resident-memory watchdog by this process and, on macOS, a ``sandbox-exec``
#                deny-default profile (no network, no file writes, no fork / exec, no stat outside the Python
#                installation). A second layer under the interpreter; opt-in.
#
# Selection (``select_backend``): the ``backend`` argument, else ``set_backend(...)``, else $SWM2_SKILL_BACKEND, else
# nsbox where a probe run works, else interp. A backend that was asked for by name and cannot run is an error
# recorded on the run (``error_type == "SandboxUnavailable"``, fail closed); there is never a fallback to exec in
# this process. The two interpreter backends run the same semantics (one validation "family"); nsbox runs real
# Python. A skill validated under one family is re-validated before it runs under the other (admission.py records
# ``meta["validated_backend"]``; plugin.py refuses on a mismatch).
BACKENDS = ("nsbox", "interp", "interp-proc")
BACKEND_ENV = "SWM2_SKILL_BACKEND"
# audit round 2 (fail-closed caveat): with $SWM2_SKILL_BACKEND_STRICT=1 (or set_strict(True)) automatic selection
# never falls back from nsbox to the interpreter: where nsbox cannot run, a run fails closed (SandboxUnavailable).
# Without it the fallback stays, but it is visible: one logged warning per reason and ``SkillRun.backend_fallback``.
STRICT_ENV = "SWM2_SKILL_BACKEND_STRICT"
_log = logging.getLogger("swm2.skills.sandbox_exec")
_strict: bool | None = None
_warned: set[str] = set()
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
    """Backends with the same execution semantics validate for each other: "python" (nsbox) or "interp".
    Anything else (empty, mis-cased, "mixed:...", garbage) is "unknown": it matches NO backend's family, so a
    record that carries it is not executable until it is revalidated (audit INT-10)."""
    if name in ("interp", "interp-proc"):
        return "interp"
    return "python" if name == "nsbox" else "unknown"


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


def set_strict(value: bool | None) -> None:
    """Process-wide override of $SWM2_SKILL_BACKEND_STRICT (config); ``None`` returns to the environment."""
    global _strict
    _strict = None if value is None else bool(value)


def strict_backend() -> bool:
    if _strict is not None:
        return _strict
    return os.environ.get(STRICT_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def select_backend_explained(backend: str | None = None) -> tuple[str, str]:
    """(backend, fallback): the backend ``run_sandboxed`` will use and, when automatic selection could not use
    nsbox, why ("" otherwise). Asked for by name: that one, whether or not it can run here (a run then fails
    closed with ``SandboxUnavailable``). Automatic: nsbox when it works on this host; else interp with a logged
    warning -- unless strict (``strict_backend``): then nsbox stays selected and the run fails closed."""
    name = requested_backend(backend)
    if name is not None:
        return name, ""
    usable, why = backend_status("nsbox")
    if usable or strict_backend():
        return "nsbox", ""
    why = f"nsbox unavailable ({why}); the interpreter backend 'interp' is used instead (no OS isolation)"
    if why not in _warned:
        _warned.add(why)
        _log.warning("skill backend fallback: %s. Set %s=1 to forbid this fallback.", why, STRICT_ENV)
    return "interp", why


def select_backend(backend: str | None = None) -> str:
    """The backend ``run_sandboxed`` will use (see ``select_backend_explained``)."""
    return select_backend_explained(backend)[0]


def _interp_limits(limits: SkillLimits) -> InterpLimits:
    d = InterpLimits()
    return InterpLimits(fuel=getattr(limits, "fuel", d.fuel), max_depth=getattr(limits, "max_depth", d.max_depth),
                        max_str=getattr(limits, "max_str_chars", d.max_str),
                        max_collection=getattr(limits, "max_collection", d.max_collection),
                        max_int_bits=getattr(limits, "max_int_bits", d.max_int_bits),
                        # bytes; never above the interpreter's own default (audit INT-4: bounded memory)
                        max_alloc=min(getattr(limits, "max_alloc", d.max_alloc), d.max_alloc),
                        # the result / one request must fit one pipe line of interp-proc: same limit in both (INT-9)
                        max_wire=max(1024, int(getattr(limits, "max_line_bytes", 1 << 20)) - 4096),
                        wall_s=float(limits.wall_s),
                        # audit INT2-5b: the same CPU-time verdict under interp and interp-proc
                        cpu_s=float(getattr(limits, "cpu_s", 0) or 0))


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
    name, fallback = select_backend_explained(backend)
    bad_args = _bad_args(args)
    run = SkillRun(entry, {} if bad_args else dict(args), False, backend=name, backend_fallback=fallback)
    started = time.time()
    if entry not in sources:
        run.error, run.error_type = f"skill {entry!r} not in the sources", "SkillValidationError"
        return run
    if bad_args:                                        # audit INT-11: a failed run, nothing executed, no exception
        run.error, run.error_type = f"bad arguments or type error: {bad_args}", "TypeError"
        return run
    usable, why = (True, "") if name == "interp" else \
        ((not unavailable_reason(), unavailable_reason()) if name == "nsbox" else backend_status(name))
    if not usable:
        # fail closed: asked for by name, cannot run, and there is no fallback to exec in this process
        run.error_type = UNAVAILABLE
        asked = "was requested" if requested_backend(backend) else f"is required (${STRICT_ENV} forbids the " \
                                                                   "fallback to the interpreter)"
        run.error = (f"sandbox unavailable: skill backend {name!r} {asked} but cannot run on this host "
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


def _bad_args(args: Any) -> str:
    """"" when ``args`` is a dict with string keys of plain JSON values; else why not. A non-JSON value (a set,
    bytes, an object) is refused: it used to reach the skill as its ``str()`` (audit INT-11b)."""
    if not isinstance(args, dict) or not all(isinstance(k, str) for k in args):
        return "arguments must be a dict with string keys"
    try:
        json.dumps(args)
    except (TypeError, ValueError, RecursionError) as e:
        return f"arguments must be plain JSON data ({type(e).__name__}: {str(e)[:200]})"
    return ""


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
    # audit INT-8: no global (allow file-read-metadata) -- stat() of anything outside the paths above is denied
    # too. Probed on this host: python -I -S -B starts and imports the child's modules without it.
    return ("(version 1)(deny default)"
            f"(allow process-exec (literal {q(python)}))"
            f"(allow file-read* {' '.join(reads)})"
            "(allow sysctl-read)")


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
           "rlimits": {"cpu_s": limits.cpu_s, "nofile": limits.nofile, "fsize_mb": 0, "as_mb": limits.as_mb}}

    def start(to_parent_w: int, to_child_r: int) -> subprocess.Popen:
        return subprocess.Popen(argv + [str(to_parent_w), str(to_child_r), os.path.realpath(INTERP_SOURCE)],
                                pass_fds=(to_parent_w, to_child_r), stdin=subprocess.DEVNULL,
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, cwd="/",
                                env={"LANG": "C.UTF-8", "PATH": "/usr/bin:/bin"}, start_new_session=True)
    _rpc(run, start, job, broker, limits, grace_s=2.0, timeout_code=None, rss_limit_mb=limits.as_mb)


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
            pass_fds=(to_parent_w, to_child_r), record_dir=record_dir, seccomp="skill")
        return popen(spec, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    _rpc(run, start, job, broker, limits, grace_s=5.0, timeout_code=124)


_libproc: Any = None


# The resident-memory watchdog of interp-proc (audit INT-4; round 2 "RSS watchdog"). The parent reads the child's
# resident size every RSS_POLL_S and kills it once it is within RSS_HEADROOM_MB of the limit, so the resident size
# AT THE KILL stays at or under the limit as long as the child grows by less than RSS_HEADROOM_MB between two polls.
# What the interpreter child can grow by between two polls is capped by construction: everything it allocates is
# charged to its byte budget (InterpLimits.max_alloc, at most 64 MB for a whole run: sandbox_exec._interp_limits)
# except about 100 bytes of small objects per fuel unit (a few MB in 10 ms). RSS_HEADROOM_MB is that whole budget
# plus 8 MB, so for a limit of at least 4 * RSS_HEADROOM_MB (288 MB; the default is 512 MB, killed at 440 MB) the
# bound does not depend on how fast the child allocates. For a smaller limit the kill threshold is 3/4 of the
# limit and the overshoot is bounded by the byte budget instead (tested). Fail closed: a child whose resident size
# cannot be read RSS_UNREADABLE_POLLS times in a row while it is alive is killed and the run fails.
RSS_POLL_S = 0.01
RSS_HEADROOM_MB = 72.0
RSS_UNREADABLE_POLLS = 3


def _rss_kill_above(limit_mb: float) -> float:
    return float(limit_mb) - min(RSS_HEADROOM_MB, float(limit_mb) / 4)


def _child_rss_mb(pid: int) -> float:
    """Resident memory of a child process in MB (0.0 when it cannot be read): /proc on Linux, libproc on macOS."""
    global _libproc
    try:
        if sys.platform.startswith("linux"):
            with open(f"/proc/{pid}/statm") as fh:
                return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 20
        if sys.platform == "darwin":
            import ctypes
            if _libproc is None:
                _libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
            buf = (ctypes.c_uint64 * 12)()              # struct proc_taskinfo: virtual size, resident size, ...
            if _libproc.proc_pidinfo(int(pid), 4, ctypes.c_uint64(0), buf, 96) == 96:     # PROC_PIDTASKINFO
                return buf[1] / 2 ** 20
    except Exception:  # noqa: BLE001 -- the watchdog is a second layer; never an error of the run
        pass
    return 0.0


def _rpc(run: SkillRun, start: Callable[[int, int], subprocess.Popen], job: dict, broker: Broker,
         limits: SkillLimits, *, grace_s: float, timeout_code: int | None,
         rss_limit_mb: float | None = None) -> None:
    """Start the child with the two pipe ends it inherits and serve its requests (the loop of
    ``swm2.sandbox.skills.run_skill``). ``timeout_code``: the exit code that means the sandbox's own wall clock
    fired (nsbox: 124); ``None``: this process is the wall clock (the child is killed at the deadline).
    ``rss_limit_mb`` (interp-proc; audit INT-4): this process is also the memory limit -- it polls the child's
    resident size every RSS_POLL_S and kills it RSS_HEADROOM_MB before the limit (macOS enforces no memory rlimit);
    a child whose resident size cannot be read is killed too (fail closed)."""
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
    tail = BoundedTail()                                # audit round 2 (SBX2-1): the child's stderr, bounded
    rss_mb, next_rss, rss_unreadable = 0.0, 0.0, 0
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
            if rss_limit_mb:
                if time.time() >= next_rss:
                    next_rss = time.time() + RSS_POLL_S
                    rss_mb = _child_rss_mb(proc.pid)
                    if rss_mb > _rss_kill_above(rss_limit_mb):
                        run.violations.append("memory limit exceeded")
                        break
                    # fail closed: no reading of a child that is alive = no memory limit = no run
                    rss_unreadable = rss_unreadable + 1 if (rss_mb <= 0.0 and proc.poll() is None) else 0
                    if rss_unreadable >= RSS_UNREADABLE_POLLS:
                        run.violations.append("memory watchdog cannot read the child's resident size")
                        break
                left = min(left, RSS_POLL_S)
            if not wait_readable(reader, proc, tail, left):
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
                    if timeout_code is None and msg.get("error_type") == "Timeout":
                        # the child's own clock says one host operation cannot finish in time (interp.py
                        # HostCallTimeout): this process is the wall clock -- it kills the child, as at the deadline
                        killed = True
                        proc.kill()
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
        # never communicate(): it buffers everything the child wrote to stderr in THIS process. The interpreter
        # child has no wall clock of its own after its result: it gets 2 s to exit, then it is killed
        finish_child(proc, tail, 2.0 if (final and timeout_code is None and not killed)
                     else max(1.0, deadline - time.time() + 2))
    run.exit_code = proc.returncode
    run.timed_out = (proc.returncode == timeout_code) if timeout_code is not None else killed
    run.stderr_tail, run.stderr_truncated = tail.text(2000), tail.truncated
    if final:
        run.claimed_ok = bool(final.get("ok"))
        run.result = final.get("result")
        run.error = str(final.get("error") or "")
        run.error_type = str(final.get("error_type") or "")
        if run.error_type == "DeadlineExceeded":
            run.timed_out = True
        # audit round 2 (SBX2-4): a reported success counts only if the child then exited cleanly within limits
        unclean = unclean_exit(proc.returncode, run.timed_out) if run.claimed_ok else ""
        if unclean:
            run.violations.append(unclean)
            run.error_type, run.error = ("Timeout" if run.timed_out else "SandboxError"), unclean
    elif "memory limit exceeded" in run.violations:
        run.error_type = "MemoryLimitExceeded"
        run.error = (f"the child's resident memory ({rss_mb:.0f} MB) passed the kill threshold of "
                     f"{_rss_kill_above(rss_limit_mb):.0f} MB (limit {rss_limit_mb} MB): it was killed")
    elif "memory watchdog cannot read the child's resident size" in run.violations:
        run.error_type = "MemoryWatchdogUnavailable"
        run.error = ("the resident size of the child could not be read, so its memory limit cannot be enforced: "
                     "it was killed (fail closed)")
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
           "UNAVAILABLE", "set_backend", "select_backend", "requested_backend", "backend_status", "backend_family",
           "STRICT_ENV", "set_strict", "strict_backend", "select_backend_explained"]
