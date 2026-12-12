"""Brokered execution of learned skill code (P2 audit response: "learned code may act only through a broker").

    from swm2.sandbox.skills import Broker, SkillLimits, run_skill
    broker = Broker(env.execute, allowed_actions={"get_order_details", "cancel_pending_order"}, max_actions=10)
    run = run_skill(code, "cancel_pending_order", {"order_id": "o1", "reason": "x"}, broker=broker)

* The skill source (v1 dialect: call / require / check / SkillError / ToolError / json_loads, other skills by name)
  runs in a separate interpreter inside the namespace sandbox (nsbox): no network, no host files except /usr
  read-only, an empty private tmpfs work directory (/work) as the only writable place besides a private /tmp, a
  scrubbed environment (no API keys), rlimits on CPU, address space, open files, processes and file size, a cgroup
  with pids/memory caps, a wall clock, death with the parent. Nothing of the world-model store is reachable: the
  child gets the source text, the entry name and the JSON arguments, nothing else.
* Every environment action leaves the sandbox as one JSON line on a pipe and is executed here, in the parent, by
  the Broker, which refuses actions outside the skill's declared allowlist and any action beyond the budget, and
  records every request, refusal and failed check() (a check() failure is reported to the parent before the
  exception is raised, so a skill that catches it cannot hide it).
* The result a skill returns is its own claim. `SkillRun.ok` is true only if the child reported success AND the
  broker saw no policy violation; postconditions that matter must still be verified on the parent side (e.g. by a
  replay gate comparing environment state), because code inside the sandbox can forge any message it sends.
"""
from __future__ import annotations

import json
import os
import select
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from .runner import Limits, SandboxSpec, popen

CHILD = Path(__file__).resolve().with_name("skill_child.py")
CHILD_INSIDE = "/skill/child.py"
PYTHON = os.path.realpath("/usr/bin/python3")


@dataclass
class SkillLimits:
    wall_s: float = 20.0
    cpu_s: int = 10
    mem_mb: int = 256           # cgroup memory for the whole sandbox
    as_mb: int = 512            # RLIMIT_AS of the interpreter
    nproc: int = 1              # RLIMIT_NPROC of the sandbox uid: the interpreter itself, no fork, no threads
    pids: int = 8               # cgroup pids.max
    nofile: int = 32
    fsize_mb: int = 8
    tmp_mb: int = 16
    max_actions: int = 40       # broker budget (when the Broker is built here)
    max_messages: int = 1000    # anything the child sends, calls included
    max_line_bytes: int = 1 << 20
    max_obs_chars: int = 20000  # observation returned to the child, per call
    # backends "interp" / "interp-proc" of swm2.skills.sandbox_exec (the tree-walking interpreter; the fields above
    # other than wall_s, cpu_s, nofile, fsize_mb and the message limits apply to the namespace sandbox only)
    fuel: int = 2_000_000           # nodes evaluated + items iterated
    max_depth: int = 40             # nested skill-level calls
    max_str_chars: int = 1_000_000  # one string, and any serialised value
    max_collection: int = 100_000   # elements of one list / dict / tuple / set
    max_int_bits: int = 4096
    max_alloc: int = 128_000_000    # cumulative allocation budget


ActionFn = Callable[[str, dict], "tuple[bool, Any]"]


class Broker:
    """Executes environment actions on behalf of sandboxed code, in this process. Enforces a per-skill allowlist
    and an action budget; keeps a log of every request."""

    def __init__(self, execute: ActionFn, allowed_actions: Iterable[str], max_actions: int = 40,
                 max_obs_chars: int = 20000):
        self.execute = execute
        self.allowed = frozenset(allowed_actions)
        self.max_actions = int(max_actions)
        self.max_obs_chars = max_obs_chars
        self.executed = 0
        self.log: list[dict] = []          # {"action", "args", "verdict": executed|refused, "ok", "reason"}

    def handle(self, action: Any, args: Any) -> dict:
        if not isinstance(action, str) or not isinstance(args, dict):
            return self._refuse(str(action), {}, "malformed request")
        if action not in self.allowed:
            return self._refuse(action, args, f"action not in this skill's allowlist {sorted(self.allowed)}")
        if self.executed >= self.max_actions:
            return self._refuse(action, args, f"action budget of {self.max_actions} exhausted")
        self.executed += 1
        try:
            ok, obs = self.execute(action, args)
        except Exception as exc:                                     # noqa: BLE001 - an env bug is a failed action
            ok, obs = False, f"{type(exc).__name__}: {exc}"
        if not isinstance(obs, (str, int, float, bool, type(None), list, dict)):
            obs = str(obs)
        text = obs if isinstance(obs, str) else json.dumps(obs, default=str)
        if len(text) > self.max_obs_chars:
            obs = text[:self.max_obs_chars] + "...[truncated]"
        self.log.append({"action": action, "args": args, "verdict": "executed", "ok": bool(ok)})
        return {"ok": bool(ok), "obs": obs}

    def _refuse(self, action: str, args: dict, reason: str) -> dict:
        self.log.append({"action": action, "args": args, "verdict": "refused", "ok": False, "reason": reason})
        return {"refused": reason}

    @property
    def refusals(self) -> list[dict]:
        return [e for e in self.log if e["verdict"] == "refused"]


@dataclass
class SkillRun:
    skill: str
    args: dict
    ok: bool
    result: Any = None
    error: str = ""
    error_type: str = ""
    actions: list[dict] = field(default_factory=list)        # the broker's log (executed and refused)
    violations: list[str] = field(default_factory=list)      # refused actions, failed checks, protocol abuse
    claimed_ok: bool = False                                  # what the child reported
    exit_code: int | None = None
    timed_out: bool = False
    wall_s: float = 0.0
    stderr_tail: str = ""
    backend: str = ""                                         # which executor ran it: nsbox | interp | interp-proc
    isolation: str = ""                                       # what confined it (namespaces, interpreter, ...)


def run_skill(code: str | dict[str, str], entry: str, args: dict, allowed_actions: Iterable[str] | None = None,
              limits: SkillLimits | None = None, broker: Broker | ActionFn | None = None, *,
              record_dir: str | None = None) -> SkillRun:
    """Run `entry` from `code` (one source, or {name: source} for composition) with JSON `args`, sandboxed, with
    environment actions brokered. `broker` is a Broker, or a bare action function `execute(name, args) ->
    (ok, obs)` wrapped in a Broker with `allowed_actions` and `limits.max_actions`."""
    limits = limits or SkillLimits()
    if not isinstance(broker, Broker):
        if broker is None:
            def broker(_a, _k):                                      # noqa: E306 - no environment: every call fails
                return False, "no environment attached"
        broker = Broker(broker, allowed_actions or (), limits.max_actions, limits.max_obs_chars)
    elif allowed_actions is not None and frozenset(allowed_actions) != broker.allowed:
        raise ValueError("allowed_actions given twice and different (Broker and argument)")
    sources = {entry: code} if isinstance(code, str) else dict(code)
    if entry not in sources:
        return SkillRun(entry, dict(args), False, error=f"skill {entry!r} not in the sources",
                        error_type="SkillValidationError")
    run = SkillRun(entry, dict(args), False, backend="nsbox", isolation="linux-namespaces")
    to_parent_r, to_parent_w = os.pipe()
    to_child_r, to_child_w = os.pipe()
    os.set_inheritable(to_parent_w, True)
    os.set_inheritable(to_child_r, True)
    spec = SandboxSpec(
        argv=[PYTHON, "-I", "-S", "-B", CHILD_INSIDE, str(to_parent_w), str(to_child_r)],
        binds=[(str(CHILD), CHILD_INSIDE, False)], proc=False, inside_uid=None,
        env={"PATH": "/usr/bin", "LANG": "C.UTF-8", "HOME": "/work", "TMPDIR": "/work"},
        limits=Limits(wall_s=limits.wall_s, cpu_s=limits.cpu_s, mem_mb=limits.mem_mb, as_mb=limits.as_mb,
                      nproc=limits.nproc, pids=limits.pids, fsize_mb=limits.fsize_mb, nofile=limits.nofile,
                      tmp_mb=limits.tmp_mb),
        pass_fds=(to_parent_w, to_child_r), record_dir=record_dir)
    started = time.monotonic()                      # never the settable wall clock: a clock step must not
    try:                                            # stretch or shrink a deadline
        proc = popen(spec, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    except BaseException:                           # SandboxUnavailable, OSError: no pipe end is left open
        for fd in (to_parent_r, to_parent_w, to_child_r, to_child_w):
            os.close(fd)
        raise
    os.close(to_parent_w)
    os.close(to_child_r)
    reader = os.fdopen(to_parent_r, "rb")
    writer = os.fdopen(to_child_w, "wb", buffering=0)
    deadline = started + limits.wall_s + 5          # the sandbox's own wall clock fires first; this is a backstop
    final: dict | None = None
    messages = 0
    try:
        try:
            writer.write((json.dumps({"sources": sources, "entry": entry, "args": args}) + "\n").encode())
        except BrokenPipeError:
            pass
        buf = b""
        while final is None:
            left = deadline - time.monotonic()
            if left <= 0:
                run.violations.append("broker deadline passed")
                break
            ready, _, _ = select.select([reader], [], [], left)
            if not ready:
                continue
            chunk = os.read(to_parent_r, 65536)
            if not chunk:
                break                                               # the child exited or was killed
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
        try:
            _, err = proc.communicate(timeout=max(1.0, deadline - time.monotonic() + 2))
        except subprocess.TimeoutExpired:
            proc.kill()
            _, err = proc.communicate()
    run.exit_code = proc.returncode
    run.timed_out = proc.returncode == 124
    run.wall_s = round(time.monotonic() - started, 3)
    run.stderr_tail = (err or b"").decode(errors="replace")[-2000:]
    run.actions = list(broker.log)
    run.violations += [f"refused {e['action']}: {e['reason']}" for e in broker.refusals]
    if final:
        run.claimed_ok = bool(final.get("ok"))
        run.result = final.get("result")
        run.error = str(final.get("error") or "")
        run.error_type = str(final.get("error_type") or "")
    elif not run.error:
        run.error_type = "Timeout" if run.timed_out else "SandboxError"
        run.error = ("wall-clock limit reached" if run.timed_out else
                     f"sandbox exited {proc.returncode} without a result: {run.stderr_tail[-300:]}")
    run.ok = run.claimed_ok and not run.violations
    return run


__all__ = ["Broker", "SkillLimits", "SkillRun", "run_skill"]
