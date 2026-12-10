"""Stage 6: execute a skill in swm2.sandbox behind an effect broker (diagnosis §4.3; audit §4).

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

import json
import os
import select
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Iterable

from swm2.sandbox.runner import Limits, SandboxSpec, popen
from swm2.sandbox.skills import PYTHON, Broker, SkillLimits, SkillRun

from .dialect import DIALECT_HELPERS, NAMESPACES, SWM2_BUILTINS, V1_RUNTIME_NAMES, capability_matches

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


def run_sandboxed(sources: dict[str, str], entry: str, args: dict[str, Any], broker: Broker, *,
                  namespace: str = "swm2", limits: SkillLimits | None = None,
                  record_dir: str | None = None) -> SkillRun:
    """Run ``entry`` of ``sources`` with JSON ``args`` in the sandbox; every action goes through ``broker``.
    ``namespace``: "swm2" (the dialect's runtime) or "v1" (v1's runtime, for counterfactuals and parity)."""
    limits = limits or SkillLimits()
    if namespace not in NAMESPACES:
        raise ValueError(f"unknown namespace {namespace!r}")
    builtins = list(SWM2_BUILTINS) if namespace == "swm2" else sorted(V1_RUNTIME_NAMES - set(DIALECT_HELPERS))
    helpers = list(DIALECT_HELPERS) if namespace == "swm2" else [h for h in DIALECT_HELPERS if h != "json_dumps"]
    run = SkillRun(entry, dict(args), False)
    if entry not in sources:
        run.error, run.error_type = f"skill {entry!r} not in the sources", "SkillValidationError"
        return run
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
    started = time.time()
    proc = popen(spec, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    os.close(to_parent_w)
    os.close(to_child_r)
    reader = os.fdopen(to_parent_r, "rb")
    writer = os.fdopen(to_child_w, "wb", buffering=0)
    deadline = started + limits.wall_s + 5
    final: dict | None = None
    messages = 0
    try:
        try:
            writer.write((json.dumps({"sources": sources, "entry": entry, "args": args, "builtins": builtins,
                                      "helpers": helpers}, default=str) + "\n").encode())
        except BrokenPipeError:
            pass
        buf = b""
        while final is None:
            left = deadline - time.time()
            if left <= 0:
                run.violations.append("broker deadline passed")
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
        try:
            _, err = proc.communicate(timeout=max(1.0, deadline - time.time() + 2))
        except subprocess.TimeoutExpired:
            proc.kill()
            _, err = proc.communicate()
    run.exit_code = proc.returncode
    run.timed_out = proc.returncode == 124
    run.wall_s = round(time.time() - started, 3)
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


def broker_for(adapter: Any, execute: Callable[[str, dict], "tuple[bool, Any]"], capabilities: Iterable[str], *,
               max_actions: int = 40, dry_run: bool = False, contract: dict | None = None,
               skill_args: dict | None = None) -> EffectBroker:
    return EffectBroker(execute, capabilities, key_fn=adapter.action_key, is_write=adapter.is_write,
                        max_actions=max_actions, dry_run=dry_run, contract=contract, skill_args=skill_args,
                        normalize=adapter.normalize_request)


__all__ = ["EffectBroker", "run_sandboxed", "broker_for", "DRY_RUN_STOP", "CHILD"]
