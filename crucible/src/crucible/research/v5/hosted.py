"""Hosted learners: the instrument's episode driver for learners whose code is not trusted (MASTER_SPEC Parts 15.2,
15.4, 16; SP-15.8, DEF-O-10).

`evaluator.run_remote_episode` drives a learner object in the harness process, which also holds the evaluator
channel and is the evaluator's parent: an adversarial learner there finds the evaluator handle through the garbage
collector, reads its verified score and partition, the evaluator's environment and memory (measured by the
security workstream's control `evaluator_internals`). That driver is for the instrument's own scripted controls.
A learner given as code to evaluate is *hosted* instead:

    with HostedLearner("crucible.research.v5.learners:make", {"arch": "weights", "seed": 0}) as h:
        t = ev.open_episode(entry, seed, budget=k)
        rec = run_hosted_episode(ev, t, h, learn=True, seed=7)     # the evaluator's verified result

The learner is constructed and runs only in a child process under the learner jail of `crucible.sandbox.learnerhost`
(`learner_jail`): its own unprivileged uid, claimed per instance machine-wide (`learnerhost._instance_uid`); Landlock
with read-only system libraries, the standard library, site-packages through a view without any crucible
distribution, the learner client SDK tree (`learnerhost.JAIL_FILES`: no world, domain, economy, rapid, research or
evaluator code) and the learner's own `code_dirs`; one private read-write directory; no /proc, no sockets, no new
processes. The child runs `crucible.sandbox.learnersdk.hosted_child`. Before DEFECTS DEF-O-32 the child read the whole
crucible source tree (`fresh._source_for_jail`) - reference solvers, generators, graders, the evaluator - and every
hosted learner shared one uid. The child holds no channel to the evaluator: it asks
the harness for participant operations over its stdin/stdout control pipe, and the harness relays only the
participant operations of the one ticket it opened (`RELAYED`) to the evaluator's participant channel; the ticket
never reaches the child. The harness parses only bounded JSON lines from the child and never deserialises anything
else; what the learner reports is diagnostics, outcomes come from the evaluator. Learner methods the harness may
call (`call`) are limited to `CALLS`, whose results are JSON data.

Limits: process isolation on a shared kernel; the jail needs root, Landlock and seccomp (elsewhere `HostedLearner`
raises `isolation.JailUnavailable` - fail closed); a host whose jail would expose crucible sources raises
`learnerhost.LearnerHostError` (fail closed); no GPU learners. The entry must be importable from the jail tree or from
`code_dirs`.
"""
from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

RELAYED = ("agents", "observe", "tools", "execute", "advance", "observe_since")
CALLS = ("parameters_digest", "state_summary", "report", "arch")
MAX_LINE = 4 * 2**20

_BOOT = ("import json, sys; sys.path[:0] = [sys.argv[1], sys.argv[2]] + json.loads(sys.argv[3]); "
         "from crucible.sandbox.learnersdk import hosted_child; hosted_child()")


# The child (inside the jail) is `crucible.sandbox.learnersdk.hosted_child` with `learnersdk.RelayEnv`: this module is
# not readable from the jail (DEF-O-32).


# ====================================================================== the harness side
class HostedError(RuntimeError):
    pass


class HostedLearner:
    """A learner constructed by ``entry`` ("module:function", called with ``kw``) inside a jailed child process."""

    def __init__(self, entry: str, kw: dict | None = None, *, timeout: float = 600.0, code_dirs: tuple[str, ...] = ()):
        from ...sandbox import isolation as ISO
        from ...sandbox import learnerhost as LH
        from .evaluator import isolated_env
        from .fresh import _tmp_root
        if entry.count(":") != 1:
            raise ValueError("entry is 'module:function'")
        ok, why = ISO.available()
        if not ok:
            raise ISO.JailUnavailable(why)
        self.timeout = float(timeout)
        self.cfg_path = self.uid = None
        sealed, roots = LH._protected()
        why = LH._exposure([os.path.realpath(d) for d in code_dirs], sealed, roots)
        if why:
            raise LH.LearnerHostError(f"a learner code directory would expose crucible sources to the jail: {why}")
        self.uid = LH._instance_uid("hosted-learner")          # one uid per hosted learner (DEF-O-15 class)
        try:
            root = _tmp_root()
            self.base = tempfile.mkdtemp(prefix="crucible-v5-host-", dir=root)
            home, tmp = os.path.join(self.base, "home"), os.path.join(self.base, "tmp")
            os.makedirs(home)
            os.makedirs(tmp)
            env = isolated_env(home)
            shutil.rmtree(os.path.dirname(env["TMPDIR"]), ignore_errors=True)
            env.update(TMPDIR=tmp, CRUCIBLE_CACHE=os.path.join(tmp, "cache"))
            jail = LH.learner_jail(self.uid, self.base, code_dirs, protected=(sealed, roots))
            self.cfg_path = ISO._write_cfg(jail["cfg"])
            py = jail["python"]
            cmd = [sys.executable, "-I", "-S", "-B", ISO.JAIL, self.cfg_path, py, "-I", "-S", "-B", "-c", _BOOT,
                   jail["sdk"], jail["site"], json.dumps(list(jail["code"].values()))]
            self._err_path = os.path.join(root, os.path.basename(self.base) + ".stderr")
            self._err = open(self._err_path, "wb")
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err,
                                         env=env, cwd=home)
            self._send({"entry": entry, "kw": dict(kw or {})})
            hello = self._read()
            if not hello.get("ready"):
                raise HostedError(f"the hosted learner did not start: {hello}")
            self.child_pid, self.child_uid = int(hello["pid"]), int(hello["uid"])
        except BaseException:
            self.close()
            raise

    # -- control pipe
    def _send(self, obj) -> None:
        self.proc.stdin.write((json.dumps(obj) + "\n").encode())
        self.proc.stdin.flush()

    def _read(self) -> dict:
        deadline = time.monotonic() + self.timeout
        buf = b""
        fd = self.proc.stdout.fileno()
        while not buf.endswith(b"\n"):
            left = deadline - time.monotonic()
            if left <= 0:
                raise HostedError("the hosted learner timed out")
            r, _, _ = select.select([fd], [], [], left)
            if not r:
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                raise HostedError(f"the hosted learner exited: {self.stderr_tail()}")
            buf += chunk
            if len(buf) > MAX_LINE:
                raise HostedError("the hosted learner sent an oversized control line")
        lines = buf.split(b"\n")
        if len(lines) > 2:                       # one request at a time: more than one line is a protocol error
            raise HostedError("the hosted learner sent more than one control line")
        obj = json.loads(lines[0].decode())
        if not isinstance(obj, dict):
            raise HostedError("a control line is a JSON object")
        return obj

    def stderr_tail(self) -> str:
        try:
            with open(self._err_path, "rb") as fh:
                fh.seek(0, 2)
                fh.seek(max(0, fh.tell() - 2000))
                return fh.read().decode(errors="replace")
        except (OSError, AttributeError):
            return ""

    # -- operations
    def episode(self, ev, ticket: str, *, learn: bool, seed: int, budget: int | None = None) -> dict:
        """Run one episode of the hosted learner on the evaluator-held `ticket`, relaying only its participant
        operations. Returns the learner-side record (diagnostics)."""
        self._send({"cmd": "episode", "learn": bool(learn), "seed": int(seed), "budget": budget})
        relayed = 0
        while True:
            msg = self._read()
            if "p" in msg:
                op, args = msg.get("p"), msg.get("a")
                if op not in RELAYED or not isinstance(args, list):
                    r = {"ok": False, "error": f"{op!r} is not a participant operation"}
                else:
                    r = ev.part.call(op, ticket, *args)
                    relayed += 1
                self._send(r)
                continue
            if "done" in msg:
                return dict(msg["done"], relayed_operations=relayed)
            raise HostedError(f"hosted episode failed: {msg.get('error', msg)}")

    def call(self, method: str) -> Any:
        if method not in CALLS:
            raise HostedError(f"{method!r} is not a hosted call")
        self._send({"cmd": "call", "method": method})
        msg = self._read()
        if "value" not in msg:
            raise HostedError(f"hosted call failed: {msg.get('error', msg)}")
        return msg["value"]

    def close(self) -> None:
        p = getattr(self, "proc", None)
        if p is not None and p.poll() is None:
            try:
                self._send({"cmd": "close"})
                p.wait(timeout=10)
            except Exception:  # noqa: BLE001
                p.kill()
                p.wait(timeout=10)
        shutil.rmtree(getattr(self, "base", ""), ignore_errors=True)
        err = getattr(self, "_err", None)
        if err is not None:
            err.close()
            try:
                os.unlink(self._err_path)
            except OSError:
                pass
        if self.cfg_path:
            try:
                os.unlink(self.cfg_path)
            except OSError:
                pass
        if getattr(self, "uid", None) is not None:
            from ...sandbox import learnerhost as LH
            LH._release_uid(self.uid)
            self.uid = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def run_hosted_episode(ev, ticket: str, host: HostedLearner, *, learn: bool = False, seed: int = 0,
                       budget: int | None = None) -> dict:
    """The evaluator's verified record of one hosted episode (the learner never holds the evaluator channel)."""
    host.episode(ev, ticket, learn=learn, seed=seed, budget=budget)
    return ev.result(ticket)
