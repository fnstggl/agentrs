"""The verifier role (E11/v5 C16; contract v4 5.6 T8, 5.7): the formal kernel and its registry in an evaluator-side
process of their own.

Run inside its own jail by the launcher (`serve(ctl, s_fds, store, ...)`, `Cluster.start_verifier`), under its own
claimed uid. Its private directory - mode 0700, owned by that uid - holds:
- `foundation.mm`: the foundation, written by the orchestrator;
- `sealed_targets.json`: optional sealed target statements (evaluator side, never shown);
- `registry.json`: the registry file, rewritten after every append;
- `anchor.json`: the registry anchor. The orchestrator also keeps a copy outside the file (R2-F4).
No learner, simulator or evaluator can read it.

Learners reach the kernel only through the submission channels the launcher hands them (C6F1 frames,
`crucible6_client.formal`):
- ``hello`` returns the FormalEnv spec: observation shapes and the action count. No names, no verdict reasons;
- ``submit`` takes the canonical c6thm/1 text as a uint8 array (ASCII bytes). No pickle and no Python object ever
  crosses. It returns the verdict status and the registry index, and reasons only if the experiment declares them;
- ``reset`` and ``step`` drive a FormalEnv hosted here, one per channel. They return observation arrays plus the
  declared signal and done; the kernel verdict stays evaluator-side.
The process runs no submitter-controlled code: its read set is the crucible6 sources and the world modules, never
a learner's code tree.

Every request is handled on the main thread under caps:
- input size: `max_text` bytes, checked before any parsing, plus the frame bound;
- the kernel Budget (steps, proof length, stack, expression, hypotheses, text length);
- a per-request CPU-time cap (`time_cap_s`, ITIMER_PROF): beyond it the verdict is UNKNOWN(time);
- MemoryError gives UNKNOWN(memory). After either, the registry is reloaded from its file against the recorded
  anchor, so an interrupted request never leaves a partial entry.
The role's RLIMIT_AS and RLIMIT_CPU (launcher) bound the process as a whole.

Control requests (orchestrator, JSON lines):
- ``status`` (registry length, head, anchor, sealed-target count, requests served);
- ``battery`` (verify texts without appending: the T7 determinism digest across processes);
- ``discoveries`` (registry entries equal to a sealed target);
- ``dump`` (the registry file's sha256);
- ``close``.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import signal
import socket
import threading

import numpy as np

from crucible6_client import frames

MAX_FRAME_EXTRA = 1 << 16
UNKNOWN_TIME, UNKNOWN_MEMORY, TOO_LARGE = "time", "memory", "text_len"


class _Timeout(BaseException):
    pass


def _on_prof(signum, frame):
    raise _Timeout()


class _Verifier:
    def __init__(self, store: str, scope: str, time_cap_s: float, max_text: int, reasons: bool):
        from crucible6.formal import kernel
        from crucible6.formal.registry import Registry
        self.kernel, self.Registry = kernel, Registry
        self.dir, self.scope = store, scope
        with open(os.path.join(store, "foundation.mm"), "rb") as fh:
            self.fd = kernel.Foundation(fh.read())
        self.budget = kernel.Budget()
        self.time_cap_s, self.max_text, self.reasons = float(time_cap_s), int(max_text), bool(reasons)
        self.reg = Registry(self.fd, scope)
        self.anchor = self.reg.anchor()
        self._persist()
        self.sealed = []
        p = os.path.join(store, "sealed_targets.json")
        if os.path.exists(p):
            with open(p) as fh:
                self.sealed = [str(s) for s in json.load(fh)]
        self.envs: dict = {}
        self.served = 0

    # ---------------------------------------------------------------- registry file and anchor
    def _persist(self) -> None:
        for name, data in (("registry.json", self.reg.dumps()),
                           ("anchor.json", json.dumps(self.reg.anchor(), sort_keys=True).encode())):
            tmp = os.path.join(self.dir, f".{name}.tmp")
            with open(tmp, "wb") as fh:
                fh.write(data)
            os.replace(tmp, os.path.join(self.dir, name))
        self.anchor = self.reg.anchor()

    def _reload(self) -> None:
        with open(os.path.join(self.dir, "registry.json"), "rb") as fh:
            self.reg = self.Registry.loads(fh.read(), self.fd, self.budget, expected=self.anchor)
        for env in self.envs.values():
            env.registry = self.reg

    def _capped(self, fn):
        """fn() under the per-request CPU-time cap; (result, None) or (None, 'time' | 'memory')."""
        signal.setitimer(signal.ITIMER_PROF, self.time_cap_s)
        try:
            return fn(), None
        except _Timeout:
            return None, UNKNOWN_TIME
        except MemoryError:
            return None, UNKNOWN_MEMORY
        finally:
            signal.setitimer(signal.ITIMER_PROF, 0)

    # ---------------------------------------------------------------- learner channel requests
    def submit(self, raw: bytes, submitter: str) -> dict:
        self.served += 1
        if len(raw) > self.max_text:
            return {"status": "UNKNOWN", "cap": TOO_LARGE}
        try:
            text = raw.decode("ascii")
        except UnicodeDecodeError:
            return {"status": "REJECT", **({"reason": "malformed"} if self.reasons else {})}
        before = len(self.reg)
        out, cap = self._capped(lambda: self.reg.submit_text(text, self.budget, submitter, 0))
        if cap is not None:
            self._reload()
            return {"status": "UNKNOWN", "cap": cap}
        v, idx = out
        if len(self.reg) > before:
            self._persist()
        rep = {"status": v.status, "index": idx}
        if self.reasons:
            rep["reason"] = v.reason
        return rep

    def env_reset(self, ch: int) -> dict:
        from crucible6.formal.env import FormalEnv
        if ch not in self.envs:
            self.envs[ch] = FormalEnv(self.fd, self.reg)
        obs, cap = self._capped(lambda: self.envs[ch].reset(goal=None))
        if cap is not None:
            self._reload()
            raise RuntimeError(f"reset exceeded the {cap} cap")
        return obs

    def env_step(self, ch: int, a: int):
        env = self.envs.get(ch)
        if env is None:
            raise ValueError("reset first")
        before = len(self.reg)
        out, cap = self._capped(lambda: env.step(int(a)))
        if cap is not None:
            self._reload()
            raise RuntimeError(f"step exceeded the {cap} cap")
        obs, signal_, done, _info = out                  # the verdict in info stays evaluator-side
        if len(self.reg) > before:
            self._persist()
        return obs, int(signal_), bool(done)

    def spec(self) -> dict:
        from crucible6.formal.env import FormalEnv
        env = FormalEnv(self.fd, self.reg)
        obs = env.reset(goal=None)
        return {"n_actions": int(env.n_actions), "obs_shapes": {k: list(np.asarray(v).shape) for k, v in obs.items()},
                "foundation": self.fd.hash}

    # ---------------------------------------------------------------- orchestrator requests
    def battery(self, texts) -> dict:
        """Submit `texts` in order to a fresh scratch registry (the live one is untouched): the verdict rows and their
        digest, which must be identical in every process (T7 across processes)."""
        scratch, rows = self.Registry(self.fd, self.scope), []
        for t in texts:
            out, cap = self._capped(lambda t=t: scratch.submit_text(str(t), self.budget, "battery", 0))
            if cap:
                rows.append(["UNKNOWN", cap, "", 0, [], None])
                continue
            v, idx = out
            rows.append([v.status, v.reason, v.detail, int(v.steps), sorted(v.deps or ()), idx])
        body = json.dumps(rows, sort_keys=True, separators=(",", ":"))
        return {"n": len(rows), "digest": hashlib.sha256(body.encode()).hexdigest(), "rows": rows,
                "scratch_anchor": scratch.anchor()}

    def status(self) -> dict:
        return {"n": len(self.reg), "head": self.reg.head, "anchor": self.reg.anchor(), "sealed": len(self.sealed),
                "served": self.served, "pid": os.getpid(), "uid": os.getuid()}

    def discoveries(self) -> list:
        targets = set(self.sealed)
        return [e.index for e in self.reg.entries if " ".join(e.stmt) in targets]


def _channel_reader(sock, idx: int, q: "queue.Queue", max_frame: int) -> None:
    """Feed requests of one submission channel to the main thread; replies go back through `reply`."""
    while True:
        try:
            h, a = frames.recv(sock, max_frame)
        except frames.FrameError as e:
            if e.fatal:
                q.put(("closed", idx, None, None))
                return
            q.put(("bad", idx, {"error": str(e)[:200]}, None))
            continue
        except OSError:
            q.put(("closed", idx, None, None))
            return
        q.put(("req", idx, h, a))


def serve(ctl, s_fds=(), store: str = ".", scope: str = "", time_cap_s: float = 10.0, max_text: int = 1 << 22,
          reasons: bool = False) -> None:
    signal.signal(signal.SIGPROF, _on_prof)
    v = _Verifier(store, scope, time_cap_s, max_text, reasons)
    socks = {i: socket.socket(fileno=int(fd)) for i, fd in enumerate(s_fds)}
    max_frame = int(max_text) + MAX_FRAME_EXTRA
    q: queue.Queue = queue.Queue()
    for i, s in socks.items():
        threading.Thread(target=_channel_reader, args=(s, i, q, max_frame), daemon=True, name=f"s-channel-{i}").start()

    def control():
        while True:
            req = ctl.recv()
            q.put(("ctl", -1, req, None))
            if req is None or req.get("op") == "close":
                return
    ctl.send({"ok": True, "serving": "verifier", "pid": os.getpid(), "uid": os.getuid(), "foundation": v.fd.hash,
              "anchor": v.reg.anchor(), "sealed": len(v.sealed)})
    threading.Thread(target=control, daemon=True, name="control").start()
    while True:
        kind, idx, h, a = q.get()
        if kind == "ctl":
            if h is None or h.get("op") == "close":
                if h is not None:
                    ctl.send({"ok": True})
                return
            op = h.get("op")
            try:
                if op == "status":
                    ctl.send(dict(v.status(), ok=True))
                elif op == "battery":
                    ctl.send(dict(v.battery(h.get("texts") or []), ok=True))
                elif op == "discoveries":
                    ctl.send({"ok": True, "indices": v.discoveries()})
                elif op == "dump":
                    with open(os.path.join(store, "registry.json"), "rb") as fh:
                        ctl.send({"ok": True, "sha256": hashlib.sha256(fh.read()).hexdigest(), "anchor": v.anchor})
                else:
                    ctl.send({"ok": False, "error": f"unknown verifier request {op!r}"})
            except Exception as e:  # noqa: BLE001
                ctl.send({"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"})
            continue
        sock = socks[idx]
        if kind == "closed":
            continue
        if kind == "bad":
            _send(sock, {"op": "error", "ok": False, "error": h["error"]})
            continue
        op, seq = h.get("op"), h.get("seq")
        try:
            if op == "hello":
                rep, arrays = {"op": "hello", "ok": True, "spec": v.spec()}, None
            elif op == "submit":
                txt = a.get("text")
                if txt is None or set(a) != {"text"} or txt.dtype != np.uint8 or txt.ndim != 1 or \
                        set(h) - {"op", "seq", "arrays"}:
                    raise ValueError("a submission is exactly one uint8 array 'text' (canonical c6thm/1 bytes)")
                rep, arrays = dict(v.submit(txt.tobytes(), f"channel-{idx}"), op="submit", ok=True), None
            elif op == "reset":
                rep, arrays = {"op": "reset", "ok": True}, v.env_reset(idx)
            elif op == "step":
                obs, sig, done = v.env_step(idx, int(h["action"]))
                rep, arrays = {"op": "step", "ok": True, "signal": sig, "done": done}, obs
            else:
                raise ValueError(f"unknown operation {str(op)[:40]!r}")
        except Exception as e:  # noqa: BLE001
            rep, arrays = {"op": "error", "ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}, None
        rep["seq"] = seq
        _send(sock, rep, arrays)


def _send(sock, header, arrays=None) -> None:
    try:
        frames.send(sock, header, {k: np.ascontiguousarray(np.asarray(x, np.int32)) for k, x in (arrays or {}).items()})
    except OSError:
        pass
