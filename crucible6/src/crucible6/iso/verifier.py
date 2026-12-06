"""The verifier role (E11/v5 C16, E11/v6; contract v4 5.6 T8, 5.7): the formal kernel and its registry in an
evaluator-side process of their own.

Run inside its own jail by the launcher (`serve(ctl, s_fds, store, ...)`, `Cluster.start_verifier`), under its own
claimed uid. Its private directory - mode 0700, owned by that uid - holds:
- `foundation.mm`: the foundation, written by the orchestrator;
- `sealed_targets.json`: optional sealed target statements (evaluator side, never shown);
- `registry.log`: the registry, append-only (a header line, then one JSON line per entry);
- `anchor.json`: the registry anchor. The orchestrator also keeps a copy outside the file (R2-F4).
No learner, simulator or evaluator can read it.

Learners reach the kernel only through the submission channels the launcher hands them (C6F1 frames,
`crucible6_client.formal`):
- ``hello`` returns the FormalEnv spec;
- ``submit`` takes canonical c6thm/1 text as a uint8 array; it returns the status and the registry index, and
  reasons only if declared;
- ``reset`` and ``step`` drive a FormalEnv hosted here, one per channel.
The process runs no submitter-controlled code. By default a verifier serves ONE learner. A verifier shared by
isolated learners would be a deterministic channel between them: the reply index carried 12/12 bits
(M4_E11v5_REVIEW). The launcher refuses that unless the experiment declares sharing.

Availability (E11/v6; review R-E11v5-1). No learner can stop the verifier serving the orchestrator or other learners:
- **Inbound.** Each channel's reader thread feeds a bounded queue (IN_MAX requests) and stops reading while it is
  full. The learner's own sends then block, and nothing grows here.
- **Outbound.** Replies go to a per-channel outbox drained by that channel's writer thread; the main thread never
  blocks on a socket. A channel whose outbox exceeds OUT_MAX bytes (its peer is not reading) is dropped: its socket
  is closed, its queue cleared and its FormalEnv released. So is a channel whose peer closes.
- **Fairness.** The main thread serves channels round robin, one request at a time, and gives orchestrator requests
  priority.
- **Control.** `status` is answered by the control thread itself, from a snapshot, so it answers even while the
  main thread is busy.

Caps and bounds (E11/v5 C16(f), E11/v6; review R-E11v5-2):
- input size: `max_text` bytes, checked before parsing, plus the frame bound;
- the kernel Budget;
- a per-request CPU-time cap (`time_cap_s`, ITIMER_PROF) on the kernel's verify; beyond it the verdict is
  UNKNOWN(time) and nothing has changed. An ACCEPTed text is then appended by `Registry.submit` with SIGPROF
  blocked. That repeats the same, already bounded, kernel work, so an interrupted request never leaves a partial
  entry and no reload is needed;
- registry budgets per run and per learner (entries and canonical-text bytes; `registry_budget`, defaults
  REGISTRY_BUDGET). A learner's channels share one quota (`learners`: channel index -> learner id; by default one
  channel per learner). A submission beyond them is UNKNOWN(registry), without being verified;
- the registry file is append-only and bounded by the run budget.
A FormalEnv step interrupted by the cap ends its episode. If the registry changed under it, the registry is rebuilt
from the log under its own cap (`reload_cap_s`); if that is exceeded, the verifier fails closed and refuses every
further request. MemoryError gives UNKNOWN(memory). The role's RLIMIT_AS and RLIMIT_CPU bound the process as a whole.

Control requests (orchestrator, JSON lines): ``status`` (answered by the control thread; registry bytes and per-learner
usage included), ``battery`` (verify texts into a fresh scratch registry: the cross-process determinism digest),
``discoveries``, ``dump`` (writes the c6reg/1 snapshot `registry.json` and returns its sha256), ``set_cap``
{time_cap_s} (the experiment's per-request CPU cap from now on), ``close``.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import signal
import socket
import threading
import time

import numpy as np

from crucible6_client import frames

MAX_FRAME_EXTRA = 1 << 16
IN_MAX = 8                                  # pending requests per channel before its reader stops reading
OUT_MAX = 4 << 20                           # unread reply bytes per channel before it is dropped
UNKNOWN_TIME, UNKNOWN_MEMORY, TOO_LARGE, OVER_BUDGET = "time", "memory", "text_len", "registry"
# registry budget (WS-H / WS-O store integration contract, H.json "store_integration_for_O"): per run and per learner
REGISTRY_BUDGET = {"run_entries": 4096, "run_bytes": 64 << 20, "learner_entries": 1024, "learner_bytes": 16 << 20}


class _Timeout(BaseException):
    pass


def _on_prof(signum, frame):
    raise _Timeout()


class _Channel:
    """One submission channel: a reader feeding a bounded queue, a writer draining a bounded outbox."""

    def __init__(self, idx: int, sock, max_frame: int, wake: threading.Event, learner: str = ""):
        self.idx, self.sock, self.max_frame, self.wake = idx, sock, max_frame, wake
        self.learner = learner or str(idx)
        self.inbox: queue.Queue = queue.Queue(maxsize=IN_MAX)
        self.out: list = []
        self.out_bytes, self.dead, self.why = 0, False, None
        self.lock = threading.Condition()
        self.entries = self.bytes = 0
        threading.Thread(target=self._read, daemon=True, name=f"s-read-{idx}").start()
        threading.Thread(target=self._write, daemon=True, name=f"s-write-{idx}").start()

    def _read(self) -> None:
        while not self.dead:
            try:
                h, a = frames.recv(self.sock, self.max_frame)
                item = ("req", h, a)
            except frames.FrameError as e:
                if e.fatal:
                    self.drop("peer closed or sent an unframeable stream")
                    return
                item = ("bad", {"error": str(e)[:200]}, None)
            except OSError:
                self.drop("peer gone")
                return
            while not self.dead:
                try:
                    self.inbox.put(item, timeout=0.5)       # blocks while full: backpressure on the learner
                    self.wake.set()
                    break
                except queue.Full:
                    continue

    def _write(self) -> None:
        while True:
            with self.lock:
                while not self.out and not self.dead:
                    self.lock.wait()
                if self.dead:
                    return
                data = self.out.pop(0)
                self.out_bytes -= len(data)
            try:
                self.sock.sendall(data)
            except OSError:
                self.drop("send failed")
                return

    def send(self, header, arrays=None) -> None:
        if self.dead:
            return
        data = frames.encode(header, {k: np.ascontiguousarray(np.asarray(x, np.int32))
                                      for k, x in (arrays or {}).items()})
        with self.lock:
            if self.out_bytes + len(data) > OUT_MAX:
                over = True
            else:
                self.out.append(data)
                self.out_bytes += len(data)
                over = False
                self.lock.notify()
        if over:
            self.drop(f"peer does not read its replies (outbox over {OUT_MAX} bytes)")

    def drop(self, why: str) -> None:
        with self.lock:
            if self.dead:
                return
            self.dead, self.why = True, why
            self.out.clear()
            self.out_bytes = 0
            self.lock.notify_all()
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass
        while True:
            try:
                self.inbox.get_nowait()
            except queue.Empty:
                break
        self.wake.set()


class _Verifier:
    def __init__(self, store: str, scope: str, time_cap_s: float, max_text: int, reasons: bool, budget: dict,
                 reload_cap_s: float):
        self.usage: dict = {}                       # learner id -> [entries, bytes]
        from crucible6.formal import kernel
        from crucible6.formal.registry import Registry
        self.kernel, self.Registry = kernel, Registry
        self.dir, self.scope = store, scope
        with open(os.path.join(store, "foundation.mm"), "rb") as fh:
            self.fd = kernel.Foundation(fh.read())
        self.budget = kernel.Budget()
        self.time_cap_s, self.max_text, self.reasons = float(time_cap_s), int(max_text), bool(reasons)
        self.limits = dict(REGISTRY_BUDGET, **(budget or {}))
        self.reload_cap_s = float(reload_cap_s)
        self.reg = Registry(self.fd, scope)
        self.run_entries = self.run_bytes = 0
        self.failed = None
        self.reloads = 0
        self.log = os.path.join(store, "registry.log")
        with open(self.log, "w") as fh:
            fh.write(json.dumps({"schema": "c6reglog/1", "foundation": self.fd.hash, "scope": scope}) + "\n")
        self._anchor()
        self.sealed = []
        p = os.path.join(store, "sealed_targets.json")
        if os.path.exists(p):
            with open(p) as fh:
                self.sealed = [str(s) for s in json.load(fh)]
        self.envs: dict = {}
        self.served = 0

    # ---------------------------------------------------------------- registry log and anchor
    def _anchor(self) -> None:
        self.anchor = self.reg.anchor()
        tmp = os.path.join(self.dir, ".anchor.json.tmp")
        with open(tmp, "w") as fh:
            json.dump(self.anchor, fh, sort_keys=True)
        os.replace(tmp, os.path.join(self.dir, "anchor.json"))

    def _append(self, idx: int, submitter: str) -> None:
        e = self.reg.entries[idx]
        row = {"text": self.reg.blob(e.proof_hash).decode("ascii"), "submitter": e.submitter, "tick": e.tick,
               "digest": e.digest}
        with open(self.log, "a") as fh:                     # append-only: one line per entry
            fh.write(json.dumps(row, sort_keys=True) + "\n")
        self._anchor()

    def _rebuild(self) -> None:
        """Rebuild the registry from the log (the rare path: a FormalEnv step interrupted while it appended), under
        its own CPU cap; fail closed if it does not finish."""
        def replay():
            reg = self.Registry(self.fd, self.scope)
            with open(self.log) as fh:
                rows = [json.loads(ln) for ln in fh][1:]
            for i, r in enumerate(rows):
                v, idx = reg.submit_text(r["text"], self.budget, r["submitter"], r["tick"])
                if idx != i or reg.entries[i].digest != r["digest"]:
                    raise RuntimeError(f"registry log entry {i} does not reproduce")
            return reg
        self.reloads += 1
        signal.setitimer(signal.ITIMER_PROF, self.reload_cap_s)
        try:
            self.reg = replay()
        except _Timeout:
            self.failed = f"registry reload exceeded its {self.reload_cap_s} s cap"
        except Exception as e:  # noqa: BLE001
            self.failed = f"registry reload failed: {type(e).__name__}"
        finally:
            signal.setitimer(signal.ITIMER_PROF, 0)
        for env in self.envs.values():
            env.registry = self.reg

    def _capped(self, fn):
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
    def _over(self, ch: _Channel, n: int) -> bool:
        L, (le, lb) = self.limits, self.usage.get(ch.learner, (0, 0))
        return le >= L["learner_entries"] or lb + n > L["learner_bytes"] or self.run_entries >= L["run_entries"] or \
            self.run_bytes + n > L["run_bytes"]

    def _count(self, ch: _Channel, n: int) -> None:
        u = self.usage.setdefault(ch.learner, [0, 0])
        u[0] += 1
        u[1] += n
        ch.entries += 1
        ch.bytes += n
        self.run_entries += 1
        self.run_bytes += n

    def dump(self) -> dict:
        """The c6reg/1 snapshot of the registry (`registry.json`, written atomically) and its sha256."""
        data = self.reg.dumps()
        tmp = os.path.join(self.dir, ".registry.json.tmp")
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, os.path.join(self.dir, "registry.json"))
        return {"sha256": hashlib.sha256(data).hexdigest(), "anchor": self.anchor, "bytes": len(data),
                "log_bytes": os.path.getsize(self.log)}

    def submit(self, ch: _Channel, raw: bytes) -> dict:
        self.served += 1
        if len(raw) > self.max_text:
            return {"status": "UNKNOWN", "cap": TOO_LARGE}
        if self._over(ch, len(raw)):
            return {"status": "UNKNOWN", "cap": OVER_BUDGET}
        try:
            text = raw.decode("ascii")
        except UnicodeDecodeError:
            return {"status": "REJECT", **({"reason": "malformed"} if self.reasons else {})}

        def check():                                         # parse and verify: both under the cap
            try:
                thm = self.kernel.parse_theorem(text)
            except self.kernel.FormalError:
                return None, None
            return thm, self.kernel.verify(self.fd, self.reg, thm, self.budget)
        out, cap = self._capped(check)
        if cap is not None:
            return {"status": "UNKNOWN", "cap": cap}
        thm, v = out
        if thm is None:
            return {"status": "REJECT", **({"reason": "malformed"} if self.reasons else {})}
        idx = None
        if v.accepted:
            before = len(self.reg)
            old = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGPROF})
            try:
                v, idx = self.reg.submit(thm, self.budget, f"channel-{ch.idx}", 0)
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, old)
            if len(self.reg) > before:
                self._count(ch, len(raw))
                self._append(idx, f"channel-{ch.idx}")
        rep = {"status": v.status, "index": idx}
        if self.reasons:
            rep["reason"] = v.reason
        return rep

    def env_reset(self, ch: _Channel) -> dict:
        from crucible6.formal.env import FormalEnv
        if ch.idx not in self.envs:
            self.envs[ch.idx] = FormalEnv(self.fd, self.reg, submitter=f"channel-{ch.idx}")
        obs, cap = self._capped(lambda: self.envs[ch.idx].reset(goal=None))
        if cap is not None:
            raise RuntimeError(f"reset exceeded the {cap} cap")
        return obs

    def env_step(self, ch: _Channel, a: int):
        env = self.envs.get(ch.idx)
        if env is None:
            raise ValueError("reset first")
        if self._over(ch, 0):
            raise RuntimeError("the registry budget is exhausted")
        before = len(self.reg)
        out, cap = self._capped(lambda: env.step(int(a)))
        if cap is not None:
            self.envs.pop(ch.idx, None)                    # the episode ends
            if len(self.reg) != before:
                self._rebuild()
            raise RuntimeError(f"step exceeded the {cap} cap; the episode ended")
        obs, signal_, done, _info = out
        if len(self.reg) > before:
            idx = len(self.reg) - 1
            self._count(ch, len(self.reg.blob(self.reg.entries[idx].proof_hash)))
            self._append(idx, f"channel-{ch.idx}")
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
        digest, which must be identical in every process."""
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

    def discoveries(self) -> list:
        targets = set(self.sealed)
        return [e.index for e in self.reg.entries if " ".join(e.stmt) in targets]


def _rss_kb() -> int:
    try:
        with open("/proc/self/status") as fh:
            return int(next(ln.split()[1] for ln in fh if ln.startswith("VmRSS:")))
    except (OSError, StopIteration):
        return -1


def serve(ctl, s_fds=(), store: str = ".", scope: str = "", time_cap_s: float = 10.0, max_text: int = 1 << 22,
          reasons: bool = False, registry_budget: dict | None = None, reload_cap_s: float = 60.0,
          learners=None) -> None:
    signal.signal(signal.SIGPROF, _on_prof)
    v = _Verifier(store, scope, time_cap_s, max_text, reasons, registry_budget or {}, reload_cap_s)
    wake = threading.Event()
    max_frame = int(max_text) + MAX_FRAME_EXTRA
    learners = list(learners or [])
    chans = [_Channel(i, socket.socket(fileno=int(fd)), max_frame, wake,
                      str(learners[i]) if i < len(learners) else str(i)) for i, fd in enumerate(s_fds)]
    ctlq: queue.Queue = queue.Queue(maxsize=64)
    ctl_lock = threading.Lock()
    snap = {"n": 0, "head": v.reg.head, "anchor": v.anchor, "served": 0, "busy": None, "t": time.time()}

    def reply(obj):
        with ctl_lock:
            ctl.send(obj)

    def snapshot():
        snap.update(n=len(v.reg), head=v.reg.head, anchor=v.anchor, served=v.served, failed=v.failed,
                    run_entries=v.run_entries, run_bytes=v.run_bytes, bytes=v.run_bytes, reloads=v.reloads,
                    usage={k: {"entries": e, "bytes": b} for k, (e, b) in v.usage.items()}, t=time.time())

    def status():
        return dict(snap, ok=True, pid=os.getpid(), uid=os.getuid(), sealed=len(v.sealed), rss_kb=_rss_kb(),
                    channels=[{"idx": c.idx, "alive": not c.dead, "why": c.why, "pending": c.inbox.qsize(),
                               "outbox": c.out_bytes, "entries": c.entries, "bytes": c.bytes} for c in chans])

    def control():
        while True:
            req = ctl.recv()
            if req is None or req.get("op") == "close":
                ctlq.put(("close", req))
                wake.set()
                return
            if req.get("op") == "status":                   # never waits for the main thread
                reply(status())
                continue
            try:
                ctlq.put(("ctl", req), timeout=5)
            except queue.Full:
                reply({"ok": False, "error": "busy: too many pending orchestrator requests"})
            wake.set()
    reply({"ok": True, "serving": "verifier", "pid": os.getpid(), "uid": os.getuid(), "foundation": v.fd.hash,
           "anchor": v.reg.anchor(), "sealed": len(v.sealed)})
    threading.Thread(target=control, daemon=True, name="control").start()
    rr = 0
    while True:
        wake.wait(1.0)
        wake.clear()
        while True:                                         # orchestrator requests first
            try:
                kind, h = ctlq.get_nowait()
            except queue.Empty:
                break
            if kind == "close":
                for c in chans:
                    c.drop("closing")
                if h is not None:
                    reply({"ok": True})
                return
            op = h.get("op")
            snap["busy"] = op
            try:
                if op == "battery":
                    reply(dict(v.battery(h.get("texts") or []), ok=True))
                elif op == "discoveries":
                    reply({"ok": True, "indices": v.discoveries()})
                elif op == "dump":
                    reply(dict(v.dump(), ok=True))
                elif op == "set_cap":
                    v.time_cap_s = float(h["time_cap_s"])
                    reply({"ok": True, "time_cap_s": v.time_cap_s})
                else:
                    reply({"ok": False, "error": f"unknown verifier request {op!r}"})
            except Exception as e:  # noqa: BLE001
                reply({"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"})
            snap["busy"] = None
        served_any = False
        for k in range(len(chans)):                         # one request per channel, round robin
            c = chans[(rr + k) % len(chans)]
            if c.dead:
                for idx in [c.idx] if c.idx in v.envs else []:
                    v.envs.pop(idx, None)                   # the channel's FormalEnv is released
                continue
            try:
                kind, h, a = c.inbox.get_nowait()
            except queue.Empty:
                continue
            served_any = True
            snap["busy"] = f"channel-{c.idx}"
            if kind == "bad":
                c.send({"op": "error", "ok": False, "error": h["error"]})
                continue
            op, seq = h.get("op"), h.get("seq")
            c0 = time.process_time()
            try:
                if v.failed:
                    raise RuntimeError(f"the verifier failed closed: {v.failed}")
                if op == "hello":
                    rep, arrays = {"op": "hello", "ok": True, "spec": v.spec()}, None
                elif op == "submit":
                    txt = a.get("text")
                    if txt is None or set(a) != {"text"} or txt.dtype != np.uint8 or txt.ndim != 1 or \
                            set(h) - {"op", "seq", "arrays"}:
                        raise ValueError("a submission is exactly one uint8 array 'text' (canonical c6thm/1 bytes)")
                    rep, arrays = dict(v.submit(c, txt.tobytes()), op="submit", ok=True), None
                elif op == "reset":
                    rep, arrays = {"op": "reset", "ok": True}, v.env_reset(c)
                elif op == "step":
                    obs, sig, done = v.env_step(c, int(h["action"]))
                    rep, arrays = {"op": "step", "ok": True, "signal": sig, "done": done}, obs
                else:
                    raise ValueError(f"unknown operation {str(op)[:40]!r}")
            except Exception as e:  # noqa: BLE001
                rep, arrays = {"op": "error", "ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}, None
            rep["seq"] = seq
            c.send(rep, arrays)
            snap["last_request_cpu_s"] = round(time.process_time() - c0, 4)
            snapshot()
            snap["busy"] = None
        rr = (rr + 1) % max(1, len(chans))
        if served_any:
            wake.set()                                       # more may be pending: loop without waiting
