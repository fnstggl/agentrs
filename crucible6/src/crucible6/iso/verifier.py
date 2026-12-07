"""The verifier role (E11/v5 C16, E11/v6; contract v4 5.6 T8, 5.7): the formal kernel and its registry in an
evaluator-side process of their own.

Run inside its own jail by the launcher (`serve(ctl, s_fds, store, ...)`, `Cluster.start_verifier`), under its own
claimed uid. Its private directory - mode 0700, owned by that uid - holds:
- `foundation.mm`: the foundation, written by the orchestrator;
- `sealed_targets.json`: optional sealed target statements (evaluator side, never shown);
- `registry.log`, `anchor.json` (and `registry.json` after a `dump`): WS-H's BoundedStore
  (crucible6.formal.store; C6-ISO-11). The log is append-only (c6reglog/1), and the anchor is replaced after each
  commit. The orchestrator also keeps a copy of the anchor outside the file (R2-F4). A fresh store is created per
  verifier start.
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
- a per-request CPU-time cap (`time_cap_s`, ITIMER_PROF) on parsing and the kernel's verify; beyond it the verdict
  is UNKNOWN(time) and nothing has changed. An ACCEPTed text is then appended through the store with SIGPROF
  blocked, and committed (log line, fsync, anchor) outside the cap. That repeats the same, already bounded, kernel
  work, so a capped submission never needs recovery;
- the registry budget (`registry_budget`: RegistryBudget fields entries, bytes, learner_entries, learner_bytes;
  defaults 4,096 / 64 MiB per run and 1,024 / 16 MiB per learner). `learners` maps submitters (channel-i) to learner
  ids, so a learner's channels share one quota; by default one channel per learner. The store refuses a submission
  beyond the budget: UNKNOWN with cap 'registry'. A duplicate of a registered theorem still returns ACCEPT with its
  earlier index;
- a FormalEnv step interrupted by the cap ends its episode. If the registry changed under it, BoundedStore.restore()
  truncates it to the last committed entry, with no kernel replay. On an anchor mismatch the store fails closed:
  every later submission is UNKNOWN(registry), and status shows it.
MemoryError gives UNKNOWN(memory). The role's RLIMIT_AS and RLIMIT_CPU bound the process as a whole.

Control requests (orchestrator, JSON lines): ``status`` (answered by the control thread; `usage` is the store's usage,
restores counted), ``battery`` (verify texts into a fresh scratch registry: the cross-process determinism digest),
``discoveries``, ``dump`` (BoundedStore.write_snapshot: the c6reg/1 `registry.json`, and its sha256), ``set_cap``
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


class _Timeout(BaseException):
    pass


def _on_prof(signum, frame):
    raise _Timeout()


class _Channel:
    """One submission channel: a reader feeding a bounded queue, a writer draining a bounded outbox."""

    def __init__(self, idx: int, sock, max_frame: int, wake: threading.Event):
        self.idx, self.sock, self.max_frame, self.wake = idx, sock, max_frame, wake
        self.inbox: queue.Queue = queue.Queue(maxsize=IN_MAX)
        self.out: list = []
        self.out_bytes, self.dead, self.why = 0, False, None
        self.lock = threading.Condition()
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
            if self.dead:     # a put blocked on the full queue completes when drop() drains it: discard it again
                self._drain()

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
        self._drain()
        self.wake.set()

    def _drain(self) -> None:
        while True:
            try:
                self.inbox.get_nowait()
            except queue.Empty:
                break


class _Verifier:
    def __init__(self, store: str, scope: str, time_cap_s: float, max_text: int, reasons: bool,
                 registry_budget: dict | None, learners: dict | None):
        from crucible6.formal import kernel
        from crucible6.formal.registry import Registry
        from crucible6.formal.store import BoundedStore, RegistryBudget
        self.kernel, self.Registry = kernel, Registry
        self.dir, self.scope = store, scope
        with open(os.path.join(store, "foundation.mm"), "rb") as fh:
            self.fd = kernel.Foundation(fh.read())
        self.budget = kernel.Budget()
        self.time_cap_s, self.max_text, self.reasons = float(time_cap_s), int(max_text), bool(reasons)
        # WS-H's BoundedStore (C6-ISO-11): declared budget, append-only registry.log + anchor.json, restore() without
        # kernel replay, fail-closed. A fresh store per verifier start (an existing registry.log raises).
        self.reg = BoundedStore(store, self.fd, scope, RegistryBudget(**(registry_budget or {})), learners=learners)
        self.restores = 0
        self.sealed = []
        p = os.path.join(store, "sealed_targets.json")
        if os.path.exists(p):
            with open(p) as fh:
                self.sealed = [str(s) for s in json.load(fh)]
        self.envs: dict = {}
        self.served = 0

    @property
    def anchor(self) -> dict:
        return self.reg.committed_anchor

    @property
    def failed(self):
        return self.reg.failed or None

    def _restore(self) -> None:
        """After a request interrupted by a cap: drop every uncommitted entry (no kernel replay). The store fails
        closed if the result does not match the committed anchor."""
        from crucible6.formal.registry import RegistryError
        self.restores += 1
        try:
            self.reg.restore()
        except RegistryError:
            pass                                             # the store is failed closed; status shows it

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

    def _reply(self, v, idx) -> dict:
        from crucible6.formal.store import REASON
        if v.status == "UNKNOWN" and v.reason == REASON:     # the registry budget (or an unavailable store)
            rep = {"status": "UNKNOWN", "cap": OVER_BUDGET}
            if self.reasons:
                rep["detail"] = v.detail
            return rep
        rep = {"status": v.status, "index": idx}
        if self.reasons:
            rep["reason"] = v.reason
        return rep

    # ---------------------------------------------------------------- learner channel requests
    def submit(self, ch: _Channel, raw: bytes) -> dict:
        self.served += 1
        if len(raw) > self.max_text:
            return {"status": "UNKNOWN", "cap": TOO_LARGE}
        try:
            text = raw.decode("ascii")
        except UnicodeDecodeError:
            return {"status": "REJECT", **({"reason": "malformed"} if self.reasons else {})}

        def check():                                         # parse and verify: both under the cap, nothing appended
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
        if v.accepted:                                       # the same, already bounded work again, appending: never
            old = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGPROF})    # interrupted, so never restored
            try:
                v, idx = self.reg.submit(thm, self.budget, f"channel-{ch.idx}", 0)
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, old)
            self._commit()
        return self._reply(v, idx)

    def _commit(self) -> None:
        from crucible6.formal.registry import RegistryError
        try:
            self.reg.commit()                                # appends the new log lines (fsync), replaces anchor.json
        except RegistryError:
            pass                                             # failed closed: later submits are UNKNOWN(registry)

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
        before = len(self.reg)
        out, cap = self._capped(lambda: env.step(int(a)))
        if cap is not None:
            self.envs.pop(ch.idx, None)                    # the episode ends
            if len(self.reg) != before:
                self._restore()
            raise RuntimeError(f"step exceeded the {cap} cap; the episode ended")
        obs, signal_, done, _info = out
        if len(self.reg) > before:
            self._commit()
        return obs, int(signal_), bool(done)

    def spec(self) -> dict:
        from crucible6.formal.env import FormalEnv
        env = FormalEnv(self.fd, self.reg)
        obs = env.reset(goal=None)
        return {"n_actions": int(env.n_actions), "obs_shapes": {k: list(np.asarray(v).shape) for k, v in obs.items()},
                "foundation": self.fd.hash}

    def dump(self) -> dict:
        """The c6reg/1 snapshot `registry.json` of the committed state (BoundedStore.write_snapshot) and its sha256."""
        return {"sha256": self.reg.write_snapshot(), "anchor": self.anchor}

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
          reasons: bool = False, registry_budget: dict | None = None, learners: dict | None = None) -> None:
    signal.signal(signal.SIGPROF, _on_prof)
    v = _Verifier(store, scope, time_cap_s, max_text, reasons, registry_budget, learners)
    wake = threading.Event()
    max_frame = int(max_text) + MAX_FRAME_EXTRA
    chans = [_Channel(i, socket.socket(fileno=int(fd)), max_frame, wake) for i, fd in enumerate(s_fds)]
    ctlq: queue.Queue = queue.Queue(maxsize=64)
    ctl_lock = threading.Lock()
    snap = {"n": 0, "head": v.reg.head, "anchor": v.anchor, "served": 0, "busy": None, "t": time.time()}

    def reply(obj):
        with ctl_lock:
            ctl.send(obj)

    def snapshot():
        snap.update(n=len(v.reg), head=v.reg.head, anchor=v.anchor, served=v.served, failed=v.failed,
                    usage=v.reg.usage(), restores=v.restores, t=time.time())

    def status():
        return dict(snap, ok=True, pid=os.getpid(), uid=os.getuid(), sealed=len(v.sealed), rss_kb=_rss_kb(),
                    channels=[{"idx": c.idx, "alive": not c.dead, "why": c.why, "pending": c.inbox.qsize(),
                               "outbox": c.out_bytes} for c in chans])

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
                c._drain()                                  # nothing of a dropped channel is kept or served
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
