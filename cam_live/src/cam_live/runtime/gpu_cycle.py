"""cam_live.runtime.gpu_cycle — a long run on a GPU shared with another tenant (INT3B, master item C).

The machine's heavy-GPU convention is one flock'ed lock file (``config.GPU_LOCK_PATH``, also used by
``nn.gpu.gpu_lock``) held for at most ~15 minutes at a time. A live run lasts hours, so the learner process does not
hold the lock for its lifetime; it *leases* it:

* the lock is taken (blocking) before the agent is built, and again before every cycle with work, if it is not held;
* a cycle never starts once the hold would exceed ``runtime.gpu_hold_s`` (default 840 s when a pretrained backbone
  runs on CUDA): at that decision boundary the runtime commits its checkpoint, releases the lock, yields for
  ``runtime.gpu_yield_s`` (so that tenants polling the lock get their turn), re-acquires it blocking and continues —
  no exit, no manual resume. The model stays resident in GPU memory for such a short yield (its cache is emptied);
* the lock is released whenever the runtime goes to sleep (waiting for outcomes, paused, finished): sleeping never
  holds the GPU;
* while it waits for the lock the runtime's activity is ``waiting_for_gpu_lock`` (``state.json`` / ``cam-live
  status`` / dashboard), operator commands are still applied (a stop or pause ends the wait), and the waiting time is
  not charged to the task's compute limit (only learner calls are);
* every release / acquisition is a ``gpu_lock`` event in ``events.jsonl``; totals are in ``state.json["gpu"]``.

GPU memory while the lease is not held (AU, 2026-11-29). A runtime that sleeps or waits used to keep its model
resident (~10 GB with the 4B backbone) and so blocked the other tenants although it held no lease. In the live
runtime (``loop_service``), with ``runtime.gpu_offload`` (default on), the learner's modules and optimizer states
are moved to host memory when the lease is released for a sleep of at least ``runtime.gpu_offload_after_s``
(default 120 s), when short sleeps without work add up to that, or once a wait for the lock has lasted that long,
and the CUDA cache is emptied; they are moved back to their devices right after the lease is re-acquired, before any
learner call (:class:`GpuOffload`). Moving a tensor between devices copies it exactly, so the learner's state and its next decision are bitwise the same. The
reload cost is measured on every restore and bounded: the threshold is at least 20x the longest reload measured
(``MAX_RELOAD_FRACTION``), so reloading never costs more than 5 % of the time spent without the GPU. An offload
during a wait happens without the lock: it only copies device memory to the host and frees it, it computes nothing.
The offload is skipped (the model stays resident) when the host or the container has no room for it; a failed
reload (e.g. out of memory because another tenant is still resident) leaves the learner wholly on the host and fails
the learner call, which the runtime retries. Every move is a ``gpu_lock`` event (``offloaded`` / ``restored`` /
``offload_skipped`` / ``restore_failed``) with its time and bytes; totals are in ``state.json["gpu"]["offload"]``.
"""
from __future__ import annotations

import fcntl
import gc
import os
import threading
import time
from typing import Any, Callable, Dict, Optional

DEFAULT_HOLD_S = 840.0
DEFAULT_YIELD_S = 15.0
DEFAULT_OFFLOAD_AFTER_S = 120.0


#: a reload may cost at most this fraction of the time the model spent off the GPU: the threshold grows with the
#: measured reload time (``GpuOffload.after_s``), so frequent short releases never turn into frequent reloads
MAX_RELOAD_FRACTION = 0.05
#: host memory kept free after an offload (the offload is skipped, the model stays resident, when there is less)
HOST_MARGIN_BYTES = 4 << 30


def host_room_bytes() -> Optional[int]:
    """Host memory this process may still take: ``MemAvailable``, capped by the container's cgroup limit minus its
    resident (non-reclaimable) memory. None when unknown."""
    room: Optional[int] = None
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                room = int(line.split()[1]) * 1024
    except OSError:
        pass

    def stat(path: str) -> Dict[str, int]:
        out: Dict[str, int] = {}
        try:
            for line in open(path):
                k, _, v = line.partition(" ")
                out[k] = int(v)
        except (OSError, ValueError):
            pass
        return out
    for limit_f, stat_f, keys in (("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.stat",
                                   ("anon", "shmem", "file_mapped")),
                                  ("/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.stat",
                                   ("total_rss", "total_shmem", "total_mapped_file"))):
        try:
            raw = open(limit_f).read().strip()
        except OSError:
            continue
        if not raw.isdigit() or int(raw) >= 1 << 60:
            continue                                    # "max" / unlimited
        st = stat(stat_f)
        cg = int(raw) - sum(st.get(k, 0) for k in keys)
        room = cg if room is None else min(room, cg)
        break
    return room


class GpuOffload:
    """Moves an object's CUDA modules and optimizer states to host memory and back, exactly.

    Found from ``root`` (attributes of cam_live objects, dict values and list items, a few levels deep): every
    ``torch.nn.Module`` (all its parameters, their gradients and its buffers) and every ``torch.optim.Optimizer``
    (its per-parameter state). Each tensor is moved in place (``tensor.data``), so every reference to it -- an
    optimizer's parameter groups and state, tied weights, a module holding another's buffer, a caller holding a state
    tensor -- stays valid and follows it, and each goes back to the device it came from. A device copy is exact, so
    the learner's state and its next decision are bitwise unchanged. Plain tensors held elsewhere (small caches) stay
    where they are. Nothing touches CUDA when nothing found is on a GPU."""

    def __init__(self, root: Any, *, max_depth: int = 5):
        self.root, self.max_depth = root, max_depth
        self.offloaded = False
        self._moved: list = []             # (tensor whose .data moved, its device): parameters, gradients, buffers,
        self._last_skip = 0.0              # optimizer states
        self.stats: Dict[str, Any] = {"offloads": 0, "restores": 0, "skipped": 0, "offload_s_total": 0.0,
                                      "restore_s_total": 0.0, "longest_restore_s": 0.0, "last_restore_s": 0.0,
                                      "moved_bytes_last": 0, "freed_bytes_last": 0, "resident_bytes_last": 0}

    def after_s(self, base: float) -> float:
        """The release time after which offloading pays: at least ``base``, and long enough that the longest reload
        measured costs at most ``MAX_RELOAD_FRACTION`` of it."""
        return max(float(base), self.stats["longest_restore_s"] / MAX_RELOAD_FRACTION)

    def _scan(self) -> list:
        import torch
        mods, opts, seen = [], [], set()

        def visit(obj: Any, depth: int) -> None:
            if obj is None or depth > self.max_depth or id(obj) in seen:
                return
            seen.add(id(obj))
            if isinstance(obj, torch.nn.Module):
                mods.append(obj)                  # its submodules are walked by Module.modules()
                return
            if isinstance(obj, torch.optim.Optimizer):
                opts.append(obj)
                return
            if isinstance(obj, (torch.Tensor, str, bytes, int, float, bool)):
                return
            if isinstance(obj, dict):
                for v in list(obj.values())[:4096]:
                    visit(v, depth + 1)
                return
            if isinstance(obj, (list, tuple, set, frozenset)):
                for v in list(obj)[:4096]:
                    visit(v, depth + 1)
                return
            d = getattr(obj, "__dict__", None)
            if isinstance(d, dict) and (depth == 0 or type(obj).__module__.startswith("cam_live")):
                for v in list(d.values()):
                    visit(v, depth + 1)
        visit(self.root, 0)
        tensors, ids = [], set()

        def add(x: Any) -> None:
            if isinstance(x, torch.Tensor) and x.is_cuda and id(x) not in ids:
                ids.add(id(x))
                tensors.append(x)
        for m in mods:
            for sub in m.modules():
                for t in list(sub._parameters.values()) + list(sub._buffers.values()):
                    add(t)
                    if isinstance(t, torch.nn.Parameter):
                        add(t.grad)               # after its parameter, as Module._apply moves them
        for o in opts:
            for st in o.state.values():
                for v in st.values():
                    add(v)
        return tensors

    @staticmethod
    def _devices(pairs: list) -> list:
        """The CUDA devices among ``(tensor, device)`` pairs' devices (two with a pipeline-split backbone)."""
        return sorted({d for _, d in pairs if d.type == "cuda"}, key=str)

    @staticmethod
    def _allocated(devs: list) -> int:
        import torch
        return sum(torch.cuda.memory_allocated(d) for d in devs)

    @staticmethod
    def _synchronize(devs: list) -> None:
        import torch
        for d in devs:
            torch.cuda.synchronize(d)

    @staticmethod
    def _move(pairs: list) -> list:
        """Move each ``(tensor, device)`` in place; returns the ``(tensor, previous device)`` pairs moved."""
        done = []
        for t, dev in pairs:
            if t.device != dev:
                prev = t.device
                t.data = t.data.to(dev)
                done.append((t, prev))
        return done

    def offload(self) -> Dict[str, Any]:
        """Move to host memory. {} when already offloaded or nothing is on a GPU; ``{"skipped": why}`` when the
        host has no room for it (the model then stays resident)."""
        if self.offloaded:
            return {}
        tensors = self._scan()
        if not tensors:
            return {}
        import torch
        need = sum(t.numel() * t.element_size() for t in tensors)
        room = host_room_bytes()
        if room is not None and room < need + HOST_MARGIN_BYTES:
            self.stats["skipped"] += 1
            if time.time() - self._last_skip < 600.0:
                return {}                          # reported once per 10 minutes, not at every short sleep
            self._last_skip = time.time()
            return {"skipped": f"host memory: {room >> 20} MiB free, {need >> 20} MiB to move"}
        t0 = time.time()
        devs = self._devices([(t, t.device) for t in tensors])
        before = self._allocated(devs)
        cpu = torch.device("cpu")
        done: list = []
        try:
            for t in tensors:
                done += self._move([(t, cpu)])
        except BaseException:
            self._move(done)                      # all or nothing: the learner never runs half on the host
            raise
        self._synchronize(devs)
        # old device storage can still be held by unreachable reference cycles (e.g. a finished autograd graph);
        # measured on the debug agent: without a collection 15 % of what was moved stayed allocated
        gc.collect()
        torch.cuda.empty_cache()
        self._moved, self.offloaded = done, True
        dt = time.time() - t0
        after = self._allocated(devs)
        self.stats.update(offloads=self.stats["offloads"] + 1, offload_s_total=self.stats["offload_s_total"] + dt,
                          moved_bytes_last=int(need), freed_bytes_last=int(max(0, before - after)),
                          resident_bytes_last=int(after))
        return {"seconds": round(dt, 3), "moved_bytes": int(need), "freed_bytes": int(max(0, before - after)),
                "still_allocated_bytes": int(after), "tensors": len(done)}

    def restore(self) -> Dict[str, Any]:
        """Move everything back to the device it came from ({} when not offloaded). On a failure (e.g. CUDA out of
        memory because another tenant still holds it) whatever was moved goes back to the host, the model stays
        consistently offloaded, and the error is raised: the learner call it guards fails and is retried."""
        if not self.offloaded:
            return {}
        import torch
        t0 = time.time()
        done: list = []
        try:
            for pair in self._moved:
                done += self._move([pair])
            self._synchronize(self._devices(self._moved))
        except BaseException:
            self._move(done)
            torch.cuda.empty_cache()
            raise
        self._moved, self.offloaded = [], False
        dt = time.time() - t0
        self.stats.update(restores=self.stats["restores"] + 1, restore_s_total=self.stats["restore_s_total"] + dt,
                          longest_restore_s=max(self.stats["longest_restore_s"], dt), last_restore_s=dt)
        return {"seconds": round(dt, 3)}

    def status(self) -> Dict[str, Any]:
        return {"offloaded": self.offloaded,
                **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.stats.items()}}


class GpuLease:
    """The shared lock file, held at most ``hold_s`` seconds at a time (0 = unbounded)."""

    def __init__(self, path: str = "", hold_s: float = DEFAULT_HOLD_S, *, yield_s: float = DEFAULT_YIELD_S,
                 poll_s: float = 2.0, release_sleep_s: float = 5.0):
        from ..config import GPU_LOCK_PATH
        self.path = path or GPU_LOCK_PATH
        self.hold_s, self.yield_s, self.poll_s = float(hold_s or 0.0), float(yield_s), max(0.05, float(poll_s))
        self.release_sleep_s = float(release_sleep_s)
        self._fh: Any = None
        self.held_since: Optional[float] = None
        self.released_at: Optional[float] = None
        self.waiting_since: Optional[float] = None
        self.offload: Optional[GpuOffload] = None              # set by attach()
        self.offload_after_s = DEFAULT_OFFLOAD_AFTER_S
        self.last_cycle_s = 0.0
        self.stats: Dict[str, Any] = {"acquisitions": 0, "releases": 0, "waited_s_total": 0.0, "held_s_total": 0.0,
                                      "longest_hold_s": 0.0, "yields": 0}

    @property
    def held(self) -> bool:
        return self._fh is not None

    def held_for(self) -> float:
        return 0.0 if self.held_since is None else time.time() - self.held_since

    def acquire(self, should_abort: Optional[Callable[[], bool]] = None,
                on_wait: Optional[Callable[[float], None]] = None) -> Optional[float]:
        """Block until the lock is held (returns the seconds waited) or ``should_abort()`` says to stop waiting
        (returns None). The wait is a *blocking* ``flock`` in a helper thread — a queued waiter the kernel wakes when
        the holder releases, so a tenant that releases and immediately re-polls does not keep the lock forever —
        while this thread stays responsive (``should_abort`` every ``poll_s``)."""
        if self.held:
            return 0.0
        from ..nn.gpu import open_lock_file
        fh = open_lock_file(self.path)
        t0 = time.time()
        got = threading.Event()
        state = {"abandoned": False}
        lock = threading.Lock()

        def wait() -> None:
            fcntl.flock(fh, fcntl.LOCK_EX)
            with lock:
                if state["abandoned"]:                  # nobody wants it any more: give it straight back
                    fcntl.flock(fh, fcntl.LOCK_UN)
                    fh.close()
                    return
                got.set()

        threading.Thread(target=wait, name="gpu-lock-wait", daemon=True).start()
        self.waiting_since = t0
        try:
            while not got.wait(self.poll_s):
                if on_wait is not None:
                    try:
                        on_wait(time.time() - t0)
                    except Exception:  # noqa: BLE001 — never lose the queued wait over a callback
                        pass
                if should_abort is not None and should_abort():
                    with lock:
                        if not got.is_set():
                            state["abandoned"] = True
                            return None
                    break
        finally:
            self.waiting_since = None
        self._fh, self.held_since, self.released_at = fh, time.time(), None
        waited = self.held_since - t0
        self.stats["acquisitions"] += 1
        self.stats["waited_s_total"] += waited
        return waited

    def release(self) -> float:
        """Release the lock (no-op when not held); returns how long it was held."""
        if not self.held:
            return 0.0
        held = self.held_for()
        try:
            fcntl.flock(self._fh, fcntl.LOCK_UN)
        finally:
            self._fh.close()
            self._fh, self.held_since, self.released_at = None, None, time.time()
        self.stats["releases"] += 1
        self.stats["held_s_total"] += held
        self.stats["longest_hold_s"] = max(self.stats["longest_hold_s"], held)
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()        # the model stays resident; cached blocks are given back
        except Exception:  # noqa: BLE001
            pass
        return held

    def would_overrun(self) -> bool:
        return self.held and self.hold_s > 0 and self.held_for() + self.last_cycle_s > self.hold_s

    def status(self) -> Dict[str, Any]:
        extra = {"offload": self.offload.status()} if self.offload is not None else {}
        return {**extra, "lock": self.path, "held": self.held, "held_for_s": round(self.held_for(), 1),
                "hold_s": self.hold_s, "yield_s": self.yield_s,
                "waiting_for_s": None if self.waiting_since is None else round(time.time() - self.waiting_since, 1),
                **{k: (round(v, 1) if isinstance(v, float) else v) for k, v in self.stats.items()}}


class _LeasedSleeper:
    """The runtime's sleeper, releasing the GPU lock before any sleep longer than ``lease.release_sleep_s``."""

    def __init__(self, inner: Any, lease: GpuLease, rt: Any):
        self.inner, self.lease, self.rt = inner, lease, rt
        self.blocking = inner.blocking
        self.clock = getattr(inner, "clock", None)

    def sleep_until(self, t: Optional[float], interrupted: Callable[[], bool]) -> str:
        lease = self.lease
        span = float("inf") if t is None else t - self.rt.clock.now()
        if lease.held and span >= lease.release_sleep_s:
            if _offload_pays(lease, span):
                _offload(self.rt, lease, "the runtime sleeps")       # while the lease is still held
            held = lease.release()
            _event(self.rt, "released", {"why": "the runtime sleeps", "held_s": round(held, 1), "until": t})
        elif not lease.held and lease.released_at is not None and span > 0:
            # a run of short sleeps without a cycle (no work): the time already spent without the lease counts
            if _offload_pays(lease, (time.time() - lease.released_at) + span):
                _offload(self.rt, lease, "the runtime has not held the lock for long")
        return self.inner.sleep_until(t, interrupted)


def _offload_pays(lease: GpuLease, released_s: float) -> bool:
    off = lease.offload
    return off is not None and not off.offloaded and released_s >= off.after_s(lease.offload_after_s)


def _offload(rt: Any, lease: GpuLease, why: str) -> None:
    off = lease.offload
    if off is None or off.offloaded:
        return
    try:
        info = off.offload()
    except Exception as e:  # noqa: BLE001 — memory stays resident; the run goes on
        _event(rt, "offload_failed", {"why": why, "error": f"{type(e).__name__}: {e}"[:300]})
        return
    if info:
        _event(rt, "offload_skipped" if "skipped" in info else "offloaded", {"why": why, **info})


def _restore(rt: Any, lease: GpuLease) -> None:
    off = lease.offload
    if off is None or not off.offloaded:
        return
    try:
        info = off.restore()
    except Exception as e:  # noqa: BLE001 — still consistently offloaded; the guarded learner call fails, is retried
        _event(rt, "restore_failed", {"error": f"{type(e).__name__}: {e}"[:300]})
        raise
    _event(rt, "restored", info)


def _waiter(rt: Any, lease: GpuLease) -> Callable[[float], None]:
    """``on_wait`` of a lock wait: once the wait has lasted ``offload_after_s`` the model leaves the GPU."""
    def on_wait(waited: float) -> None:
        if _offload_pays(lease, waited):
            _offload(rt, lease, f"waiting for the lock for {waited:.0f} s")
    return on_wait


def _event(rt: Any, what: str, data: Dict[str, Any]) -> None:
    lease = getattr(rt, "gpu_lease", None)
    rt.gpu = lease.status() if lease is not None else None
    try:
        rt.log.event("gpu_lock", {"what": what, **data, "decisions": rt.counters.get("decisions")})
    except Exception:  # noqa: BLE001 — logging must never stop the run
        pass


def _wait_for_lock(rt: Any, lease: GpuLease, why: str) -> bool:
    """Acquire for ``rt`` (visible as activity ``waiting_for_gpu_lock``); operator commands are applied while
    waiting. False when a command ended the wait (stop / pause): the cycle is not started."""
    from .loop import RUNNING
    prev = dict(rt._activity)
    rt._set_activity("waiting_for_gpu_lock", why)
    rt.gpu = {**lease.status(), "waiting_for_s": 0.0}
    rt._save_state()

    def abort() -> bool:
        # an operator command or a stop ends the wait; it is applied by the next step (its checkpoint then waits for
        # the lock in the learner-call guard: nothing here may itself need the lock)
        rt.gpu = lease.status()
        return bool(rt._stop_requested) or rt._interrupted() or rt.status != RUNNING

    waited = lease.acquire(abort, on_wait=_waiter(rt, lease))
    if waited is None:
        _event(rt, "wait_abandoned", {"why": f"run is {rt.status}"})
        rt._save_state()
        return False
    rt._activity = prev
    _event(rt, "acquired", {"why": why, "waited_s": round(waited, 1)})
    _restore(rt, lease)
    return True


def attach(rt: Any, lease: GpuLease, *, offload: bool = False, offload_after_s: float = DEFAULT_OFFLOAD_AFTER_S
           ) -> None:
    """Install the lease on a ``LiveRuntime``: before every cycle with work the lock is (re)acquired, or released
    and re-acquired at this decision boundary when the hold would exceed ``hold_s``; the sleeper releases it. With
    ``offload`` the learner's modules leave the GPU while the lease is not held for long (see the module doc). The
    live runtime (``loop_service``) passes ``offload_settings(cfg)`` -- on unless ``runtime.gpu_offload: false``;
    other callers (evaluation harnesses) keep their behaviour unless they pass it too."""
    from .loop import RUNNING
    rt.gpu_lease = lease
    lease.offload_after_s = float(offload_after_s)
    lease.offload = GpuOffload(rt.agent) if offload else None
    if lease.held:
        lease.released_at = None
    rt.gpu = lease.status()
    rt.sleeper = _LeasedSleeper(rt.sleeper, lease, rt)
    marks: Dict[str, float] = {}

    def before_cycle(r: Any) -> bool:
        if lease.would_overrun():
            r._commit(force=True)                        # the checkpoint first, then the GPU is given back
            held = lease.release()
            lease.stats["yields"] += 1
            _event(r, "released", {"why": "the bounded hold would be exceeded by the next cycle",
                                   "held_s": round(held, 1), "hold_s": lease.hold_s})
            end = time.time() + lease.yield_s
            while time.time() < end and not r._interrupted():
                time.sleep(min(0.5, max(0.0, end - time.time())))
        if not lease.held and not _wait_for_lock(r, lease, "before the next cycle"):
            return False
        _restore(r, lease)                               # (already back when the wait re-acquired the lock)
        if r.status != RUNNING:
            return False
        marks["t0"] = time.time()
        r.gpu = lease.status()
        return True

    def after_cycle(r: Any) -> None:
        if "t0" in marks:
            lease.last_cycle_s = time.time() - marks.pop("t0")
        r.gpu = lease.status()

    rt.hooks.setdefault("before_cycle", []).append(before_cycle)
    rt.hooks.setdefault("after_cycle", []).append(after_cycle)
    longest: Dict[str, float] = {}

    def guard(name: str) -> None:
        """G2R-9: before every learner call (also the checkpoint of a pause / stop / export applied after a sleep,
        which used to run without the lock): hold the lock, and yield first when this call — at its longest
        measured duration — would take the hold past ``hold_s``. A hold is therefore bounded by ``hold_s`` plus at
        most one learner call longer than any of its kind before (each call is bounded by its own budget)."""
        if lease.held and lease.hold_s > 0 and lease.held_for() + longest.get(name, 0.0) > lease.hold_s:
            held = lease.release()
            lease.stats["yields"] += 1
            _event(rt, "released", {"why": f"the bounded hold would be exceeded by the next learner call ({name})",
                                    "held_s": round(held, 1), "hold_s": lease.hold_s})
            time.sleep(max(0.0, lease.yield_s))
        if not lease.held:
            prev = dict(getattr(rt, "_activity", {}) or {})
            try:
                rt._set_activity("waiting_for_gpu_lock", f"before the learner call {name}")
                rt.gpu = {**lease.status(), "waiting_for_s": 0.0}
                rt._save_state()
            except Exception:  # noqa: BLE001 — before the runtime has a state: just wait
                pass
            # not abandoned: this learner work (e.g. a stop's checkpoint) needs it
            waited = lease.acquire(on_wait=_waiter(rt, lease))
            if prev:
                rt._activity = prev
            _event(rt, "acquired", {"why": f"before the learner call {name}", "waited_s": round(waited or 0.0, 1)})
        _restore(rt, lease)                   # every learner call runs with the model on its devices

    def timing(name: str, dt: float) -> None:
        longest[name] = max(longest.get(name, 0.0) * 0.98, dt)       # slowly forgets an outlier

    rt.learner_guard = guard
    rt.learner_timing = timing


def lease_settings(cfg: Any) -> Dict[str, float]:
    sec = cfg.section("runtime") if hasattr(cfg, "section") else dict(cfg or {})
    hold = sec.get("gpu_hold_s")
    return {"hold_s": DEFAULT_HOLD_S if hold is None else float(hold),
            "yield_s": float(sec.get("gpu_yield_s", DEFAULT_YIELD_S)),
            "poll_s": float(sec.get("gpu_poll_s", 2.0))}


def offload_settings(cfg: Any) -> Dict[str, Any]:
    """``runtime.gpu_offload`` (default on) and ``runtime.gpu_offload_after_s`` (default 120 s)."""
    sec = cfg.section("runtime") if hasattr(cfg, "section") else dict(cfg or {})
    return {"offload": bool(sec.get("gpu_offload", True)),
            "offload_after_s": float(sec.get("gpu_offload_after_s", DEFAULT_OFFLOAD_AFTER_S))}

