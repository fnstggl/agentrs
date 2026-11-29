"""AU follow-up (2026-11-29): GPU memory is given back while the runtime does not hold the lease for long.

When the runtime releases the shared GPU lock for at least ``runtime.gpu_offload_after_s`` (a sleep, a run of short
sleeps without work, a long wait for another tenant) the learner's modules and optimizer states go to host memory
(``runtime.gpu_cycle.GpuOffload``); they come back right after the lock is re-acquired and before any learner call.
These tests cover when that happens, with a recording offload in place of the device moves (the CPU suite never
touches the GPU, which these tests check too); the device moves themselves, the bitwise-identical decision after a
reload and the learner state are tested on CUDA in ``tests/integration/test_au_gpu_offload.py``.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from cam_live.contracts import RunFiles
from cam_live.diagnostics.world import LabConfig
from cam_live.runtime.gpu_cycle import (DEFAULT_OFFLOAD_AFTER_S, MAX_RELOAD_FRACTION, GpuLease, GpuOffload, attach,
                                        offload_settings)
from cam_live.runtime.logs import RunReader, read_json
from cam_live.runtime.loop import RuntimeConfig
from rt_helpers import make_lab

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

_HOLDER = """
import fcntl, sys, time
f = open(sys.argv[1], "a+")
fcntl.flock(f, fcntl.LOCK_EX)
open(sys.argv[2], "w").write("held")
time.sleep(float(sys.argv[3]))
"""


class Recorder:
    """Stands in for ``GpuOffload``: records each offload and restore and whether the lock was held then."""

    def __init__(self, lease, restore_s: float = 0.0, fail_restores: int = 0):
        self.lease, self.restore_s, self.fail_restores = lease, restore_s, fail_restores
        self.offloaded = False
        self.calls = []
        self.stats = {"longest_restore_s": 0.0}

    def after_s(self, base):
        return GpuOffload.after_s(self, base)

    def offload(self):
        self.calls.append(("offload", self.lease.held))
        self.offloaded = True
        return {"seconds": 0.0, "moved_bytes": 1, "freed_bytes": 1, "still_allocated_bytes": 0, "tensors": 1}

    def restore(self):
        self.calls.append(("restore", self.lease.held))
        if self.fail_restores:
            self.fail_restores -= 1
            raise RuntimeError("CUDA out of memory (test)")
        self.offloaded = False
        self.stats["longest_restore_s"] = max(self.stats["longest_restore_s"], self.restore_s)
        return {"seconds": self.restore_s}

    def status(self):
        return {"offloaded": self.offloaded}


def _setup(tmp_path, *, offload_after_s=120.0, **lease_kw):
    lock = str(tmp_path / "gpu.lock")
    open(lock, "a").close()                   # the machine's lock file exists (never created by a lease)
    lab = make_lab(str(tmp_path / "run"), lab_cfg=LabConfig(seed=3, target=100000), rt_cfg=RuntimeConfig(fsync=False))
    lease = GpuLease(lock, **{"hold_s": 840.0, "poll_s": 0.05, "release_sleep_s": 5.0, **lease_kw})
    lease.acquire()
    attach(lab.rt, lease, offload_after_s=offload_after_s)
    rec = Recorder(lease)
    lease.offload = rec
    return lab, lease, rec, lock


def _events(run_dir):
    return [e["data"] for e in RunReader(run_dir).records(RunFiles.EVENTS, types=["gpu_lock"])]


def test_a_long_sleep_offloads_while_the_lock_is_held_and_the_next_cycle_restores_before_any_learner_call(tmp_path):
    lab, lease, rec, _ = _setup(tmp_path)
    rt = lab.rt
    rt.sleeper.sleep_until(lab.clock.now() + 3600.0, lambda: False)    # an hour's sleep
    assert rec.calls == [("offload", True)]                            # moved while still holding the lock ...
    assert not lease.held                                              # ... then released
    seen = []
    orig = rt.learner_guard

    def guard(name):
        orig(name)
        seen.append((name, rec.offloaded, lease.held))                 # what each learner call runs with
    rt.learner_guard = guard
    for _ in range(3):
        rt.step()
    assert rec.calls[1] == ("restore", True)                           # back right after re-acquiring
    assert seen and all(not off and held for _, off, held in seen)     # no learner call ran offloaded
    what = [e["what"] for e in _events(rt.run_dir)]
    assert what.index("offloaded") < what.index("released") < what.index("acquired") < what.index("restored")
    st = read_json(os.path.join(rt.run_dir, RunFiles.STATE))
    assert st["gpu"]["offload"] == {"offloaded": False}
    lease.release()
    rt.close()


def test_a_short_sleep_keeps_the_model_resident(tmp_path):
    lab, lease, rec, _ = _setup(tmp_path)
    lab.rt.sleeper.sleep_until(lab.clock.now() + 60.0, lambda: False)  # released, but shorter than the threshold
    assert not lease.held and rec.calls == []
    lease.release()
    lab.rt.close()


def test_short_sleeps_without_work_add_up_to_the_threshold(tmp_path):
    lab, lease, rec, _ = _setup(tmp_path, offload_after_s=30.0)
    sl = lab.rt.sleeper
    sl.sleep_until(lab.clock.now() + 6.0, lambda: False)               # released (>= 5 s); 6 s < 30 s: resident
    assert not lease.held and rec.calls == []
    lease.released_at -= 20.0                                          # 20 s already spent without the lock
    sl.sleep_until(lab.clock.now() + 6.0, lambda: False)               # 20 + 6 < 30: still resident
    assert rec.calls == []
    lease.released_at -= 10.0                                          # 30 s without the lock, no cycle between
    sl.sleep_until(lab.clock.now() + 6.0, lambda: False)
    assert rec.calls == [("offload", False)]                           # given back (the lock is not held)
    sl.sleep_until(lab.clock.now() + 6.0, lambda: False)
    assert rec.calls == [("offload", False)]                           # once
    lab.rt.close()


def test_a_long_wait_for_another_tenant_offloads_and_the_acquisition_restores(tmp_path):
    lab, lease, rec, lock = _setup(tmp_path, offload_after_s=0.5)
    rt = lab.rt
    lease.release()                                                    # as after a yield: not held, resident
    flag = str(tmp_path / "held")
    holder = subprocess.Popen([sys.executable, "-c", _HOLDER, lock, flag, "2.0"])
    try:
        end = time.time() + 20
        while not os.path.exists(flag) and time.time() < end:
            time.sleep(0.02)
        rt.learner_guard("learn")                                       # waits ~2 s for the other tenant
        assert rec.calls == [("offload", False), ("restore", True)]
        assert lease.held and not rec.offloaded
        ev = [e for e in _events(rt.run_dir) if e["what"] in ("offloaded", "restored")]
        assert ev[0]["why"].startswith("waiting for the lock")
    finally:
        holder.kill()
        lease.release()
        rt.close()


def test_the_threshold_grows_with_the_measured_reload_time_so_reloads_cost_at_most_five_percent(tmp_path):
    lab, lease, rec, _ = _setup(tmp_path)
    assert MAX_RELOAD_FRACTION == 0.05
    rec.restore_s = 9.0                                                # a slow reload measured once
    rec.offloaded = True
    lab.rt.learner_guard("learn")                                      # restores (lock held)
    assert rec.after_s(120.0) == pytest.approx(9.0 / 0.05)             # 180 s: a reload <= 5 % of the release
    rec.calls.clear()
    lab.rt.sleeper.sleep_until(lab.clock.now() + 150.0, lambda: False)  # 150 s < 180 s: stays resident
    assert rec.calls == []
    lease.acquire()
    lab.rt.sleeper.sleep_until(lab.clock.now() + 200.0, lambda: False)
    assert rec.calls == [("offload", True)]
    lease.release()
    lab.rt.close()


def test_a_failed_restore_fails_the_learner_call_and_is_retried_with_the_model_consistent(tmp_path):
    lab, lease, rec, _ = _setup(tmp_path)
    rec.fail_restores = 1
    rec.offloaded = True
    with pytest.raises(RuntimeError):
        lab.rt.learner_guard("evaluate")                                # the call does not run offloaded
    assert rec.offloaded                                                # still consistently offloaded
    lab.rt.learner_guard("evaluate")                                    # the retry restores
    assert not rec.offloaded
    what = [e["what"] for e in _events(lab.rt.run_dir)]
    assert "restore_failed" in what and what[-1] == "restored"
    lease.release()
    lab.rt.close()


def test_offload_is_on_by_default_and_configurable():
    from cam_live.config import CamLiveConfig
    cfg = CamLiveConfig.load(os.path.join(PROJECT, "configs", "cam_live.yaml"))
    assert offload_settings(cfg) == {"offload": True, "offload_after_s": 120.0}
    assert offload_settings(CamLiveConfig()) == {"offload": True, "offload_after_s": DEFAULT_OFFLOAD_AFTER_S}
    assert offload_settings({"gpu_offload": False, "gpu_offload_after_s": 300}) == {"offload": False,
                                                                                   "offload_after_s": 300.0}


def test_the_run_service_attaches_the_offload_from_the_configuration(tmp_path, monkeypatch):
    from cam_live.runtime import gpu_cycle, loop_service
    src = open(loop_service.__file__).read()
    assert "attach(rt, lease, **offload_settings(cfg))" in src
    lab = make_lab(str(tmp_path / "run"), rt_cfg=RuntimeConfig(fsync=False))
    lease = GpuLease(str(tmp_path / "gpu.lock"))
    gpu_cycle.attach(lab.rt, lease, **offload_settings({"gpu_offload": False}))
    assert lease.offload is None                                        # off when configured off
    lab.rt.close()
    lab = make_lab(str(tmp_path / "run2"), rt_cfg=RuntimeConfig(fsync=False))
    lease = GpuLease(str(tmp_path / "gpu.lock"))
    gpu_cycle.attach(lab.rt, lease, **offload_settings({}))
    assert isinstance(lease.offload, GpuOffload) and lease.offload.root is lab.rt.agent   # on by default
    lab.rt.close()


def test_the_cpu_suite_never_touches_the_gpu(tmp_path):
    """A real GpuOffload over a learner with nothing on CUDA does nothing, and never initialises CUDA."""
    code = """
import sys, torch
sys.path.insert(0, sys.argv[1])
from cam_live.runtime.gpu_cycle import GpuOffload
m = torch.nn.Linear(4, 4)
opt = torch.optim.AdamW(m.parameters())
m(torch.ones(1, 4)).sum().backward()
for p in m.parameters():            # optimizer state without opt.step() (which itself initialises CUDA)
    opt.state[p]["exp_avg"] = torch.zeros_like(p)
class Agent: pass
a = Agent(); a.model, a.opt = m, opt
off = GpuOffload(a)
assert off.offload() == {} and not off.offloaded and off.restore() == {}
assert not torch.cuda.is_initialized()
print("ok")
"""
    out = subprocess.run([sys.executable, "-c", code, os.path.join(PROJECT, "src")], capture_output=True, text=True,
                         timeout=120)
    assert out.stdout.strip() == "ok", out.stderr[-2000:]


def test_a_lease_held_past_the_bound_across_re_attached_runtimes_is_released(tmp_path):
    """LA (2026-11-29): a runner that attaches a new runtime per objective to the lease it still holds, with the
    offload settings. The hold clock belongs to the lease, not to a runtime: the bound fires in whichever runtime
    the hold crosses it, and no hold outlasts it by more than one cycle."""
    lock = str(tmp_path / "gpu.lock")
    open(lock, "a").close()
    lease = GpuLease(lock, hold_s=1.0, yield_s=0.05, poll_s=0.05, release_sleep_s=1e9)   # never released on a sleep
    lease.acquire()
    released_in = []
    for obj in range(4):
        lab = make_lab(str(tmp_path / f"obj{obj}"), lab_cfg=LabConfig(seed=3, target=100000),
                       rt_cfg=RuntimeConfig(fsync=False))
        lease.acquire()                                                  # held: a no-op, as in the runner
        attach(lab.rt, lease, **offload_settings({}))
        assert lease.offload is not None
        lab.rt.start()
        t0 = time.time()
        while time.time() - t0 < 0.6 and lab.rt.status == "running":
            lab.rt.step()
        if any(e["what"] == "released" and "bounded hold" in e["why"] for e in _events(lab.rt.run_dir)):
            released_in.append(obj)
        lab.rt.close()
    lease.release()
    assert released_in and released_in[0] in (1, 2)                     # crossed in the 2nd runtime (0.6 + 0.6 s)
    assert lease.stats["yields"] >= 1
    assert lease.stats["longest_hold_s"] <= 1.0 + 0.5                    # bound + at most one short LabWorld cycle
