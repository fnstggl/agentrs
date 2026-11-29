import os, sys, tempfile, time
sys.path.insert(0, "/workspace/camlive/cam_live/tests/runtime")
from cam_live.diagnostics.world import LabConfig
from cam_live.runtime.gpu_cycle import GpuLease, attach, offload_settings
from cam_live.runtime.loop import RuntimeConfig
from cam_live.runtime.logs import RunReader
from cam_live.contracts import RunFiles
from rt_helpers import make_lab

d = tempfile.mkdtemp()
lock = os.path.join(d, "gpu.lock"); open(lock, "a").close()
lease = GpuLease(lock, hold_s=2.0, yield_s=0.1, poll_s=0.05, release_sleep_s=1e9)
lease.acquire()
for obj in range(3):
    lab = make_lab(os.path.join(d, f"run{obj}"), lab_cfg=LabConfig(seed=3, target=100000), rt_cfg=RuntimeConfig(fsync=False))
    lease.acquire()
    attach(lab.rt, lease, **offload_settings({}))
    lab.rt.start()
    t0 = time.time()
    while time.time() - t0 < 1.5 and lab.rt.status == "running":
        lab.rt.step()
    ev = [e["data"] for e in RunReader(lab.rt.run_dir).records(RunFiles.EVENTS, types=["gpu_lock"])]
    print(obj, "held_for", round(lease.held_for(), 2), "held", lease.held, "last_cycle_s", round(lease.last_cycle_s, 3),
          "events", [(e["what"], e.get("why", "")[:40]) for e in ev][:6], "decisions", lab.rt.counters.get("decisions"))
    lab.rt.close()
