"""The glue: a lease waiting for the lock (held by another tenant) with gpu_cycle's on_wait offloads arm A's
generator (tiny CUDA stand-in) once the wait passes offload_after_s (here 20 s)."""
import tempfile, time, torch
from cam_live.contracts import SimClock
from cam_live.eval import competence as C
from cam_live.eval.conditions import Timed
from cam_live.eval import frozen as F
from cam_live.runtime import gpu_cycle as G

class FakeLM:
    def __init__(self, repo, revision="", remote_code=False, device="cuda"):
        self.lm = torch.nn.Linear(256, 256).to("cuda"); self.family = "qwen3_5"; self.repo = repo
FakeLM.__module__ = "cam_live.eval.frozen"
F.FrozenLM = FakeLM
cfg = C.generator_config(0); cfg.device = "cpu"
agent = C.build_arm("A", cfg, tempfile.mkdtemp(), SimClock(), generator={"repo": "x/y", "format": "native", "think": 512})

class Log:
    def event(self, t, d): print("EVENT", t, d, flush=True)
class RT:
    pass
rt = RT(); rt.agent = Timed(C.OomGuard(agent)); rt.log = Log(); rt.counters = {}
lease = G.GpuLease(hold_s=60)
lease.offload_after_s = 20.0
lease.offload = G.GpuOffload(rt.agent)
rt.gpu_lease = lease
t0 = time.time()
w = lease.acquire(on_wait=G._waiter(rt, lease))
print("waited", round(w, 1), "offloaded", lease.offload.offloaded, lease.offload.stats["offloads"], flush=True)
G._restore(rt, lease)
lease.release()
