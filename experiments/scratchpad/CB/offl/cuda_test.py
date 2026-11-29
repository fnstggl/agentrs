"""Does GpuOffload reach arm A's frozen generator (tiny CUDA stand-in) through Timed(OomGuard(agent))?"""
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
lease = G.GpuLease(hold_s=120)
lease.acquire()
try:
    cfg = C.generator_config(0)
    cfg.device = "cpu"
    agent = C.build_arm("A", cfg, tempfile.mkdtemp(), SimClock(), generator={"repo": "x/y", "format": "native", "think": 512})
    print("settings", G.offload_settings(getattr(agent, "cfg", None)), "has cfg", hasattr(agent, "cfg"))
    off = G.GpuOffload(Timed(C.OomGuard(agent)))
    print("scan tensors", len(off._scan()))
    print("offload", off.offload())
    print("restore", off.restore())
finally:
    lease.release()
