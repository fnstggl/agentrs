import sys, tempfile, torch
from cam_live.contracts import SimClock
from cam_live.eval import competence as C
from cam_live.eval.conditions import Timed
from cam_live.eval import frozen as F
from cam_live.runtime import gpu_cycle as G

class FakeLM:
    def __init__(self, repo, revision="", remote_code=False, device="cpu"):
        self.lm = torch.nn.Linear(4, 4); self.family = "qwen3_5"; self.repo = repo
FakeLM.__module__ = "cam_live.eval.frozen"
F.FrozenLM = FakeLM
cfg = C.generator_config(0)
cfg.device = "cpu"
agent = C.build_arm("A", cfg, tempfile.mkdtemp(), SimClock(), generator={"repo": "x/y", "format": "native", "think": 512})
root = Timed(C.OomGuard(agent))
lm = agent.proposer.lm
off = G.GpuOffload(root)
found, seen = {}, set()
def visit(obj, depth, path):
    if obj is None or depth > off.max_depth or id(obj) in seen:
        return
    seen.add(id(obj))
    if obj is agent.proposer or obj is lm: print("reached", type(obj).__name__, depth, path)
    if isinstance(obj, torch.nn.Module):
        found[id(obj)] = (depth, path); return
    if isinstance(obj, torch.optim.Optimizer) or isinstance(obj, (torch.Tensor, str, bytes, int, float, bool)):
        return
    if isinstance(obj, dict):
        for k, v in list(obj.items())[:4096]: visit(v, depth + 1, path + f"[{k!r}]")
        return
    if isinstance(obj, (list, tuple, set, frozenset)):
        for i, v in enumerate(list(obj)[:4096]): visit(v, depth + 1, path + f"[{i}]")
        return
    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict) and (depth == 0 or type(obj).__module__.startswith("cam_live")):
        for k, v in list(d.items()): visit(v, depth + 1, path + "." + k)
visit(root, 0, "rt.agent")
print("agent class", type(agent).__mro__[:3])
print("frozen lm found:", id(lm.lm) in found, found.get(id(lm.lm)))
