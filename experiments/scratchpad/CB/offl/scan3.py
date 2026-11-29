"""After a few decisions of arm A (BackboneDirect agent, FrozenProposer over a fake CPU LM): does GpuOffload's walk
still reach the generator's module from Timed(OomGuard(agent)), and where is the FrozenProposer first reached?"""
import json, sys, tempfile, torch
sys.path.insert(0, "/workspace/camlive/cam_live/tests/integration")
from int_helpers import DriverState, drive, lab_config
from cam_live.contracts import SimClock
from cam_live.diagnostics.world import LabVerifier, LabWorld, lab_task
from cam_live.eval import competence as C
from cam_live.eval.conditions import Timed
from cam_live.eval import frozen as F
from cam_live.runtime import gpu_cycle as G

class FakeLM:
    def __init__(self, repo, revision="", remote_code=False, device="cpu"):
        self.lm = torch.nn.Linear(4, 4); self.family = "qwen3_5"; self.repo = repo
    def info(self): return {"repo": self.repo}
    def n_tokens(self, t): return len(t) // 4
    def chat(self, msgs, tools=None, thinking=False): return "PROMPT " + json.dumps(msgs)[:200]
    def sample(self, prompt, n=1, **kw):
        return ['<tool_call>\n{"name": "lab.probe", "arguments": {"channel": 1}}\n</tool_call>'] * n
FakeLM.__module__ = "cam_live.eval.frozen"
F.FrozenLM = FakeLM
cfg = C.generator_config(0)
cfg.device = "cpu"
clock = SimClock()
agent = C.build_arm("A", cfg, tempfile.mkdtemp(), clock, generator={"repo": "x/y", "format": "native", "think": 0})
world = LabWorld(lab_config(300, target=30), clock)
ver = LabVerifier(world)
agent.attach_verifier(ver)
agent.set_objective(lab_task(world, "off_0"))
root = Timed(C.OomGuard(agent))
lm = agent.proposer.lm

def walk(label):
    off = G.GpuOffload(root)
    found, seen, first = {}, set(), {}
    def visit(obj, depth, path):
        if obj is None or depth > off.max_depth or id(obj) in seen:
            return
        seen.add(id(obj))
        if obj is agent.proposer or obj is lm: first.setdefault(type(obj).__name__, (depth, path))
        if isinstance(obj, torch.nn.Module):
            found[id(obj)] = (depth, path); return
        if isinstance(obj, torch.optim.Optimizer) or isinstance(obj, (torch.Tensor, str, bytes, int, float, bool)):
            return
        if isinstance(obj, dict):
            for k, v in list(obj.items())[:4096]: visit(v, depth + 1, path + f"[{str(k)[:30]!r}]")
            return
        if isinstance(obj, (list, tuple, set, frozenset)):
            for i, v in enumerate(list(obj)[:4096]): visit(v, depth + 1, path + f"[{i}]")
            return
        d = getattr(obj, "__dict__", None)
        if isinstance(d, dict) and (depth == 0 or type(obj).__module__.startswith("cam_live")):
            for k, v in list(d.items()): visit(v, depth + 1, path + "." + k)
    visit(root, 0, "rt.agent")
    print(label, "generator module found:", id(lm.lm) in found, found.get(id(lm.lm)), "first:", first)

walk("before")
drive(agent, world, clock, ver, DriverState(), 3)
walk("after 3 decisions")
agent.close()
