import sys, tempfile, torch
sys.path.insert(0, "/workspace/camlive/cam_live/tests/integration")
from int_helpers import agent_config
from cam_live.agent import CamLiveAgent
from cam_live.contracts import SimClock
from cam_live.eval.competence import OomGuard
from cam_live.eval.conditions import Timed
from cam_live.eval import frozen as F
from cam_live.runtime import gpu_cycle as G

a = CamLiveAgent(agent_config(seed=0, id_salt="off"), tempfile.mkdtemp(), clock=SimClock())
lm = object.__new__(F.FrozenLM)
lm.lm = torch.nn.Linear(4, 4)
lm.family = "qwen3_5"
a.proposer = F.FrozenProposer(lm, a.proposer, fmt="native", think_tokens=512)
root = Timed(OomGuard(a))
off = G.GpuOffload(root)
# the same walk, recording the depth at which every module is found
found, seen = {}, set()
def visit(obj, depth, path):
    if obj is None or depth > off.max_depth or id(obj) in seen:
        return
    seen.add(id(obj))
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
print("frozen lm found:", id(lm.lm) in found, found.get(id(lm.lm)))
print("FrozenProposer seen:", id(a.proposer) in seen, "FrozenLM seen:", id(lm) in seen)
# where was the FrozenProposer first reached?
seen2 = set(); first = {}
def visit2(obj, depth, path):
    if obj is None or id(obj) in seen2 or depth > 8: return
    seen2.add(id(obj))
    if obj is a.proposer or obj is lm: first.setdefault(type(obj).__name__, (depth, path))
    if isinstance(obj, (torch.nn.Module, torch.optim.Optimizer, torch.Tensor, str, bytes, int, float, bool)): return
    if isinstance(obj, dict):
        for k, v in list(obj.items())[:4096]: visit2(v, depth + 1, path + f"[{k!r}]")
        return
    if isinstance(obj, (list, tuple, set, frozenset)):
        for i, v in enumerate(list(obj)[:4096]): visit2(v, depth + 1, path + f"[{i}]")
        return
    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict) and (depth == 0 or type(obj).__module__.startswith("cam_live")):
        for k, v in list(d.items()): visit2(v, depth + 1, path + "." + k)
visit2(root, 0, "rt.agent")
print("first reached:", first)
print("mods found:", len(found), sorted({p.split('.')[2] if p.count('.')>1 else p for d,p in found.values()})[:20])
a.close()
