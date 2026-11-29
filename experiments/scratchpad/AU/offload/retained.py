"""Which tensors keep moved storage alive after GpuOffload.offload() (tiny agent on CUDA)."""
import gc, sys, tempfile
sys.path.insert(0, "/workspace/camlive/cam_live/tests/integration")
import torch
from cam_live.nn.gpu import gpu_lock
from cam_live.agent import CamLiveAgent
from cam_live.contracts import SimClock
from cam_live.diagnostics.world import LabVerifier, LabWorld, lab_task
from cam_live.runtime.gpu_cycle import GpuOffload
from int_helpers import DriverState, agent_config, drive, lab_config

with gpu_lock(min_free_gb=2.0):
    cfg = agent_config(seed=0, id_salt="offload-pair"); cfg.device = "cuda"
    clock = SimClock()
    agent = CamLiveAgent(cfg, tempfile.mkdtemp(), clock=clock)
    world = LabWorld(lab_config(300, target=30), clock); ver = LabVerifier(world)
    agent.attach_verifier(ver); task = lab_task(world, "assigned_0"); agent.set_objective(task)
    drive(agent, world, clock, ver, DriverState(), 8)
    off = GpuOffload(agent)
    tensors, states = off._scan()
    old = {}
    for t in tensors:
        old[t.untyped_storage().data_ptr()] = ("tensor", tuple(t.shape), t.dtype)
    for st, k in states:
        old[st[k].untyped_storage().data_ptr()] = ("optim", k, tuple(st[k].shape))
    gc.collect(); torch.cuda.synchronize()
    a0 = torch.cuda.memory_allocated()
    info = off.offload()
    gc.collect()
    a1 = torch.cuda.memory_allocated()
    print("moved", info["moved_bytes"], "freed", a0 - a1, "still", a1)
    found = 0
    for o in gc.get_objects():
        try:
            if isinstance(o, torch.Tensor) and o.is_cuda:
                p = o.untyped_storage().data_ptr()
                if p in old:
                    found += 1
                    refs = [type(r).__name__ for r in gc.get_referrers(o)][:6]
                    keys = []
                    for r in gc.get_referrers(o):
                        if isinstance(r, dict):
                            keys += [k for k, v in r.items() if v is o][:3]
                    print("RETAINED", old[p], tuple(o.shape), o.dtype, o.requires_grad, o.grad_fn, refs, keys[:6])
        except Exception as e:
            pass
    print("retained tensors:", found)
    # other CUDA tensors still alive (not moved), biggest first
    rest = []
    for o in gc.get_objects():
        try:
            if isinstance(o, torch.Tensor) and o.is_cuda and o.untyped_storage().data_ptr() not in old:
                rest.append((o.untyped_storage().nbytes(), tuple(o.shape), o.dtype))
        except Exception:
            pass
    rest.sort(reverse=True)
    print("other cuda tensors:", len(rest), sum(r[0] for r in rest), rest[:10])
    off.restore()
    agent.close()
