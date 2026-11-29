import inspect, textwrap, tempfile, torch, sys
from cam_live.runtime import gpu_cycle as G
from cam_live.eval import competence as C
from cam_live.eval.conditions import Timed
from cam_live.contracts import SimClock
src = textwrap.dedent(inspect.getsource(G.GpuOffload._scan)).replace("x.is_cuda", "True")
ns = {}
exec("import torch\nfrom typing import Any\n" + src, ns)
scan_all = ns["_scan"]
cfg = C.arm_config("Bp", 0, real=False)
agent = C.build_arm("Bp", cfg, tempfile.mkdtemp(), SimClock())
for label, root in (("Timed(OomGuard(agent))", Timed(C.OomGuard(agent))), ("OffloadRoot", C.OffloadRoot(agent)),
                    ("agent", agent)):
    off = G.GpuOffload(root)
    print(label, len(scan_all(off)))
agent.close()
