"""Ornith generation throughput (warm kernels) on one GPU; prints unbuffered."""
import sys, time; sys.path.insert(0, "src")
import torch
from cam_reuse.path_a.ornith_policy import OrnithPolicy, parse_call
from cam_reuse.path_a.servicelab_runner import TOOLS
from cam_reuse.envs.servicelab import objective_text
P = OrnithPolicy("cuda")
pr = P.render(P.messages(objective_text("user login"), [], "Nothing is installed yet. available tools: inspect, install"), TOOLS)
for rep in range(3):
    for bs in (8,):
        torch.cuda.synchronize(); t1 = time.time()
        g = P.generate([pr] * bs, max_new_tokens=64, temperature=1.0, seed=rep)
        torch.cuda.synchronize(); dt = time.time() - t1
        n = sum(len(x.token_ids) for x in g)
        print(f"rep{rep} bs{bs}: {dt:.1f}s {n} tok -> {n/dt:.1f} tok/s; parsed {sum(parse_call(x.text) is not None for x in g)}/{bs}", flush=True)
print("peak GiB", torch.cuda.max_memory_allocated() / 2**30, flush=True)
