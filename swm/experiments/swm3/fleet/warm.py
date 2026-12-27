"""Fill the compiler's disk cache for one shape. python warm.py G LAYERS FAMILY GRAPH"""
import sys
import time

import torch

from swm2.fleet import engine as F, pool as PO

G, layers, fam, graph = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4] == "1"
F.FAST["on"] = True
F.FAMILY["warm"] = dict(F.FAMILY[fam], layers=(layers,), T=(8,))
p, t0 = PO.Pool("practice"), time.time()
for i in range(2):
    t = F.Targets(p, [("warm", i)], ("w", i), G, "warm", 0.25)
    z = torch.zeros(12, device="cuda", requires_grad=graph)
    P, _, _ = F.drive(F.fixed(z - 0.2), t, t.init(0), 16, graph=graph)
    if graph:
        torch.autograd.grad(t.judge(P).sum(), z)
    torch.cuda.synchronize()
    print(G, layers, fam, graph, i, round(time.time() - t0, 1), flush=True)
