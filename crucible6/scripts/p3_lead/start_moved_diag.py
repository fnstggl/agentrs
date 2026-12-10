"""Read-only diagnosis of start-move feasibility over the Phase 3 training pool (lead, D6-114)."""
import sys, collections
import numpy as np
C6 = sys.argv[1]
sys.path[:0] = [C6 + "/src", C6 + "/experiments/discovery/phase3"]
import phase3_driver as D
from crucible6.discovery.start_moved import free_cells
from crucible6.gen.disc.common import reachable_mask
ctx = D.Ctx(smoke=False)
_, ws, _ = D.load_train_set(ctx)
recs = D.load_train_records(ctx)
fam = set(D.familiar_indices(recs, ctx.familiar_per_type))
n = ws.cfg.n_agents
bad, tight, minc = [], [], []
for i, (p, s) in enumerate(zip(ws.params, ws.states)):
    pos0 = np.asarray(s["agent_pos"]); free = free_cells(ws.cfg, p, s)
    orig = {tuple(int(v) for v in pos0[j]) for j in range(n)}
    counts = []
    for j in range(n):
        ok = reachable_mask(np.asarray(s["cell_terrain"]), tuple(int(v) for v in pos0[j])) & free
        counts.append(sum(1 for c in np.argwhere(ok) if tuple(int(v) for v in c) not in orig))
    minc.append(min(counts))
    if min(counts) == 0: bad.append((i, recs[i]["mtype"], counts, i in fam))
    elif min(counts) < n: tight.append((i, recs[i]["mtype"], counts, i in fam))
print("pool worlds", len(ws), "agents per world", n, "familiar", len(fam))
print("worlds with an unmovable agent:", len(bad), " in familiar:", sum(b[3] for b in bad))
for b in bad[:20]: print("  ", b)
print("worlds with fewer candidates than agents (could fail by draw):", len(tight), " in familiar:", sum(t[3] for t in tight))
print("by type, unmovable:", collections.Counter(b[1] for b in bad))
print("min-candidate quantiles:", np.percentile(minc, [0, 1, 5, 50]).tolist())
