import sys, dataclasses, random, statistics
sys.path.insert(0, "cam_live/src")
from cam_live.diagnostics.world import LabWorld, LabConfig
from cam_live.diagnostics.collect import LabCollector, uniform_policy, verified_return
from cam_live.diagnostics.memstore import MemoryStore
from cam_live.contracts import SimClock
def scripted(kind, seed):
    rng = random.Random(seed); state = {"unlocked": False}
    def fn(cands, info):
        n = len(cands); p = [1.0/n]*n
        ops = [c.operation for c in cands]
        if kind == "act":
            idx = [i for i,o in enumerate(ops) if o == "lab.act"]
        elif kind == "unlock_act":
            if not state["unlocked"] and "lab.unlock" in ops:
                state["unlocked"] = True; return ops.index("lab.unlock"), p
            idx = [i for i,o in enumerate(ops) if o == "lab.act"]
        elif kind == "unlock_last":
            if not state["unlocked"] and "lab.unlock" in ops:
                state["unlocked"] = True; return ops.index("lab.unlock"), p
            last = info["world"].cfg.n_channels - 1
            idx = [i for i,c in enumerate(cands) if c.operation == "lab.act" and c.arguments["channel"] == last] or [i for i,o in enumerate(ops) if o == "lab.act"]
        else:
            idx = list(range(n))
        return rng.choice(idx), p
    return fn
for hz, tgt, bud, nd in [(1.5, 25, 100, 16), (1.5, 30, 100, 16), (1.5, 35, 100, 16), (1.0, 25, 100, 12), (1.0, 20, 100, 12)]:
    base = LabConfig(n_channels=4, horizon_s=hz*86400, target=tgt, budget=bud, mean_delay_s=(600., 5400.), outcome_horizon_s=2*3600.)
    out = {}
    for kind in ("uniform", "act", "unlock_act", "unlock_last"):
        ach, tot, nrec = [], [], []
        for s in range(300):
            store = MemoryStore()
            lt = LabCollector(store).run(LabWorld(dataclasses.replace(base, seed=s)), scripted(kind, s), nd, seed=s)
            ach.append(lt.verified.status == "achieved"); tot.append(lt.verified.value); nrec.append(len(lt.records))
        out[kind] = (round(sum(ach)/len(ach), 2), round(statistics.mean(tot), 1), round(statistics.mean(nrec), 1))
    print(hz, tgt, bud, nd, out)
