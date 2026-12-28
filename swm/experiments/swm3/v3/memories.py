"""Are found graphs a better memory than kept ones, whichever practice they came from? python memories.py NAME 0 ARENA MEMORY.. (records v3_memory_MEMORY, all played in v3_arena_ARENA on the same targets)
Memories and targets are both a sample (evidence.crossed). Main number: kept minus found. Each memory alone and each family of mechanisms alone are reported beside it."""
import json
import sys

import torch

from swm2.v3gpu import contract, records as RD
from evidence import crossed, pair

if __name__ == "__main__":
    contract.check()
    name, arena, mems = sys.argv[1], sys.argv[3], sys.argv[4:]
    d, res = json.load(open(f"{RD.RUNS}/v3_arena_{arena}.json")), {}
    for part, r in d["results"].items():
        of = lambda k: torch.stack([torch.tensor(r["by_problem"][f"evolution+v3_memory_{m}.{k}:24"]) for m in mems])
        V = dict(found=of("found"), kept=of("kept"))
        V["old"] = torch.tensor(r["by_problem"]["evolution:24"]).expand(len(mems), -1)
        fam = sorted(set(r["families"]))
        res[part] = dict(loss={k: round(float(v.mean()), 4) for k, v in V.items()}, gain={f"{b} over {a}": crossed(V[a] - V[b]) for a, b in (("kept", "found"), ("old", "found"), ("old", "kept"))},
                         by_memory={m: pair(V["kept"][i], V["found"][i]) for i, m in enumerate(mems)}, by_family={f: round(float((V["kept"] - V["found"])[:, [i for i, x in enumerate(r["families"]) if x == f]].mean()), 4) for f in fam})
        print(part, json.dumps(res[part]), flush=True)
    RD.save(f"v3_memories_{name}", dict(arena=arena, memories=mems, results=res, complete=True))
