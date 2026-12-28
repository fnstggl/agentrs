"""One learning rule for everybody, tuned on practice problems: the strongest simple rival of a search over graph AND rule. python tune.py NAME 0 ATLAS [pieces=2 graphs=16 sweeps=2 from=2.0.1.1.0.1]
Every rule goes through what an episode does: the ``graphs`` best graphs of each practice problem of the atlas are tried under it (150 updates), the four with the best held score are deployed under it (1000 updates, all rows), mixture,
private judge. Step x decay first, then the size of the starting weights and the steps of the three kinds of tensors around the best. Practised mechanisms only."""
import itertools
import json
import sys
import time

import torch

from swm2.v3gpu import contract, graph as G, lab as LAB, records as RD, teach as T, worlds as W

if __name__ == "__main__":
    contract.check()
    name, atlas, kw = sys.argv[1], sys.argv[3], dict(a.split("=", 1) for a in sys.argv[4:])
    pieces, m, t0 = int(kw.get("pieces", 2)), int(kw.get("graphs", 16)), time.time()
    print("card", RD.cap(float(kw.get("gb", 5))), "GB", flush=True)
    found, S = G.parse(RD.load(f"v3_atlas_{atlas}_graphs")).to("cuda"), []
    for q in range(pieces):
        d = RD.load(f"v3_atlas_{atlas}_practice_{q}")
        key, w, env, _ = T.problems(f"atlas 0 practice {q}", len(d["held"]), W.TRAIN, most=2048)
        assert torch.equal(w.fam.cpu(), d["fam"])
        S.append((key, env, W.Judge(w, 1024), found.pick(d["held"].topk(m, 1).indices.cuda().flatten())))
    plan, seen = LAB.Plan(updates=150, batch=128, purse=1e9), {}

    def whole(genes):
        if genes not in seen:
            out = []
            for key, env, J, g in S:
                N, none = LAB.Notes(env, 2048, key, plan), torch.full((env.B, m), -1, device="cuda")
                LAB.attempt(N, g, none, none * 0, 0, None, genes=torch.tensor(genes, device="cuda").expand(len(g), -1))
                N.start = N.spent.clone()
                out.append(LAB.deploy(N, J).mix)
            seen[genes] = torch.cat(out)
            print(genes, round(float(seen[genes].mean()), 4), round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
        return float(seen[genes].mean())
    start = LAB.learning(kw["from"]) if "from" in kw else None
    for a, b in itertools.product(range(4), range(5)) if start is None else ():
        whole((a, b, 1, 1, 1, 1, 0))
    if start is not None:
        whole(start)
    for sweep in range(int(kw.get("sweeps", 2))):                                            # one ladder after the other around the best so far
        for i in range(6) if start is None else (6, 0, 1, 2, 3, 4, 5):                       # from a given rule: first the share of random answers
            best = min(seen, key=lambda g: float(seen[g].mean()))
            for v in range(len(list(LAB.LADDERS.values())[i])):
                whole(tuple(v if j == i else x for j, x in enumerate(best)))
    best = min(seen, key=lambda g: float(seen[g].mean()))
    RD.save(f"v3_tune_{name}", dict(atlas=atlas, problems=sum(e.B for _, e, _, _ in S), graphs=m, ladders={k: list(v) for k, v in LAB.LADDERS.items()}, ordinary=whole(LAB.PLAIN), best=list(best), loss=whole(best), all={".".join(map(str, g)): round(float(v.mean()), 4) for g, v in seen.items()}, complete=True))
    print("ordinary", LAB.PLAIN, round(whole(LAB.PLAIN), 4), "best", best, round(whole(best), 4), flush=True)
