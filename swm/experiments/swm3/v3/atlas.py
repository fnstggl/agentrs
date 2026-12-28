"""Every graph of a large memory trained on many problems, once. python atlas.py NAME SEED CHOICE FIELD [size=768 practice=256 known=64 new=128 read=64]
The graphs are fixed before (the 64 old ones, then best graphs of recorded practice problems, in random order), so any way of choosing what to train next can be replayed exactly: what a graph does on a problem does not depend on what was
tried before, and a replayed strategy sees only the outcomes it paid for (replay.py). Problems: practice (known mechanisms, for learning), known and new (for judging, never practised).
Kept a graph and problem: held score, private loss (teaches on practice, judges on the others), operations; answers to ``read`` held rows with their labels and the rows themselves."""
import json
import os
import sys
import time

import torch

from swm2.v3gpu import contract, graph as G, keyed as KE, lab as LAB, records as RD, teach as T, worlds as W
from fidelity import order
from memory import candidates
from read import Library
from scout import Field

if __name__ == "__main__":
    contract.check()
    name, seed, lib, field, kw = sys.argv[1], int(sys.argv[2]), Library(sys.argv[3]), sys.argv[4], dict(a.split("=", 1) for a in sys.argv[5:])
    num = lambda k, v: type(v)(float(kw.get(k, v)))
    size, read, P, n = num("size", 768), num("read", 64), num("P", 16), 2048
    plan, t0 = LAB.Plan(updates=150, batch=128, chunk=num("chunk", 3072)), time.time()
    print("card", RD.cap(num("gb", 6)), "GB", flush=True)
    index = f"v3_atlas_{name}_graphs"
    if os.path.exists(f"{RD.RUNS}/{index}.pt"):
        texts = RD.load(index)
    else:
        old = [lib.graphs.text(i) for i in order(lib)[:64]]
        F = Field(field, "practice")
        found = candidates(F, {G.canon(t) for t in old}, F.B, 10 ** 6, KE.keys(f"atlas {seed}", 1))["found"]
        del F
        torch.cuda.empty_cache()
        mix = torch.randperm(len(found), generator=torch.Generator().manual_seed(seed)).tolist()
        texts = old + [found[i] for i in mix[:size - 64]]
        RD.keep(index, texts)
        print("graphs", len(texts), "of", len(found), "found", flush=True)
    g, m, pieces = G.parse(texts).to("cuda"), len(texts), {}
    for part, want in (("new", num("new", 128)), ("known", num("known", 64)), ("practice", num("practice", 256))):
        for q in range(want // P):
            f = f"v3_atlas_{name}_{part}_{q}"
            pieces.setdefault(part, []).append(f)
            if os.path.exists(f"{RD.RUNS}/{f}.pt"):
                continue
            key, w, env, _ = T.problems(f"atlas {seed} {part} {q}", P, W.DEVELOP if part == "new" else W.TRAIN, most=n)
            N = LAB.Notes(env, n, key, plan, read=read)
            none = torch.full((P, m), -1, device="cuda")
            LAB.attempt(N, g.pick(torch.arange(m, device="cuda").repeat(P)), none, none * 0, 0, W.Judge(w, 512))
            work = G.Plan(N.graphs, torch.arange(P, device="cuda").repeat_interleave(m), P, check=False).flops.view(P, m) * (3 * plan.updates * plan.batch + int(n * plan.held)) / 1e6
            RD.keep(f, dict(held=N.held.cpu(), loss=N.loss.cpu(), work=work.cpu(), said=N.said.cpu(), X=N.Xh[:, :read].half().cpu(), y=N.yh[:, :read].to(torch.int8).cpu(), k=env.k.cpu(), fam=w.fam.cpu()))
            print(part, (q + 1) * P, "problems", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    RD.save(f"v3_atlas_{name}", dict(field=field, graphs=m, rows=n, updates=150, batch=128, read=read, pieces=pieces, seconds=round(time.time() - t0), complete=True))
