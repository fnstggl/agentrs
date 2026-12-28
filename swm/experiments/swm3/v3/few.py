"""PRIVILEGED diagnosis, no arm of any comparison: is there room for a better graph at few rows? python few.py NAME CHOICE [seed=7 batches=6 B=32 more=616 rows=32,128,512]
On the open development mechanisms (repaired worlds), everything solved exactly with ordinary starts and mixed by leave-one-out scores:
  library   all solved graphs of CHOICE          right     the two hand-written graphs of the problem's TRUE mechanism (reach.HAND)          library + right   what perfect proposals would add
  wrong     the hand-written graphs of ANOTHER mechanism, alone and beside the library: the control for "two more graphs"
  + chance  the library and ``more`` chance graphs: ordinary search with a larger purse
  hindsight the one graph of the library that is best by the private judge (half of the questions choose, the other half count): what perfect choice inside the library would give"""
import sys
import time

import torch

from swm2.v3gpu import contract, graph as G, keyed as KE, records as RD, solve as SO, teach as T, worlds as W
from evidence import losses, pair
from reach import HAND
from read import Library

if __name__ == "__main__":
    contract.check()
    name, lib, kw = sys.argv[1], Library(sys.argv[2]), dict(a.split("=", 1) for a in sys.argv[3:])
    seed, batches, B, more, rows, t0 = int(kw.get("seed", 7)), int(kw.get("batches", 6)), int(kw.get("B", 32)), int(kw.get("more", 616)), [int(x) for x in kw.get("rows", "32,128,512").split(",")], time.time()
    print("card", RD.cap(float(kw.get("gb", 4))), "GB", flush=True)
    m, L, fam, names = len(lib.graphs), {}, [], list(W.DEVELOP)
    with torch.no_grad():
        for q in range(batches):
            key, w, env, _ = T.problems(f"few {seed} {q}", B, W.DEVELOP, ties=False, most=max(rows))
            J = W.Judge(w, 256)
            f = [w.name(b) for b in range(B)]
            fam += f
            hand = lambda s: G.parse([t for x in f for t in HAND[names[(names.index(x) + s) % len(names)]]]).to("cuda")
            for n in rows:
                put = lambda k, v: L.setdefault(f"{k} {n}", []).append(v.float().cpu())
                at, c = torch.full((B,), n, device="cuda"), 2 if n <= 128 else 1
                go = lambda g, k, key_: losses(g, env, at, key_, J, k, E_=4, chunk=max(1, c * 154 // k) if k < 154 else c, whole=True)
                mix = lambda *o: -torch.logsumexp(torch.log_softmax(SO.SURE * n * torch.cat([x[1] for x in o], 1), 1)[..., None] + torch.cat([x[0] for x in o], 1), 1).mean(1)
                a = go(lib.graphs.pick(torch.arange(m, device="cuda").repeat(B)), m, key)
                r, wr = go(hand(0), 2, KE.sub(key, 1)), go(hand(1), 2, KE.sub(key, 1))
                put("library", mix(a)), put("right", mix(r)), put("wrong", mix(wr)), put("library + right", mix(a, r)), put("library + wrong", mix(a, wr)), put("even odds", torch.log(env.k.float()))
                put("chance the library gives the right", torch.softmax(SO.SURE * n * torch.cat([a[1], r[1]], 1), 1)[:, m:].sum(1))
                h = a[0][:, :, :128].mean(2).argmax(1)
                put("hindsight", -a[0][torch.arange(B), h, 128:].mean(1)), put("library, those questions", -torch.logsumexp(torch.log_softmax(SO.SURE * n * a[1], 1)[..., None] + a[0], 1)[:, 128:].mean(1))
                o = [a]
                for i in range(more // m):
                    k = KE.sub(KE.mix(key + KE.phase(("few chance", i))), m)
                    o.append(go(G.randomly(k, name="search"), m, KE.mix(key + i + 1)))
                    if i + 1 in (1, more // m):
                        put(f"library + {(i + 1) * m} chance", mix(*o))
            print("batch", q, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    A = {k: torch.cat(v) for k, v in L.items()}
    out = dict(loss={k: round(float(v.mean()), 4) for k, v in A.items()}, by_family={x: {k: round(float(v[[i for i, y in enumerate(fam) if y == x]].mean()), 3) for k, v in A.items()} for x in names},
               over_library={k: pair(A[("library, those questions " if k.startswith("hindsight") else "library ") + k.split()[-1]], v, 8) for k, v in A.items() if not k.startswith(("even", "chance", "library, "))})
    for k in A:
        print(k.ljust(48), out["loss"][k], out["over_library"].get(k, ""), {x[:6]: out["by_family"][x][k] for x in names}, flush=True)
    RD.save(f"v3_few_{name}", dict(choice=sys.argv[2], seed=seed, problems=batches * B, ties=False, **out, families=fam, by_problem={k: [round(float(x), 4) for x in v] for k, v in A.items()}, complete=True))
