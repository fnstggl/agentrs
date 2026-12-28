"""Structure, lucky starts or averaging (ledger round 2b, review R000033/F79).
python pools.py NAME SEED fixed ARCHIVE            the strongest single graph for 32 and for 128 rows: usual shapes and graphs found by search, each on the same 96 practice problems
python pools.py NAME SEED pools MODEL FIXED [batches=8 B=24]   the crossover: four pools of 128, chosen on rows that no proposer has read, refitted from one common start for each problem"""
import json
import sys

import torch

import cross as CO
import train as TR
from swm2.v3gpu import contract, crossing as CR, episode as E, graph as G, keyed as KE, learn as LE, records as RD, rivals as RV, teach as T, workspace as WS, worlds as W

SIZES = (32, 128)


@torch.no_grad()
def fixed(name, seed, archive, m=246, B=96, starts=2):
    A = TR.Archive(archive)
    i = KE.integers(KE.keys(f"fixed {seed}", m), "problem", len(A.key))
    g, l = A.take(i)
    k = l.mean(-1).argmin(1)
    u = RV.usual().to("cuda")
    g = G.Graphs.cat([u, g.pick(torch.arange(m, device="cuda") * A.m + k)])
    M, out = len(g), []
    key, w, env, J = T.problems(f"fixed {seed}", B, W.TRAIN, q=256)
    for n in SIZES:
        tot = torch.zeros(M, device="cuda")
        for p in range(0, B, 16):
            j = torch.arange(p, p + 16, device="cuda")
            sub, prob = env.pick(j), torch.arange(16, device="cuda").repeat_interleave(M)
            h = G.Graphs.cat([g] * 16)
            X, y, on = sub.rows(torch.full((16,), n, device="cuda"))
            r = LE.rule(len(h), **RV.RULE)
            for s in range(starts):
                c = LE.start(h, prob, 16, sub.classes, KE.sub(key[j], M), r, f"fixed {s}")
                c.learn(X, y, on.float(), r, 96)
                q = -torch.nan_to_num(c.logp(J.X[j]).gather(2, J.y[j][prob][..., None])[..., 0], nan=-9.0).clamp(min=-9).mean(1)
                tot += q.view(16, M).sum(0) / B / starts
        o = tot.argsort()
        out.append(dict(n=n, graph=json.loads(g.text(int(o[0]))), loss=float(tot[o[0]]), index=int(o[0]), next=[float(x) for x in tot[o[1:5]]], usual={a: float(tot[z]) for z, a in enumerate(RV.USUAL)}, middle=float(tot.median())))
        print(json.dumps(out[-1]), flush=True)
    RD.save(f"v3_pools_{name}", dict(archive=archive, candidates=M, problems=B, best=out, complete=True))


@torch.no_grad()
def pools(name, seed, model, fix, batches=8, B=24, m=128, q=512):
    d = RD.load(model)
    agent = WS.Investigator(**(d.get("cfg") or d["conf"]["model"])).cuda()
    agent.load_state_dict(d["m"])
    F = {b["n"]: json.dumps(b["graph"]) for b in json.load(open(f"{RD.RUNS}/v3_pools_{fix}.json"))["best"]}
    rows, summary = [], {}
    for part, fam in (("known", W.TRAIN), ("new", W.DEVELOP)):
        for n in SIZES:
            L, batch, fams, aside = {}, [], [], n // 4
            for i in range(batches):
                b = E.Budget(labels=n)
                key, w, env, _ = T.problems(f"pools {seed} {part} {i}", B, fam)
                judge, env = W.Judge(w, q, "pools judge"), env.only(n)
                g, paid = RV.proposals(agent, env.only(n - aside), b, key, ("observe",) * (2 if n == 32 else 4) + ("revise",), m // agent.K)
                away = (torch.arange(B, device=env.dev).roll(1)[:, None] * m + torch.arange(m, device=env.dev)).flatten()
                P = {"own": (g, paid), "foreign": (g.pick(away), paid), "starts": (G.Graphs.cat([G.parse(F[n]).to(env.dev)] * (B * m)), 0.0), "chance": (None, 0.0)}
                for a, (h, p) in P.items():
                    art, c = RV.search(env, b, key, most=m, given=h, paid=p, last=aside)
                    L.setdefault(a, []).append(E.deploy(art, env, b, key, judge).loss.clamp(max=9))
                    L.setdefault(a + ", mixed", []).append(RV.search(env, b, key, most=m, given=h, paid=p, last=aside, judge=judge)[0])
                    L.setdefault(a + ", tried", []).append(c.float())
                L.setdefault("fixed once", []).append(E.deploy(RV.fixed(env, G.parse(F[n]), b, key), env, b, key, judge).loss.clamp(max=9))
                L.setdefault("chance level", []).append(torch.log(env.k.float()))
                batch.append(torch.full((B,), i, device=env.dev))
                fams.append(w.fam)
            L, batch, fams = {a: torch.cat(v) for a, v in L.items()}, torch.cat(batch), torch.cat(fams)
            s = dict(loss={a: round(float(v.mean()), 4) for a, v in L.items()}, **{f"{x} minus {y}": CO.interval(L[x] - L[y], batch) for x, y in (("own", "starts"), ("own", "foreign"), ("own", "chance"), ("chance", "starts"), ("own, mixed", "starts, mixed"), ("own, mixed", "foreign, mixed"), ("own, mixed", "chance, mixed"), ("own, mixed", "own"))},
                     families={f: {a: round(float(v[fams == j].mean()), 3) for a, v in L.items() if "tried" not in a} for j, f in enumerate(fam) if (fams == j).any()})
            summary[f"{part} {n}"] = s
            print(part, n, json.dumps(s), flush=True)
            rows += [dict(part=part, n=n, batch=int(x), family=fam[int(f)], **{a: round(float(v[j]), 5) for a, v in L.items()}) for j, (x, f) in enumerate(zip(batch, fams))]
    RD.save(f"v3_pools_{name}", dict(model=model, investigator=CR.seal(agent), fixed=fix, summary=summary, rows=rows, complete=True))


if __name__ == "__main__":
    contract.check()
    print("card", RD.cap(6), "GB", flush=True)
    kw = {k: int(v) for k, v in (a.split("=", 1) for a in sys.argv[4:] if "=" in a)}
    {"fixed": fixed, "pools": pools}[sys.argv[3]](sys.argv[1], int(sys.argv[2]), *[x for x in sys.argv[4:] if "=" not in x], **kw)
