"""Does a researcher improved by its own research improve researchers better? Live, frozen ancestors, everything paid (R000039/F86).
python descend.py NAME SEED CHOICE [owners=6 generations=3 research=48 rate=32 purse=100000 targets=32 parts=new,known]
Researcher  a memory of 64 graphs from which it starts every problem, and the paid loop (lab.py through episode.research_episode; evolution in rounds of 24; the purse also pays for the 64).
Improver    the same researcher at work on ``research`` practice problems. What it leaves: the best graph of every problem. A parent memory is improved by one fixed rule: from the parent and what was left, 64 are chosen greedily by held
            scores on ``rate`` further practice problems (memory.py: choose). So improving and being improved are done by the same machine; the rule is mine, the graphs are its own.
Generation g of a lineage (owner): new practice problems, the same for every improver, same purse, same random keys; improvers I_0 (the old memory) .. I_(g-1) (the line's memory after g - 1 generations), all frozen.
    line      M_g = M_(g-1) improved by I_(g-1)                      practice  as many generations, but always improved by I_0: equal practice without recursion
    late      a FRESH parent (the old memory) improved by I_(g-1)    mid, early  the same parent improved by I_(g-2), by I_0
    late new, early new   only computations that neither the improver's memory nor the parent holds may be left: no graph is handed down unchanged. They still are edits of handed-down graphs: this rules out copying, not descent
    blind     late, but it leaves graphs it tried by chance instead of the best ones
What changes from generation to generation is the memory M alone; the rule by which children are written and graphs are kept (U) is one and the same. So a gain here is memory that makes research better, never a better way of improving (F87).
Judged after the last generation on targets no lineage has seen, all in the same paid loop with the same purse; private loss after fresh deployment. Owners and targets are both random (``crossed``)."""
import json
import os
import sys
import time
from types import SimpleNamespace

import torch

from swm2.v3gpu import contract, episode as E, graph as G, keyed as KE, lab as LAB, records as RD, teach as T, worlds as W
from evidence import crossed
from fidelity import order
from memory import choose, scores
from read import Library

KIDS = 24


def research(memories, env, key, plan, J=None):
    """Every memory (list of texts) works on every problem of ``env``, side by side, with the same keys -> [(artifact place, notes)] as one episode over len(memories) * B problems"""
    B, S = env.B, len(memories)
    i = torch.arange(B, device="cuda").repeat(S)
    e, k = env.pick(i), key[i]
    first = G.Graphs.cat([G.parse(m).to("cuda").pick(torch.arange(len(m), device="cuda").repeat(B)) for m in memories])
    j = None if J is None else SimpleNamespace(X=J.X[i], y=J.y[i])
    art, _, N = E.research_episode(None, e, plan, k, policy=LAB.evolution(), memory=first, kids=KIDS, n=2048, J=j)
    return art, N, e, k, j


def left(N, s, B, key, known=()):
    """What memory number s leaves of its episodes: {"best", "new", "blind"} -> texts, one a problem. best: the best held score, first graphs included; blind: one of the paid ones by chance, first graphs included; new: the best child
    whose computation is none of ``known`` (texts: the improver's own memory and the parent's; an edit often gives back a known computation)"""
    rows = torch.arange(s * B, (s + 1) * B, device="cuda")
    h, first = N.held[rows], (N.born[rows] == 0)
    paid = h > LAB.NEVER / 2
    u, every = KE.uniform(key, "left by chance", h.shape[1]), torch.zeros(N.B, 1, dtype=torch.long, device="cuda")
    have = {G.canon(t) for t in known}
    fresh = h.masked_fill(first | ~paid, -1e9)
    for b in range(B):                                                                       # down from the best child until one is no known computation
        for j in fresh[b].argsort(descending=True)[:64].tolist():
            i = every[:, 0].clone()
            i[rows[b]] = j
            if G.canon(N.pick(i[:, None]).text(int(rows[b]))) not in have:
                break
            fresh[b, j] = -1e9
    pick = dict(best=h, new=fresh, blind=u.masked_fill(~paid, -1.0))
    out = {}
    for k, v in pick.items():
        j = every.clone()
        j[rows] = v.argmax(1)[:, None]
        g, ok = N.pick(j), v.max(1).values > (LAB.NEVER / 2 if k != "blind" else 0)
        out[k] = [g.text(int(r)) for r, o in zip(rows, ok) if bool(o)]
    return out


def union(*lists):
    """Texts without doubles (the same computation counts once), in order"""
    seen, out = set(), []
    for t in (t for l in lists for t in l):
        c = G.canon(t)
        if c not in seen:
            seen.add(c)
            out.append(t)
    return out


def improve(pairs, label, rate, plan, size=64):
    """pairs {name: (parent texts, texts left)} -> {name: the improved memory}. All graphs are rated once, on the same ``rate`` fresh practice problems. Also: millions of operations of the rating of each"""
    every = union(*(l for p in pairs.values() for l in p))
    place = {G.canon(t): i for i, t in enumerate(every)}
    held, _, cost = scores(G.parse(every).to("cuda"), label, rate, W.TRAIN, plan)
    out, paid = {}, {}
    for k, (p, l) in pairs.items():
        on = torch.zeros(len(every), dtype=torch.bool, device="cuda")
        on[[place[G.canon(t)] for t in union(p, l)]] = True
        out[k] = [every[j] for j in choose(held, on, size)]
        paid[k] = round(float(cost[:, on].sum()))
    return out, paid


def lineage(o, seed, old, gens, R, Z, plan, name):
    """-> {arm: memory} after every generation, what everything cost"""
    f = f"{RD.RUNS}/descend_{name}_{o}.json"
    d = json.load(open(f)) if os.path.exists(f) else dict(done=0, line=[old], practice=[old], arms=[], paid=[], tried=[])
    for g in range(d["done"] + 1, gens + 1):
        t0 = time.time()
        key, w, env, _ = T.problems(f"descend {seed} {o} {g} research", R, W.TRAIN, most=2048)
        who = d["line"][:g]                                                                  # I_0 .. I_(g-1)
        N = research(who, env, key, plan)[1]
        L = [left(N, s, R, key, who[s] + old) for s in range(g)]
        pairs = {"line": (d["line"][-1], L[-1]["best"]), "practice": (d["practice"][-1], L[0]["best"]), "late": (old, L[-1]["best"]), "early": (old, L[0]["best"]),
                 "late new": (old, L[-1]["new"]), "early new": (old, L[0]["new"]), "blind": (old, L[-1]["blind"])}
        if g > 2:
            pairs["mid"] = (old, L[-2]["best"])
        out, rated = improve(pairs, f"descend {seed} {o} {g} rate", Z, plan)
        d["line"].append(out["line"])
        d["practice"].append(out["practice"])
        d["arms"].append(out)
        d["paid"].append(dict(research=[round(float(N.spent[s * R:(s + 1) * R].sum())) for s in range(g)], rating=rated))
        best = [round(float(N.held[s * R:(s + 1) * R].max(1).values.mean()), 4) for s in range(g)]
        d["tried"].append(dict(best_held=best, trainings=[round(float((N.held[s * R:(s + 1) * R] > LAB.NEVER / 2).sum(1).float().mean())) for s in range(g)], of_old={k: len({G.canon(t) for t in m} & {G.canon(t) for t in old}) for k, m in out.items()}))
        d["done"] = g
        json.dump(d, open(f + ".tmp", "w"))
        os.replace(f + ".tmp", f)
        print("owner", o, "generation", g, json.dumps(d["tried"][-1]), round(time.time() - t0), "s", flush=True)
    return d


if __name__ == "__main__":
    contract.check()
    name, seed, lib, kw = sys.argv[1], int(sys.argv[2]), Library(sys.argv[3]), dict(a.split("=", 1) for a in sys.argv[4:])
    num = lambda k, v: type(v)(float(kw.get(k, v)))
    O, gens, R, Z, targets = num("owners", 6), num("generations", 3), num("research", 48), num("rate", 32), num("targets", 32)
    plan = LAB.Plan(updates=150, batch=128, purse=num("purse", 100000.0), whole=True, chunk=num("chunk", 1536), learn=LAB.learning(kw.get("learn", "1.3.1.1.1.1")))
    print("card", RD.cap(num("gb", 7)), "GB", flush=True)
    old = [lib.graphs.text(i) for i in order(lib)[:64]]
    D = [lineage(o, seed, old, gens, R, Z, plan, name) for o in range(O)]
    arms = ["line", "practice", "late", "early", "late new", "early new", "blind"] + (["mid"] if gens > 2 else [])
    res, t0 = {}, time.time()
    for part in kw.get("parts", "new,known").split(","):
        f = f"{RD.RUNS}/descend_{name}_{part}.pt"
        L = torch.load(f) if os.path.exists(f) else {}
        key, w, env, _ = T.problems(f"descend {seed} judged {part}", targets, W.DEVELOP if part == "new" else W.TRAIN, most=2048)
        J = W.Judge(w, 1024)
        for o in range(-1, O):                                                               # -1: the old memory, the same for all owners
            mem = {"old": old} if o < 0 else {**{a: D[o]["arms"][-1][a] for a in arms}, **{f"line {g}": D[o]["line"][g] for g in range(1, gens)}}
            for a in [list(mem)[i:i + 4] for i in range(0, len(mem), 4)]:
                if all((o, x) in L for x in a):
                    continue
                art, N, e, k, j = research([mem[x] for x in a], env, key, plan, J)
                d = LAB.fresh(art, e, 2048, plan, k, j)
                for s, x in enumerate(a):
                    r = slice(s * targets, (s + 1) * targets)
                    L[o, x] = dict(loss=d.mix[r].cpu(), one=d.one[r].cpu(), spent=N.spent[r].cpu(), refit=d.work[r].cpu(), tried=(N.held[r] > LAB.NEVER / 2).sum(1).cpu(), begin=N.loss[r][:, :64].gather(1, N.held[r][:, :64].argmax(1)[:, None])[:, 0].cpu())
                    print(part, "owner", o, x, "four", round(float(L[o, x]["loss"].mean()), 4), "before search", round(float(L[o, x]["begin"].mean()), 4), "tried", round(float(L[o, x]["tried"].float().mean())), round(time.time() - t0), "s", flush=True)
                torch.save(L, f + ".tmp")
                os.replace(f + ".tmp", f)
        V = {x: torch.stack([L[o, x]["loss"] for o in range(O)]) for x in sorted({k[1] for k in L if k[0] >= 0})}
        V["old"] = L[-1, "old"]["loss"].expand(O, -1)
        against = [("late", "early"), ("late", "blind"), ("late new", "early new"), ("line", "practice"), ("line", "old"), ("practice", "old"), ("early", "old"), ("blind", "old")] + ([("late", "mid"), ("mid", "early")] if gens > 2 else []) + [("line" if g + 1 == gens else f"line {g + 1}", f"line {g}") for g in range(1, gens)]
        res[part] = dict(loss={x: round(float(v.mean()), 4) for x, v in V.items()}, gain={f"{a} over {b}": crossed(V[b] - V[a]) for a, b in against}, families=[w.name(i) for i in range(targets)],
                         by_owner={x: [round(float(z), 4) for z in v.mean(1)] for x, v in V.items()}, losses={x: [[round(float(z), 4) for z in r] for r in v] for x, v in V.items()},
                         spent={x: round(float(torch.stack([L[o, x]["spent"] for o in range(O)]).mean())) for x in V if x != "old"}, refit={x: round(float(torch.stack([L[o, x]["refit"] for o in range(O)]).mean())) for x in V if x != "old"})
        print(part, json.dumps({k: res[part][k] for k in ("loss", "gain", "by_owner", "spent")}), flush=True)
    RD.save(f"v3_descend_{name}", dict(choice=sys.argv[3], learn=list(plan.learn), owners=O, generations=gens, research=R, rate=Z, purse=plan.purse, targets=targets, results=res, paid=[x["paid"] for x in D], tried=[x["tried"] for x in D], memories=[dict(line=x["line"][1:], arms=x["arms"][-1]) for x in D], complete=True))
