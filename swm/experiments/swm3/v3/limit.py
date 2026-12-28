"""PRIVILEGED diagnosis, no arm of any comparison: would the loop do better if somebody handed it the right graph? python limit.py NAME SEED MEMORY [problems=64 P=16 learn=1.0.0.1.0.1.2 purse=230000 kids=24 long=4000]
The same evolution from the same first graphs of MEMORY (v3_memory_NAME.SET), of which the last two are replaced:
  found   by nothing (the ordinary loop)
  right   by the two hand-written graphs (reach.HAND) of the problem's TRUE mechanism
  wrong   by those of another new mechanism: the price and the harm of replacing two graphs
Deployed with the usual updates and, outside the purse, with ``long``; "forced": two of the four deployed graphs are the hand-written ones, whatever they scored."""
import dataclasses
import json
import sys
import time

import torch

from swm2.v3gpu import contract, episode as E, graph as G, lab as LAB, records as RD, teach as T, worlds as W
from arena import remembered
from evidence import pair
from reach import HAND

FAMILIES = tuple(HAND)


def first(mem, names, S, shift):
    """64 graphs a problem -> block after block; the last two from the mechanism ``shift`` places after the true one (None: untouched)"""
    P = len(names)
    g = mem.pick(torch.arange(S, device="cuda").repeat(P))
    if shift is None:
        return g
    hand = G.parse([t for m in names for t in HAND[FAMILIES[(FAMILIES.index(m) + shift) % len(FAMILIES)]]]).to("cuda")
    j = torch.arange(P * S, device="cuda").view(P, S)
    j[:, -2:] = P * S + torch.arange(2 * P, device="cuda").view(P, 2)
    return G.Graphs.cat([g, hand]).pick(j.flatten())


def roots(parent):
    """[B, N] -> the first graph from which each descends"""
    r = torch.arange(parent.shape[1], device=parent.device).expand_as(parent).clone()
    for i in range(parent.shape[1]):                                                         # parents come before their children
        p = parent[:, i]
        r[:, i] = torch.where(p >= 0, r.gather(1, p.clamp(min=0)[:, None])[:, 0], r[:, i])
    return r


if __name__ == "__main__":
    contract.check()
    name, seed, memory, kw = sys.argv[1], int(sys.argv[2]), sys.argv[3], dict(a.split("=", 1) for a in sys.argv[4:])
    num = lambda k, v: type(v)(float(kw.get(k, v)))
    n, problems, P, S, kids, long = num("rows", 2048), num("problems", 64), num("P", 16), num("first", 64), num("kids", 24), num("long", 4000)
    plan = LAB.Plan(updates=num("updates", 150), batch=num("batch", 128), purse=num("purse", 230000.0), chunk=num("chunk", 1536), whole=True, learn=LAB.learning(kw.get("learn", "1.0.0.1.0.1.2")))
    print("card", RD.cap(num("gb", 5)), "GB", flush=True)
    nets, L, fam, t0 = {}, {}, [], time.time()
    for q in range(problems // P):
        key, w, env, _ = T.problems(f"arena {seed} new {q}", P, W.DEVELOP, most=n)
        J, names = W.Judge(w, 1024), [w.name(i) for i in range(P)]
        fam += names
        for arm, shift in (("found", None), ("right", 0), ("wrong", 1)):
            art, _, N = E.research_episode(None, env, plan, key, policy=LAB.evolution(), memory=first(remembered(memory, nets), names, S, shift), kids=kids, n=n, read=256, J=J)
            r = L.setdefault(arm, {})
            add = lambda k, v: r.setdefault(k, []).append(v.float().cpu())
            for word, p in (("", plan), (" long", dataclasses.replace(plan, final=long))):
                d = LAB.fresh(art, env, n, p, key, J)
                add("four" + word, d.mix), add("one" + word, d.one), add("work" + word, d.work)
                if shift == 0:
                    hand, texts = [t for m in names for t in HAND[m]], list(art.texts)
                    for b in range(P):
                        for i in (0, 1):
                            old = json.loads(texts[b * art.top + 2 + i])
                            texts[b * art.top + 2 + i] = json.dumps({**json.loads(hand[2 * b + i]), **({"learn": old["learn"]} if "learn" in old else {})})
                    f = LAB.fresh(type(art)(**{**vars(art), "texts": texts}), env, n, p, key, J)
                    add("forced" + word, f.mix), add("hand 1" + word, f.each[:, 2]), add("hand 2" + word, f.each[:, 3])
            root = roots(N.parent)
            add("of the four from the two", (root.gather(1, art.chosen) >= S - 2).float().mean(1))
            add("best of the two at first", N.held[:, S - 2:S].max(1).values), add("best of the others at first", N.held[:, :S - 2].max(1).values)
            add("tried", (N.held > LAB.NEVER / 2).sum(1)), add("spent", N.spent)
            print(q, arm, {k: round(float(v[-1].mean()), 4) for k, v in r.items()}, round(time.time() - t0), "s", flush=True)
        torch.save(dict(L=L, fam=fam), f"{RD.RUNS}/v3_limit_{name}_part.pt")
    A = {a: {k: torch.cat(v) for k, v in r.items()} for a, r in L.items()}
    R = {"right over wrong": pair(A["wrong"]["four"], A["right"]["four"], 8), "right over found": pair(A["found"]["four"], A["right"]["four"], 8), "right over wrong, long": pair(A["wrong"]["four long"], A["right"]["four long"], 8),
         "forced over found": pair(A["found"]["four"], A["right"]["forced"], 8), "forced over found, long": pair(A["found"]["four long"], A["right"]["forced long"], 8), **{f"long over usual, {a}": pair(A[a]["four"], A[a]["four long"], 8) for a in A}}
    by = {f: {a: {k: round(float(v[[i for i, x in enumerate(fam) if x == f]].mean()), 4) for k, v in A[a].items()} for a in A} for f in FAMILIES if f in fam}
    print(json.dumps(R), flush=True)
    print(json.dumps(by), flush=True)
    RD.save(f"v3_limit_{name}", dict(privileged=True, memory=memory, problems=problems, learn=list(plan.learn), purse=plan.purse, final=plan.final, long=long, mean={a: {k: round(float(v.mean()), 4) for k, v in r.items()} for a, r in A.items()}, results=R, by_family=by, families=fam,
                                     by_problem={a: {k: [round(float(x), 4) for x in v] for k, v in r.items()} for a, r in A.items()}, complete=True))
