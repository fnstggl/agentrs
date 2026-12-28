"""What research on earlier problems leaves behind for later ones: 64 graphs from which every new problem starts.
python memory.py NAME SEED CHOICE FIELD [use=1024 skip=0 most=320 rate=96 judge=128 size=64] (judge=0: nothing is judged here)
Candidates: the 64 graphs everybody starts from now, and from ``use`` recorded problems of known mechanisms (field.py: research by evolution)
    found    the graph with the best held score of every problem that is not one of the 64
    random   one of the graphs tried there, by chance: the same research without its outcomes
As many of both. All are trained on ``rate`` fresh practice problems; a set is chosen greedily so that the best held score within it is as high as possible on average over them (no cost, no private loss). Same rule for
    old      the 64 as they are;    kept: chosen from the 64 and the random ones;    found: chosen from the 64 and the found ones.
Judged without any search first: private loss of the graph with the best held score on ``judge`` fresh problems of known and of new mechanisms, next to what training the set costs. In the loop: arena.py, WHO+v3_memory_NAME.SET."""
import json
import sys
import time

import torch

from swm2.v3gpu import contract, graph as G, keyed as KE, lab as LAB, records as RD, teach as T, worlds as W
from evidence import pair
from fidelity import order
from read import Library
from scout import Field


@torch.no_grad()
def scores(graphs, label, problems, fams, plan, n=2048, P=16, judge=False):
    """Held scores, operations and, for the judge, private losses of all graphs on fresh problems -> [problems, len(graphs)]"""
    h, l, w_ = [], [], []
    each = P
    for q in range(-(-problems // each)):
        P = min(each, problems - q * each)
        key, w, env, _ = T.problems(f"{label} {q}", P, fams, most=n)
        N = LAB.Notes(env, n, key, plan)
        prob = torch.arange(P, device="cuda").repeat_interleave(len(graphs))
        J = W.Judge(w, 1024) if judge else None
        LAB.attempt(N, graphs.pick(torch.arange(len(graphs), device="cuda").repeat(P)), torch.full((P, len(graphs)), -1, device="cuda"), torch.zeros(P, len(graphs), dtype=torch.long, device="cuda"), 0, J)
        h.append(N.held)
        l.append(N.loss)
        w_.append(G.Plan(N.graphs, prob, P, check=False).flops.view(P, -1) * (3 * plan.updates * plan.batch + int(n * plan.held)) / 1e6)
    return torch.cat(h), torch.cat(l), torch.cat(w_)


def choose(held, allowed, size):
    """Greedy: the graph that raises the best held score of the set most, averaged over the problems. When nothing left raises it, a second cover of the problems is begun from what is left, then a third: every place is
    filled by merit. Equal gains: the better average, never the place in the list (until 18:10 on 2026-12-28 the first in the list was taken, which filled up with old graphs). -> positions in the order in which they were taken"""
    worst = -3.0
    h, left, out = held.double().clamp(min=worst), allowed.clone(), []
    mean = h.mean(0)
    best = torch.full((len(h),), worst, device=h.device, dtype=h.dtype)
    while len(out) < min(size, int(allowed.sum())):
        gain = (torch.maximum(h, best[:, None]) - best[:, None]).mean(0).masked_fill(~left, -1.0)
        top = float(gain.max())
        if top <= 1e-12 and bool((best > worst).any()):
            best = torch.full_like(best, worst)
            continue
        j = int(mean.masked_fill(gain < top - 1e-12, -torch.inf).argmax())
        out.append(j)
        left[j] = False
        best = torch.maximum(best, h[:, j])
    return out


def candidates(F, have, use, most, key, skip=0):
    """-> texts of the best and of a chance graph of the recorded problems; every computation once, none that is in ``have``"""
    i = torch.arange(skip, skip + use, device="cuda")
    best = F.d["held"][i].argmax(1)
    any_ = F.first + KE.integers(key, "any of those tried", F.N - F.first, use)[0]
    out = {}
    for name, j in (("found", best), ("random", any_)):
        g, seen, texts = F.graphs(i, j[:, None]), set(have), []
        for b in range(use):
            if name == "found" and int(j[b]) < F.first:
                continue
            t = g.text(b)
            c = G.canon(t)
            if c not in seen:
                seen.add(c)
                texts.append(t)
        out[name] = texts
    m = min(most, *(len(v) for v in out.values()))
    return {k: v[:m] for k, v in out.items()}


if __name__ == "__main__":
    contract.check()
    name, seed, lib, field, kw = sys.argv[1], int(sys.argv[2]), Library(sys.argv[3]), sys.argv[4], dict(a.split("=", 1) for a in sys.argv[5:])
    num = lambda k, v: type(v)(float(kw.get(k, v)))
    use, most, rate, judge, size = num("use", 1024), num("most", 320), num("rate", 96), num("judge", 128), num("size", 64)
    plan, t0 = LAB.Plan(updates=150, batch=128, chunk=num("chunk", 3072), learn=LAB.learning(kw.get("learn", "1.3.1.1.1.1"))), time.time()
    print("card", RD.cap(num("gb", 6)), "GB", flush=True)
    old = [lib.graphs.text(i) for i in order(lib)[:size]]
    F = Field(field, "practice")
    C = candidates(F, {G.canon(t) for t in old}, use, most, KE.keys(f"memory {seed}", 1), num("skip", 0))
    research = round(float(F.d["flops"][num("skip", 0):num("skip", 0) + use].double().sum() * (3 * 150 * 128 + 512) / 1e6))
    del F
    torch.cuda.empty_cache()
    m = len(C["found"])
    texts = old + C["found"] + C["random"]
    print("candidates", m, "of each kind", round(time.time() - t0), "s", flush=True)
    held, _, cost = scores(G.parse(texts).to("cuda"), f"memory {seed} practice", rate, W.TRAIN, plan)
    at = torch.arange(len(texts), device="cuda")
    pool = dict(found=(at < size) | ((at >= size) & (at < size + m)), kept=(at < size) | (at >= size + m))
    sets = {"old": list(range(size)), **{k: choose(held, v, size) for k, v in pool.items()}}
    what = lambda s: dict(of_the_old=sum(j < size for j in s), best_held=round(float(held[:, s].max(1).values.mean()), 4), cost=round(float(cost[:, s].sum(1).mean())))
    print("chosen", {k: what(s) for k, s in sets.items()}, round(time.time() - t0), "s", flush=True)
    paid = dict(rating=round(float(cost.sum())), research=research)
    res = {}
    for part, fams in (("known", W.TRAIN), ("new", W.DEVELOP)) if judge else ():
        every = sorted({j for s in sets.values() for j in s})
        h, l, c = scores(G.parse([texts[j] for j in every]).to("cuda"), f"memory judged {part}", judge, fams, plan, judge=True)
        r = {}
        for k, s in sets.items():
            i = torch.tensor([every.index(j) for j in s], device="cuda")
            r[k] = l[:, i].gather(1, h[:, i].argmax(1)[:, None])[:, 0]
        res[part] = dict(loss={k: round(float(v.mean()), 4) for k, v in r.items()}, cost={k: round(float(c[:, [every.index(j) for j in s]].sum(1).mean())) for k, s in sets.items()},
                         gain={"found over old": pair(r["old"], r["found"]), "kept over old": pair(r["old"], r["kept"]), "found over kept": pair(r["kept"], r["found"])}, by_problem={k: [round(float(x), 4) for x in v] for k, v in r.items()})
        print(part, {k: v for k, v in res[part].items() if k != "by_problem"}, round(time.time() - t0), "s", flush=True)
    RD.keep(f"v3_memory_{name}", dict(texts=texts, held=held.cpu(), cost=cost.cpu(), sets=sets))
    RD.save(f"v3_memory_{name}", dict(field=field, learn=list(plan.learn), use=use, skip=num("skip", 0), candidates=m, rate=rate, size=size, sets={k: [texts[j] for j in s] for k, s in sets.items()}, chosen={k: what(s) for k, s in sets.items()}, paid=paid, results=res, seconds=round(time.time() - t0), complete=True))
