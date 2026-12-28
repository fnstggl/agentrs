"""Everybody does research on the same new problems with the same purse; only the proposer differs. python arena.py NAME SEED CHOICE arms=.. [rows=2048 problems=64 P=16 purse=200000 updates=150 batch=128 kids=96 parts=known,new ties=1 (0: worlds.py)]
Arms (NAME, or NAME:KIDS or NAME:KIDS:TIMES for other rounds than ``kids`` and ``times``): evolution | tails (it only rewrites tails) | few, many (4 or 32 parents instead of 12) | screened | chance | library | WHO@RECORD[@CONTROL], RECORD a network of scout.py (v3_scout_NAME), CONTROL one of
  foreign   it is told the rows and outcomes of another problem with as many classes (its own graphs stay)
  mute      it is told nothing about outcomes (same network)
decides@RECORD@G.I.O[@shuffled]: a decider of recur.py (generation, improver, owner) says which of the children written by chance are trained
WHO: rates (chance writes the children, it forecasts and picks), writes (its own editor writes them, it forecasts and picks), blurts (its editor writes, nothing is forecast)
The purse pays for proposals and trials after the 64 first graphs; an investigator pays for its own thinking. In the end everybody deploys alike: the four graphs with the best held scores, new weights, 1000 updates on all rows, private judge.
Reported: private loss after deployment by problem; loss of the best graph so far against operations; how good the forecasts were that were written down before each trial."""
import json
import sys
import time
from types import SimpleNamespace

import torch

from swm2.v3gpu import contract, episode as E, graph as G, lab as LAB, mirror as MI, records as RD, teach as T, workspace as WS, worlds as W
from evidence import donors, pair
from fidelity import order
from read import Library
from scout import HEAR


def network(record):
    d = RD.load(record)
    a = WS.Investigator(**d["cfg"]).cuda()
    a.load_state_dict(d["m"])
    return a.eval(), d["hear"], d["n"]


def foreign(k):
    j = donors(k)

    def f(x):
        n = x["notes"]
        return {**x, "X": x["X"][j], "y": x["y"][j], "notes": SimpleNamespace(**{**vars(n), "held": n.held[j], "said": n.said[j], "on": n.on & n.on[j]})}
    return f


def remembered(name, nets):
    if name not in nets:
        record, which = name.rsplit(".", 1)
        nets[name] = G.parse(json.load(open(f"{RD.RUNS}/{record}.json"))["sets"][which]).to("cuda")
    return nets[name]


def proposer(arm, lib, rest, env, times, nets):
    who, *more = arm.split("@")
    if who == "always":                                                                      # always@1.3.1.1.1.1: evolution of the graph where everything learns by this one rule (lab.LADDERS)
        return LAB.always(tuple(int(x) for x in more[0].split(".")), LAB.evolution())
    if not more:
        return dict(evolution=LAB.evolution, coupled=LAB.coupled, rules=lambda: LAB.coupled(graph=0.0, rule=1.0), tails=lambda: LAB.evolution(edits=False), few=lambda: LAB.evolution(best=4), many=lambda: LAB.evolution(best=32, power=1.5), chance=lambda: LAB.chance, library=lambda: LAB.shelf(lib.graphs.pick(rest)), screened=LAB.screened)[who]()
    if who == "decides":                                                                     # decides@v3_recur_NAME@GENERATION.IMPROVER.OWNER
        g, i, own = more[1].split(".")
        d = RD.load(more[0])
        if more[2:] not in ([], ["shuffled"]):
            raise ValueError(arm)
        return LAB.guided(MI.Decide(MI.unpack(d[f"{g} {i}"], owner=int(own)), None, 1, torch.zeros(env.B, dtype=torch.long, device="cuda"), blind=d.get("blind", False), shuffled=bool(more[2:])), times)
    if more[0] not in nets:
        nets[more[0]] = network(more[0])
    a, hear, n = nets[more[0]]
    h = dict(HEAR[hear])
    tell = None
    if more[1:] == ["foreign"]:
        tell = foreign(env.k)
    elif more[1:] == ["mute"]:
        h["heard"] = False
    elif more[1:]:
        raise ValueError(arm)
    return LAB.scouted(a, times=times, n=n, tell=tell, **{**dict(rates={}, writes=dict(own=True), blurts=dict(own=True, rate=False))[who], **h})


if __name__ == "__main__":
    contract.check()
    name, seed, lib, kw = sys.argv[1], int(sys.argv[2]), Library(sys.argv[3]), dict(a.split("=", 1) for a in sys.argv[4:])
    num = lambda k, v: type(v)(float(kw.get(k, v)))
    n, problems, P, S, kids, times = num("rows", 2048), num("problems", 64), num("P", 16), num("first", 64), num("kids", 96), num("times", 8)
    plan = LAB.Plan(updates=num("updates", 150), batch=num("batch", 128), purse=num("purse", 200000.0), chunk=num("chunk", 1536), whole=bool(num("whole", 0)), learn=LAB.learning(kw.get("learn", "1.3.1.1.1.1")))
    print("card", RD.cap(num("gb", 7)), "GB", flush=True)
    o, res, nets, arms = torch.tensor(order(lib), device="cuda"), {}, {}, kw["arms"].split(",")
    for part in kw.get("parts", "known,new").split(","):
        L, t0 = {a: {k: [] for k in ("one", "four", "spent", "all in", "thought", "tried", "curve", "forecast")} for a in arms}, time.time()
        fam = []
        for q in range(problems // P):
            key, w, env, _ = T.problems(f"arena {seed} {part} {q}", P, W.TRAIN if part == "known" else W.DEVELOP, most=n, ties=bool(num("ties", 1)))
            J = W.Judge(w, 1024)
            fam += [w.name(i) for i in range(P)]
            for arm in arms:
                bare, *own = arm.split(":")
                bare, _, mem = bare.partition("+")                                           # WHO+RECORD.SET: starts from the graphs of a memory (memory.py) instead of the 64 fixed ones
                kids_, times_ = int(own[0]) if own else kids, int(own[1]) if len(own) > 1 else times
                curve = []
                see = lambda N, t: curve.append(((N.spent if plan.whole else N.spent - (N.start if t else N.spent)).cpu(), N.loss.gather(1, N.held.argmax(1)[:, None])[:, 0].cpu()))
                art, _, N = E.research_episode(None, env, plan, key, policy=proposer(bare, lib, o[S:], env, times_, nets), memory=lib.graphs.pick(o[:S].repeat(P)) if not mem else remembered(mem, nets).pick(torch.arange(S, device="cuda").repeat(P)), kids=kids_, n=n, read=256, J=J, watch=see)
                d, r = LAB.fresh(art, env, n, plan, key, J), L[arm]
                for k, v in (("one", d.one), ("four", d.mix), ("spent", N.spent - N.start), ("all in", N.spent + d.work), ("thought", N.spent - N.start - N.trained), ("tried", (N.held > LAB.NEVER / 2).sum(1).float())):
                    r[k].append(v.cpu())
                r["curve"].append(curve)
                for t, at, f in getattr(N, "said_before", []):                               # forecasts were written before the trials: against what came
                    if N.held.shape[1] > at:
                        was = N.held[:, :at].argmax(1)
                        real = ((N.loss[:, at:at + kids_] - N.loss.gather(1, was[:, None])) / WS.GAIN).cpu()
                        ok = real < 1e3
                        r["forecast"].append((t, float(((f[..., 0] - real.clamp(-6, 1.5)) ** 2)[ok].mean()), float(real[ok].mean()), float(f[..., 0][ok].mean())))
                print(part, q, arm, "one", round(float(d.one.mean()), 4), "four", round(float(d.mix.mean()), 4), "tried", round(float(r["tried"][-1].mean())), "spent", round(float(r["spent"][-1].mean())), round(time.time() - t0), "s", flush=True)
        J_ = {a: {k: torch.cat(v[k]) for k in ("one", "four", "spent", "all in", "thought", "tried")} for a, v in L.items()}
        grid = [plan.purse * x for x in (0.0, 0.125, 0.25, 0.5, 1.0)]

        def by(arm, g):                                                                      # loss of the best graph when at most g had been spent
            out = []
            for c in L[arm]["curve"]:
                s, l = torch.stack([x[0] for x in c]), torch.stack([x[1] for x in c])
                out.append(l.gather(0, ((s <= g).sum(0) - 1).clamp(min=0)[None])[0])
            return round(float(torch.cat(out).mean()), 4)
        res[part] = dict(loss={a: {k: round(float(v.mean()), 4) for k, v in x.items()} for a, x in J_.items()}, over={a: pair(J_[arms[0]]["four"], x["four"], 8) for a, x in J_.items() if a != arms[0]},
                         against_last={a: pair(x["four"], J_[arms[-1]]["four"], 8) for a, x in J_.items() if a != arms[-1]}, curve={a: {int(g): by(a, g) for g in grid} for a in arms}, forecast={a: L[a]["forecast"][:12] for a in arms if L[a]["forecast"]},
                         families=fam, by_problem={a: [round(float(v), 4) for v in x["four"]] for a, x in J_.items()})
        print(part, json.dumps({k: res[part][k] for k in ("loss", "over", "against_last", "curve")}), flush=True)
    RD.save(f"v3_arena_{name}", dict(choice=sys.argv[3], rows=n, problems=problems, purse=plan.purse, whole=plan.whole, learn=list(plan.learn), ties=bool(num("ties", 1)), updates=plan.updates, batch=plan.batch, kids=kids, times=times, arms=arms, results=res, complete=True))
