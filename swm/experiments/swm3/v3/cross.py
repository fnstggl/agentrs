"""What the outcomes of its own trials are worth to a trained investigator: python cross.py NAME MODEL SEED [batches=12 B=48 policy=script|own swaps=6 work=100000]
MODEL: record of train.py. All arms work on the same problems with the same random numbers and the same purse. Every arm ends with a fresh learner and the private judge.
whole episodes   own; none (trials are paid and say nothing); swapped (they say what came out in another problem of the batch); no trials (thinking instead, compute stays for deployment); at once
                 (all rows bought, first graphs deployed); depth 1 and twice the trained depth; the investigator with another problem's graph at deployment
one frozen decision   the owner's v3/intervene.py on ``swaps`` problems of every batch: outcome exchanged, then graph, rule and action one by one
Problems of one batch share donors, so intervals are over batches."""
import json
import math
import sys

import torch

import train as TR
from swm2.v3gpu import contract, crossing as CR, episode as E, records as RD, teach as T, workspace as WS, worlds as W


def interval(x, batch):
    """Mean and 95% interval over batches (t, batches as the independent units)."""
    m = torch.stack([x[batch == b].nanmean() for b in batch.unique()])
    m = m[~torch.isnan(m)]
    n = len(m)
    if n < 3:
        return [round(float(m.mean()), 4) if n else None, None, None]
    t = {3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26, 11: 2.23, 12: 2.20, 16: 2.13, 24: 2.07}
    q = t[max(k for k in t if k <= n)] * float(m.std()) / math.sqrt(n)
    return [round(float(m.mean()), 4), round(float(m.mean()) - q, 4), round(float(m.mean()) + q, 4)]


def arms(kind, agent):
    full = E.Script(*TR.FULL) if kind == "script" else E.Learned(sure=True)
    quiet = [a if a != "probe" else "think" for a in TR.FULL]
    d = agent.depth
    return {"own": (full, {}), "none": (full, dict(feedback="none")), "swapped": (full, dict(feedback="swapped")), "no trials": (E.Script(*quiet), {}), "at once": (E.Script("observe", "observe", "observe", "observe", "deploy"), {}),
            "depth 1": (full, dict(depth=1)), "depth twice": (full, dict(depth=2 * d))}


if __name__ == "__main__":
    contract.check()
    name, model, seed, kw = sys.argv[1], sys.argv[2], int(sys.argv[3]), dict(a.split("=", 1) for a in sys.argv[4:])
    batches, B, swaps, kind = int(kw.get("batches", 12)), int(kw.get("B", 48)), int(kw.get("swaps", 6)), kw.get("policy", "script")
    print("card", RD.cap(6), "GB", flush=True)
    d = RD.load(model)
    agent = WS.Investigator(**(d.get("cfg") or d["conf"]["model"])).cuda()
    agent.load_state_dict(d["m"])
    agent.eval()
    bud, A, summary, public = E.Budget(work=float(kw.get("work", 1e5))), arms(kind, agent), {}, []
    for part, fam in (("known", W.TRAIN), ("new", W.DEVELOP)):
        L, W_, batch, fams, tab = {}, {}, [], [], []
        for i in range(batches):
            key, w, env, _ = T.problems(f"cross {seed} {part} {i}", B, fam)
            judge = W.Judge(w, 256, "cross judge")
            with torch.no_grad():
                for a, (pol, iv) in A.items():
                    art, tr, s = E.research_episode(agent, env, bud, key, E.Intervention(**iv), policy=pol)
                    r = E.deploy(art, env, bud, key, judge)
                    L.setdefault(a, []).append(r.loss)
                    W_.setdefault(a, []).append(r.work)
                    if a == "own":                                                           # its graphs, its rules, its rows; the graph of the neighbour
                        g = art.graphs
                        art.graphs = g.pick(torch.arange(B, device=env.dev).roll(1))
                        L.setdefault("foreign graph", []).append(E.deploy(art, env, bud, key, judge).loss)
                        art.graphs, plain = g, TR.RV.fixed(env, g, bud, key, art.n)
                        plain.left = art.left
                        L.setdefault("own graph, ordinary rule", []).append(E.deploy(plain, env, bud, key, judge).loss)
                rows = CR.pairs(agent, env, bud, key, judge, A["own"][0], most=swaps)
            tab += [dict(r, part=part, batch=i, family=fam[int(w.fam[r["problem"]])]) for r in rows]
            batch.append(torch.full((B,), i, device=env.dev))
            fams.append(w.fam)
            print(part, i, {a: round(float(v[-1].mean()), 3) for a, v in L.items()}, "pairs", len([r for r in rows if "refused" not in r]), flush=True)
        L, batch, fams = {a: torch.cat(v) for a, v in L.items()}, torch.cat(batch), torch.cat(fams)
        ok = [r for r in tab if "refused" not in r]
        b2 = torch.tensor([r["batch"] for r in ok])
        summary[part] = dict(loss={a: round(float(v.mean()), 4) for a, v in L.items()}, minus_own={a: interval(v - L["own"], batch) for a, v in L.items() if a != "own"}, work={a: round(float(torch.cat(v).mean())) for a, v in W_.items()},
                             families={f: {a: round(float(v[fams == j].mean()), 3) for a, v in L.items()} for j, f in enumerate(fam) if (fams == j).any()},
                             frozen=dict(pairs=len(ok), refused=len(tab) - len(ok), **{k: round(sum(r[k] for r in ok) / max(len(ok), 1), 3) for k in ("action_changed", "topology_changed", "update_changed")},
                                         **{k: interval(torch.tensor([r[k] for r in ok]), b2) for k in ("feedback_benefit", "graph_replacement_cost", "action_replacement_cost", "update_replacement_cost") if ok}))
        print(part, json.dumps(summary[part]), flush=True)
        public += [dict(part=part, batch=int(b), family=fam[int(f)], **{a: round(float(v[j]), 5) for a, v in L.items()}) for j, (b, f) in enumerate(zip(batch, fams))]
        public += [dict(r, rows={k: {x: (round(y, 5) if isinstance(y, float) else y[:12]) for x, y in c.items()} for k, c in r["rows"].items()}, snapshot=r["snapshot"][:12]) for r in ok]
    RD.save(f"v3_cross_{name}", dict(model=model, investigator=CR.seal(agent), policy=kind, budget=bud.work, summary=summary, rows=public, complete=True))
