"""Late exchange of failure messages (review R000034/F80) on a trained investigator whose children are solved.
python late.py NAME MODEL SEED [B=96 batches=4 n=32 rounds=1]
One moment is frozen: evidence bought, graphs written, their trial paid and measured, nothing heard yet. From copies of this state the investigator hears
    own     what its graphs really did, row by row, and the summaries of the trial
    donor   the whole message of another problem with as many rows and classes
    none    a message without content (the trial is paid all the same)
and revises. ``stay``: it hears its own and does not revise. Rows, purse and random numbers are the same in all arms; that the states were equal before is checked by digest, that the messages differ and what they changed is
recorded. Then graphs of one arm are fitted with the written weights of another, with fresh starts that depend on the problem only, and weighted in three ways: equally (nothing learned from labels twice), by their
leave-one-out scores, and with the belief of the investigator as well."""
import hashlib
import json
import sys
from types import SimpleNamespace

import torch

from swm2.v3gpu import contract, crossing as CR, episode as E, graph as G, records as RD, teach as T, workspace as WS, worlds as W
from evidence import buy, donors, pair

ARMS = ("own", "donor", "none")


def digest(s):
    h = hashlib.sha256()
    for k, v in sorted(s.__dict__.items()):
        for x in (v.values() if isinstance(v, dict) else [getattr(v, f) for f in G.Graphs.F] if isinstance(v, G.Graphs) else [v]):
            h.update(x.detach().float().cpu().numpy().tobytes() if torch.is_tensor(x) else str(x).encode())
    return h.hexdigest()[:16]


@torch.no_grad()
def once(agent, env, key, judge, n, rounds):
    B, K, dev = env.B, agent.K, env.dev
    bud = E.Budget(labels=n, rounds=12, how="solve")
    script = buy(n) + ("revise",) + ("probe", "revise") * rounds
    pol = E.Script(*script)
    f = CR.freeze(agent, env, bud, key, pol)
    if len(f["w"]) != B:
        raise ValueError("not everybody could pay for the trial")
    away, copy, out, end = donors(env.k), lambda: f["s"].pick(torch.arange(B, device=dev)), {}, {}
    msg = {"own": (f["feed"], f["tried"]), "donor": (f["feed"][away], f["tried"][away]), "none": (f["feed"] * 0, f["tried"] * 0)}
    seen = {digest(copy()) for _ in range(2)}
    for a, m in {**msg, "stay": msg["own"]}.items():
        s = copy()
        seen.add(digest(s))
        E.listen(agent, env, s, f["w"], *m, f["on"], f["cost"], f["said"], f["before"])
        s.round += 1
        other = lambda s, w, feed, tried, a=a: {"own": (feed, tried), "stay": (feed, tried), "donor": (feed[away], tried[away]), "none": (feed * 0, tried * 0)}[a]     # later trials are exchanged in the same way
        _, tr, s = E.research_episode(agent, env, bud, key, E.Intervention(feedback=other), policy=E.Script(*script[:len(buy(n)) + 2]) if a == "stay" else pol, state=s)
        end[a] = E.together(agent, s, tr[-1].out.belief)
    if len(seen) != 1:
        raise RuntimeError("the arms did not start from one state")
    go = lambda a: E.deploy_together(a, env, bud, key, judge, seed="late refit")
    for a in end:
        for b in end:
            if a != b and "stay" in (a, b):
                continue
            d = go(SimpleNamespace(**{**end[a].__dict__, "made": end[b].made, "rule": end[b].rule}))
            t = f"graphs {a}, weights {b}"
            out[f"{t}, equal"], out[f"{t}, scored"], out[f"{t}, believed"], out[f"{t}, one"] = d.equal, d.scored, d.loss, d.one
    same = lambda a, b: torch.stack([(getattr(end[a].graphs, x) == getattr(end[b].graphs, x)).reshape(B * K, -1).all(1) for x in G.Graphs.F]).all(0).view(B, K).float().mean(1)
    out["share of graphs that a donor's message left as they were"], out["work"] = same("own", "donor"), end["own"].work
    out["size of the exchange"] = (msg["own"][1] - msg["donor"][1]).square().mean((1, 2)).sqrt()
    out["no donor"] = (away == torch.arange(B, device=dev)).float()
    return out


if __name__ == "__main__":
    contract.check()
    name, model, seed, kw = sys.argv[1], sys.argv[2], int(sys.argv[3]), {k: int(v) for k, v in (a.split("=", 1) for a in sys.argv[4:])}
    B, batches, n, rounds = (kw.get(k, v) for k, v in (("B", 96), ("batches", 4), ("n", 32), ("rounds", 1)))
    print("card", RD.cap(6), "GB", flush=True)
    d = RD.load(model)
    agent = WS.Investigator(**(d["cfg"] if "cfg" in d else d["conf"]["model"])).cuda()
    agent.load_state_dict(d["m"])
    res = {}
    for part, fam in (("known", W.TRAIN), ("new", W.DEVELOP)):
        rows = []
        for i in range(batches):
            key, w, env, _ = T.problems(f"late {seed} {i}", B, fam)
            rows.append(once(agent, env, key, W.Judge(w, 256), n, rounds))
        r = {k: torch.cat([x[k] for x in rows]) for k in rows[0]}
        o = {k: round(float(v.mean()), 4) for k, v in r.items()}
        ref = lambda u: r[f"graphs own, weights own, {u}"]
        o["costs"] = {f"{k} [{u}]": pair(r[f"{k}, {u}"], ref(u)) for u in ("equal", "scored", "believed", "one") for k in ("graphs donor, weights donor", "graphs none, weights none", "graphs donor, weights own", "graphs own, weights donor", "graphs stay, weights stay")}
        res[part] = o
        print(part, json.dumps(o["costs"], indent=1), flush=True)
    RD.save(f"v3_late_{name}", dict(model=model, digest=CR.seal(agent), problems=B * batches, rows=n, rounds=rounds, results=res, complete=True))
