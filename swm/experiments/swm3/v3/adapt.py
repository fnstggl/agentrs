"""Does a reader get better on ONE problem by learning from its own forecasts? python adapt.py NAME READER [seed=8 batches=2 B=32 rows=32,128 steps=0,4,16,64 lr=.03 mode=slots|all splits=1 parts=known,new ties=0]
A paid step: the rows that were bought are split by chance, three quarters are read, the labels of the last quarter are forecast, and the gradient of that forecast error changes something that belongs to this problem alone:
  slots   the starting state of the workspace (a displacement for every slot, zero at first)          all   a copy of all weights of the reader
Then the questions are answered from ALL bought rows, from the changed start. No label that was not bought is used, and no question is looked at. Controls: 0 steps; the displacement of another problem with as many classes
("foreign"). Work of a step: forward and backward, three forward readings."""
import sys
import time

import torch

from swm2.v3gpu import contract, episode as E, keyed as KE, records as RD, teach as T, workspace as WS, worlds as W
from evidence import donors, pair
from read import BUD


def mixed_up(env, order):
    """The same bought rows in another order"""
    o = env.pick(torch.arange(env.B, device=env.dev))
    o._X, o._y, o.most = o._X.gather(1, order[..., None, None].expand(-1, -1, *o._X.shape[2:])), o._y.gather(1, order), order.shape[1]
    return o


def answer(agent, env, key, n, asked, move=None):
    """Direct answers after one reading of the first n rows, the workspace starting displaced by ``move``"""
    s = E.begin(agent, env, BUD, key)
    if move is not None:
        s.Z = s.Z + move
    if n != env.first:
        old, s.n = s.n, torch.full_like(s.n, n)
        X, y, on = env.rows(s.n)
        with E._amp(s):
            e = agent.label(X, y, torch.full(y.shape, torch.nan, device=env.dev))
            s.E = torch.where((torch.arange(n, device=env.dev)[None] >= old[:, None])[..., None], e, torch.nn.functional.pad(s.E, (0, 0, 0, n - s.E.shape[1])).to(e.dtype))
    return E.think(agent, env, BUD, s, E.Intervention(), asked).direct


def error(agent, env, key, n, t, move=None):
    """Mean error [B] of the forecasts of a quarter of the n bought rows from the other three quarters; split number t"""
    e = mixed_up(env, KE.uniform(key, ("split", n, t), n).argsort(1))
    c = n - n // 4
    X, y, _ = e.rows(torch.full((e.B,), n, device=e.dev))
    with torch.autocast("cuda", torch.bfloat16):
        asked = agent.rows(X[:, c:])
    return -answer(agent, e, key, c, asked, move).gather(2, y[:, c:, None])[..., 0].mean(1)


def loss(agent, env, key, n, J, move=None):
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        asked = agent.rows(J.X)
    with torch.no_grad():
        return -answer(agent, env, key, n, asked, move).gather(2, J.y[..., None])[..., 0].mean(1)


if __name__ == "__main__":
    contract.check()
    name, reader, kw = sys.argv[1], RD.load(sys.argv[2]), dict(a.split("=", 1) for a in sys.argv[3:])
    num = lambda k, v: type(v)(float(kw.get(k, v)))
    seed, batches, B, lr, mode, splits, ties, t0 = num("seed", 8), num("batches", 2), num("B", 32), num("lr", 0.03), kw.get("mode", "slots"), num("splits", 1), bool(num("ties", 0)), time.time()
    rows, looks = [int(x) for x in kw.get("rows", "32,128").split(",")], [int(x) for x in kw.get("steps", "0,4,16,64").split(",")]
    print("card", RD.cap(num("gb", 4)), "GB", flush=True)
    agent = WS.Investigator(**reader["cfg"]).cuda().eval()
    agent.load_state_dict(reader["m"], strict=True)
    agent.requires_grad_(mode == "all")
    res = {}
    for part in kw.get("parts", "known,new").split(","):
        L = {}
        for q in range(batches):
            key, w, env, _ = T.problems(f"adapt {seed} {part} {q}", B, W.TRAIN if part == "known" else W.DEVELOP, ties=ties)
            J, away = W.Judge(w, 256), donors(env.k)
            for n in rows:
                put = lambda k, v: L.setdefault(f"{n} rows, {k}", []).append(v.detach().float().cpu())
                if mode == "slots":
                    move = torch.zeros(B, agent.S, agent.d, device="cuda", requires_grad=True)
                    o = torch.optim.Adam([move], lr=lr)
                    for t in range(max(looks) + 1):
                        if t in looks:
                            put(f"{t} steps", loss(agent, env, key, n, J, move.detach()))
                            if t:
                                put(f"{t} steps, foreign", loss(agent, env, key, n, J, move.detach()[away]))
                        if t < max(looks):
                            o.zero_grad()
                            sum(error(agent, env, key, n, t * splits + i, move).sum() for i in range(splits)).div(splits).backward()
                            o.step()
                else:
                    for b in range(B):
                        i = torch.tensor([b], device="cuda")
                        e, j = env.pick(i), type("J", (), dict(X=J.X[i], y=J.y[i]))
                        agent.load_state_dict(reader["m"], strict=True)
                        o = torch.optim.Adam([p for p in agent.parameters() if p.requires_grad], lr=lr)
                        many = i.expand(splits)
                        ks = torch.stack([KE.mix(key[b:b + 1] + 7919 * x)[0] for x in range(splits)])
                        for t in range(max(looks) + 1):
                            if t in looks:
                                put(f"{t} steps", loss(agent, e, key[i], n, j))
                            if t < max(looks):
                                o.zero_grad()
                                error(agent, env.pick(many), ks, n, t).mean().backward()
                                o.step()
            print(part, q, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
        A = {k: torch.cat(v) for k, v in L.items()}
        res[part] = dict(loss={k: round(float(v.mean()), 4) for k, v in A.items()}, gain={k: pair(A[k.split(",")[0] + ", 0 steps"], v, 8) for k, v in A.items() if ", 0 steps" not in k}, by_problem={k: [round(float(x), 4) for x in v] for k, v in A.items()})
        for k in A:
            print("  ", part, k.ljust(32), res[part]["loss"][k], res[part]["gain"].get(k, ""), flush=True)
    RD.save(f"v3_adapt_{name}", dict(reader=sys.argv[2], mode=mode, lr=lr, splits=splits, seed=seed, problems=batches * B, ties=ties, results=res, complete=True))
