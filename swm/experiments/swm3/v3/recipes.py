"""Is there anything for an improver of the researcher to find? (headroom before recursion, AR31-02). python recipes.py NAME START [many=20 steps=80 B=64 seed=0 panel=256 gb=3]
A recipe says how a reader practises: ten numbers in [-1, 1] -> share of random programs among the problems, how much each of the eleven kinds is favoured (three numbers), how many rows and in how many portions, passes of thought, share of
random answers, learning rate, weight decay. Recipe 0 is the one in use (all zero but for the programs' share of a half); the others are drawn by chance. Every recipe changes the SAME reader START twice, with two separate streams of practice.
Panels: "choose" (eleven known kinds and programs) for whoever picks a recipe, "judge" (the four open kinds nobody practises on, and known ones) for us. A recipe picked by the first practice and the first panel is scored by the second
practice and the second panel, so that neither luck of the practice nor of the questions counts as a find."""
import json
import math
import random
import sys
import time

import torch

from swm2.v3gpu import contract, keyed as KE, programs as PR, records as RD, teach as T, workspace as WS, worlds as W
from evidence import pair
from read import stages

KINDS_, AX = len(W.TRAIN), 10
AXES = torch.nn.functional.normalize(torch.randn(KINDS_, 3, generator=torch.Generator().manual_seed(7)), dim=1)


def meaning(z):
    """Ten numbers in [-1, 1] -> a recipe in words the trainer understands"""
    f = lambda i, lo, hi: lo + (hi - lo) * (float(z[i]) + 1) / 2
    w = torch.softmax(2.5 * AXES @ torch.as_tensor(z[1:4], dtype=torch.float32), 0) * 32
    many = [max(0, round(float(x))) for x in w]
    return dict(programs=min(max(f(0, 0, 1), 0), 1), families=tuple(k for k, m in zip(W.TRAIN, many) for _ in range(m)) or W.TRAIN, rows=f(4, -1.2, 1.2), portions=f(5, -1.5, 1.5), passes=f(6, -1.5, 1.5),
                noise=tuple(round(f(7, 0, 0.2) * x, 3) for x in (0.0, 0.5, 1.0)), lr=4e-4 * 10 ** f(8, -1, 1), wd=0.05 * 10 ** f(9, -1, 1))


def drawn(r, options, slope):
    return r.choices(options, [math.exp(slope * i / (len(options) - 1) * 2) for i in range(len(options))])[0]


def practise(agent, z, stream, steps, B, warm=10):
    """Changes ``agent`` by so many steps of the recipe; the numbers of the problems, rows and questions depend on ``stream`` and the step only"""
    c, par = meaning(z), [p for k, p in agent.named_parameters() if k.startswith(("rows", "net", "slots", "gates", "answer", "now", "surprise"))]
    o = torch.optim.AdamW([dict(params=[p for p in par if p.dim() >= 2], weight_decay=c["wd"]), dict(params=[p for p in par if p.dim() < 2], weight_decay=0.0)], lr=c["lr"], betas=(0.9, 0.98), fused=True)
    usual, bad = agent.cfg["depth"], 0
    for s in range(steps):
        r = random.Random(f"recipe {stream} {s}")
        for g in o.param_groups:
            g["lr"] = c["lr"] * min(1, (s + 1) / warm) * (0.1 + 0.9 * (0.5 + 0.5 * math.cos(math.pi * s / steps)))
        a = drawn(r, (8, 16, 32, 64, 128), c["rows"])
        ns = [a * 2 ** j for j in range(drawn(r, (1, 2, 3), c["portions"])) if a * 2 ** j <= 128]
        agent.depth = drawn(r, (1, 2, 3), c["passes"])
        key, w, env, judge = PR.problems(f"recipe {stream} {s}", B, c["programs"], c["families"], c["noise"], q=64)
        with torch.autocast("cuda", torch.bfloat16):
            asked = agent.rows(judge.X)
        out, _ = stages(agent, env, key, ns, asked, 0)
        o.zero_grad()
        torch.stack([-x.direct.gather(2, judge.y[..., None]).mean() for x in out]).mean().backward()
        n = torch.nn.utils.clip_grad_norm_(par, 1.0)
        if torch.isfinite(n):
            o.step()
        else:
            bad += 1
    agent.depth = usual
    return bad


@torch.no_grad()
def exam(agent, panel, B=64):
    """Loss by problem and number of rows; ``panel``: list of (how problems are made)"""
    L = []
    for make in panel:
        key, w, env = make()
        J = W.Judge(w, 128)
        with torch.autocast("cuda", torch.bfloat16):
            asked = agent.rows(J.X)
        L.append(torch.stack([-stages(agent, env, key, [n], asked, 0)[0][-1].direct.gather(2, J.y[..., None]).mean((1, 2)) for n in (8, 32, 128)], 1).float().cpu())
    return torch.cat(L)


def panels(seed, P, B=64):
    known = lambda n, i, f: lambda: T.problems(f"recipes {n} {seed} {i}", B, f, ties=False)[:3]
    prog = lambda n, i: lambda: PR.problems(f"recipes {n} {seed} {i}", B, 1.0)[:3]
    m = P // B // 2
    return dict(choose=[known("choose", i, W.TRAIN) for i in range(m)] + [prog("choose", i) for i in range(m)], new=[known("judge new", i, W.DEVELOP) for i in range(2 * m)], known=[known("judge known", i, W.TRAIN) for i in range(m)])


def fresh(start):
    a = WS.Investigator(**start["cfg"]).cuda()
    a.load_state_dict(start["m"], strict=True)
    return a


if __name__ == "__main__":
    contract.check()
    name, start, kw = sys.argv[1], RD.load(sys.argv[2]), dict(x.split("=", 1) for x in sys.argv[3:])
    num = lambda k, v: type(v)(float(kw.get(k, v)))
    many, steps, B, seed, P, t0 = num("many", 20), num("steps", 80), num("B", 64), num("seed", 0), num("panel", 256), time.time()
    print("card", RD.cap(num("gb", 3)), "GB", flush=True)
    r = random.Random(f"recipes {seed}")
    Z = [[0.0] * AX] + [[r.uniform(-1, 1) for _ in range(AX)] for _ in range(many - 1)]
    pan, L, bad = panels(seed, P), {}, {}
    before = {p: exam(fresh(start), v) for p, v in pan.items()}
    print("before", {p: [round(float(x), 4) for x in v.mean(0)] for p, v in before.items()}, round(time.time() - t0), "s", flush=True)
    for i, z in enumerate(Z):
        for rep in (0, 1):
            a = fresh(start)
            bad[i, rep] = practise(a, z, f"{seed} {rep}", steps, B)
            for p, v in pan.items():
                L[i, rep, p] = exam(a, v)
            c = meaning(z)
            print(i, rep, {p: [round(float(x), 4) for x in (before[p] - L[i, rep, p]).mean(0)] for p in pan}, {k: round(c[k], 4) for k in ("programs", "rows", "lr")}, round(time.time() - t0), "s", flush=True)
    A = {p: torch.stack([torch.stack([L[i, rep, p] for rep in (0, 1)]) for i in range(many)]) for p in pan}      # [recipes, 2, problems, rows]
    res = {}
    for p in pan:
        m = A[p].mean((2, 3))
        c = m - m.mean(0)
        res[f"agreement of the two practices, {p}"] = round(float((c[:, 0] * c[:, 1]).sum() / (c[:, 0].norm() * c[:, 1].norm())), 3)
        res[f"spread between recipes, {p}"] = round(float((c[:, 0] * c[:, 1]).mean().clamp(min=0).sqrt()), 5)
        res[f"noise of one practice, {p}"] = round(float((m[:, 0] - m[:, 1]).square().mean().div(2).sqrt()), 5)
    for a_, b_ in ((0, 1), (1, 0)):
        i = int(A["choose"][:, a_].mean((1, 2)).argmin())
        res[f"chosen by practice {a_}"] = dict(recipe=i, **{p: dict(over_the_one_in_use=pair(A[p][0, b_].mean(1), A[p][i, b_].mean(1), 8), over_no_practice=pair(before[p].mean(1), A[p][i, b_].mean(1), 8), over_the_average_recipe=pair(A[p][:, b_].mean((0, 2)), A[p][i, b_].mean(1), 8)) for p in ("new", "known")})
    for k, v in res.items():
        print(k, v, flush=True)
    torch.save(dict(Z=Z, losses=A, before=before), f"{RD.RUNS}/v3_recipes_{name}.pt")
    RD.save(f"v3_recipes_{name}", dict(start=sys.argv[2], many=many, steps=steps, B=B, seed=seed, recipes=Z, skipped={f"{i} {j}": v for (i, j), v in bad.items() if v}, results=res, complete=True))
