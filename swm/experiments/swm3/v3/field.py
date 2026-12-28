"""Histories of research where trainings are scarce, for the investigator to learn from and to be judged on without paying again.
python field.py NAME SEED CHOICE [problems=2048 rows=2048 updates=150 batch=64 kids=96 rounds=2 read=256 parts=practice,known,new]
Every problem: the 64 fixed graphs are trained, then ``rounds`` pools of ``kids`` children of the best so far (evolution, lab.py). Kept for every graph: the held score, the answers to ``read`` held rows (class by class), the operations,
the score of a cheap closed-form solve, and the private loss, which only teaches (practice) or judges (known, new). A pool is what a proposer could have named at that moment: whoever picks from it, the outcome is already paid.
practice: known mechanisms. known, new: 128 further problems each, never practised. Written in pieces; an interrupted run goes on."""
import os
import sys
import time

import torch

from swm2.v3gpu import contract, graph as G, keyed as KE, lab as LAB, records as RD, solve as SO, teach as T, worlds as W
from fidelity import order
from read import Library

SMALL = ("op", "a", "b", "c", "slot", "rounds", "nv", "ns")


@torch.no_grad()
def screen(notes, rows=128, starts=4):
    """Leave-one-out score of every graph of the notes, solved with random inner weights on ``rows`` of the rows that train. -> [B, N], operations [B, N] in millions"""
    B, m = notes.B, notes.N
    at = torch.arange(B, device=notes.X.device)[:, None]
    i = (notes.w > 0).float().argsort(dim=1, descending=True, stable=True)[:, :rows]
    X, y = notes.X[at, i], notes.y[at, i]
    g, prob, s, w = notes.pick(torch.arange(m, device=X.device).expand(B, -1)), at.expand(-1, m).flatten(), [], []
    for j in torch.arange(B * m, device=X.device).split(2048):
        f = SO.Fit(g.pick(j), prob[j], X, y, torch.ones_like(y, dtype=torch.bool), notes.env.classes, KE.mix(notes.key[prob[j]] + 7919 * (j % m)), "screen", X[:, :0], E=starts)
        s.append(f.score)
        w.append(f.work)
    return torch.cat(s).view(B, m), torch.cat(w).view(B, m) / LAB.M


def history(name, P, fams, first, plan, kids, rounds, read, n):
    key, w, env, _ = T.problems(name, P, fams, most=n)
    J = W.Judge(w, 512)
    N = LAB.run(env, n, key, plan, first.pick(torch.arange(len(first), device="cuda").repeat(P)), LAB.evolution(), kids, rounds=rounds, J=J, notes=LAB.Notes(env, n, key, plan, read=read))
    s, c = screen(N)
    j = N.at(torch.arange(N.N, device="cuda").expand(P, -1)).flatten()
    g = N.graphs.pick(j)
    fl = G.Plan(g, torch.arange(P, device="cuda").repeat_interleave(N.N), P, check=False).flops.view(P, N.N)
    return dict(**{f: getattr(g, f).view(P, N.N, *getattr(g, f).shape[1:]).to(torch.int8).cpu() for f in SMALL}, held=N.held.cpu(), loss=N.loss.cpu(), said=N.said.cpu(), parent=N.parent.short().cpu(), cut=N.cut.to(torch.int8).cpu(), screen=s.cpu(), screen_cost=c.cpu(),
                flops=fl.cpu(), X=N.Xh[:, :read].half().cpu(), y=N.yh[:, :read].to(torch.int8).cpu(), k=env.k.cpu(), fam=w.fam.cpu())


if __name__ == "__main__":
    contract.check()
    name, seed, lib, kw = sys.argv[1], int(sys.argv[2]), Library(sys.argv[3]), dict(a.split("=", 1) for a in sys.argv[4:])
    num = lambda k, v: int(kw.get(k, v))
    problems, n, kids, rounds, read, P = num("problems", 2048), num("rows", 2048), num("kids", 96), num("rounds", 2), num("read", 256), num("P", 32)
    plan = LAB.Plan(learn=LAB.learning(kw.get("learn", "1.3.1.1.1.1")), updates=num("updates", 150), batch=num("batch", 64), chunk=num("chunk", 3072), purse=1e9)
    print("card", RD.cap(num("gb", 7)), "GB", flush=True)
    first = lib.graphs.pick(torch.tensor(order(lib)[:64], device="cuda"))
    t0, done = time.time(), {}
    for part in kw.get("parts", "known,new,practice").split(","):
        want = problems if part == "practice" else 128
        for b in range(want // P):
            f = f"v3_field_{name}_{part}_{b}"
            done.setdefault(part, []).append(f)
            if os.path.exists(f"{RD.RUNS}/{f}.pt"):
                continue
            RD.keep(f, history(f"field {seed if part == 'practice' else 'judged'} {part} {b}", P, W.DEVELOP if part == "new" else W.TRAIN, first, plan, kids, rounds, read, n))
            if b % 4 == 3 or b == 0:
                print(part, (b + 1) * P, "problems", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    RD.save(f"v3_field_{name}", dict(choice=sys.argv[3], learn=list(plan.learn), rows=n, updates=plan.updates, batch=plan.batch, held=plan.held, kids=kids, rounds=rounds, read=read, problems=problems, pieces=done, seconds=round(time.time() - t0), complete=True))
