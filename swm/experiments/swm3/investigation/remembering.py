"""Compositional memory test (EXECUTION_PRIORITIES section 8). One seed = one world with four hidden mechanisms of its own.

Experience: tasks with one mechanism each or none (128 rows). Then new tasks with few rows that combine several mechanisms, as a sum or one applied to the output of another; the
combinations never occur in the experience and nobody says which mechanisms are in a task. Everything is chosen by the learner's own leave-one-out error; scores are
independent rows. Arms:
  learned    the memory it built itself, reused step by step
  none       the same search without memory
  direct     no memory, but the target itself gets the exhaustive two-step search that found the mechanisms (more computation on the target)
  random     as many mechanisms of the same kind that do not occur in this world
  unrelated  a memory built from the same amount of experience without shared mechanisms
  nearest    only the one stored computation that fits the target best, no combination of several
  together   the best placement of every stored computation at once, without choosing or composing
  network    an ordinary shared network trained on the same experience, then fitted to the target
  true       privileged: the real mechanisms
  .. ahead   the same library; two stored computations, one inside the other, compete with every single step (learned, random, unrelated, true)
  direct ahead  the strongest search without memory: all pairs of the 80 two-step computations, about 14 million candidates per problem. (An earlier version of this text called
             it infeasible; the independent check of 2026-12-27 ran it in 28 CPU seconds per problem.)
and ``without``: the learned memory minus one abstraction, on tasks that need it and tasks that do not."""
import time

import numpy as np
import torch

from swm2.investigation import builder as U
from swm2.investigation import memory as Y
from swm2.investigation import meta as M

TARGETS = ("single", "sum2", "nest2", "sum3", "nest3")
LEVEL = {"learned": 0.2, "none": 0.2, "direct": 0.2, "random": 0.2, "unrelated": 0.2, "nearest": 0.2, "true": 0.2}       # threshold of the learner's own error, one value for all


def solve(key, kind, n, mechs, lib, count=24, turns=6, level=0.2, mode=None, split=1, reach=True, ahead=False, pairs=99):
    """-> (log independent loss relative to the start [count], mechanisms of every task, abstractions used, candidates looked at, CPU seconds). Problems are made in worlds of 8 for
    every arm; ``split`` only divides the work of large searches (until 2026-12-27 a smaller world was made instead, which gave that arm other problems)."""
    G, T, used, cand, t0 = [], [], [], 0, time.process_time()
    for g in range(0, count, 8):
        whole = Y.tasks(("target", *key, n, g), min(8, count - g), n, mechs, kind, library=tuple(lib))
        T += whole.truth
        for part in np.array_split(np.arange(whole.B), split):
            w = whole.clone(part) if split > 1 else whole
            w.reach = reach
            start, k = w.loss(), len(lib)
            choose = U.loo(level)
            if mode == "nearest" and k:
                P, C = w.candidates()
                s = np.where(P[:, 1] >= len(U.OPS), w.outcomes(P, C)["loo"], -9)
                c = U.best(P, s, w.B, -8)
                w.only = np.array([[P[c[i], 1] - len(U.OPS) == j for j in range(k)] for i in range(w.B)])
            if mode == "together":
                turn = iter(range(k))

                def choose(w, P, C, turn=turn):
                    j = next(turn, None)
                    return np.full(w.B, -1) if j is None else U.best(P, np.where(P[:, 1] == len(U.OPS) + j, w.outcomes(P, C)["loo"], -9), w.B, -8)
            if ahead:
                U.grow_ahead(w, choose, turns, level, pairs=pairs)
            else:
                U.grow(w, choose, k if mode == "together" else turns)
            G += np.log(w.loss() / start).tolist()
            used += w.used
            cand += w.cost["candidates"]
    return {"gain": np.round(G, 4).tolist(), "truth": T, "used": used, "candidates": cand, "per_problem": round(cand / count), "cpu_s": round(time.process_time() - t0, 2)}


def shared_network(seed, mechs, count, targets, rows, tn=24, steps=1500, wide=128):
    """Trunk trained on all experience tasks together, one output per task; on the target a ridge reader on its features and the inputs, or tuning of the whole network."""
    t0 = time.process_time()
    torch.manual_seed(seed)
    W = [Y.tasks(("experience", "w", seed, g), 4, 128, mechs, "single", share=0.7) for g in range(0, count, 4)]
    X, y = torch.tensor(np.concatenate([w.Z[:, :U.D, :128] for w in W]), dtype=torch.float32).mT, torch.tensor(np.concatenate([w.y[:, :128] for w in W]), dtype=torch.float32)
    trunk, head = torch.nn.Sequential(torch.nn.Linear(U.D, wide), torch.nn.GELU(), torch.nn.Linear(wide, wide), torch.nn.GELU()), torch.nn.Parameter(torch.zeros(len(X), wide + U.D))
    o, stop = torch.optim.AdamW([*trunk.parameters(), head], lr=3e-3, weight_decay=1e-2), (np.inf, None, 0)
    for s in range(steps):                                                                   # 96 rows per task teach, 32 choose the moment to stop (without it the trunk learned its tasks by heart)
        l = ((torch.einsum("tnf,tf->tn", torch.cat([trunk(X[:, :96]), X[:, :96]], -1), head) - y[:, :96]) ** 2).mean()
        o.zero_grad(), l.backward(), o.step()
        if s % 10 == 9:
            with torch.no_grad():
                v = float(((torch.einsum("tnf,tf->tn", torch.cat([trunk(X[:, 96:]), X[:, 96:]], -1), head) - y[:, 96:]) ** 2).mean())
            if v < stop[0]:
                stop = (v, [p.detach().clone() for p in trunk.parameters()], s + 1)
    with torch.no_grad():
        for p, q in zip(trunk.parameters(), stop[1]):
            p.copy_(q)
    out, meta = {}, time.process_time() - t0
    for kind in targets:
        for n in rows:
            rid, tun, truth, t1 = [], [], [], time.process_time()
            for g in range(0, tn, 8):
                w = Y.tasks(("target", "w", seed, n, g), 8, n, mechs, kind)
                truth += w.truth
                start = np.log(w.loss())
                x, yy = torch.tensor(w.Z[:, :U.D], dtype=torch.float32).mT, torch.tensor(w.y, dtype=torch.float32)
                with torch.no_grad():
                    h = trunk(x)
                    sd = h[:, :n].std(1, keepdim=True)                                       # units that hardly move on the learning rows are left out: dividing by their spread blew them up elsewhere
                    h = torch.where(sd < 0.1 * sd.median(2, keepdim=True).values, 0.0, (h - h[:, :n].mean(1, keepdim=True)) / (sd + 1e-6)).clamp(-3, 3).double()
                best = None
                for lam, scale in [(l, c) for l in (0.3, 1, 3, 10, 30) for c in (0, 0.03, 0.1, 0.3, 1)]:      # scale 0: without the trunk, so it can never do much worse than the inputs alone
                    f = torch.cat([scale * h, x.double()], -1)
                    a = f[:, :n]
                    K = a @ a.mT
                    A = torch.linalg.inv(K + lam * torch.eye(n))
                    al = A @ yy[:, :n, None].double()
                    e = ((lam * al[..., 0] / (lam * torch.diagonal(A, dim1=1, dim2=2) - 1 / n).clamp(min=0.02)) ** 2).mean(1)      # 1/n: the mean was taken with the row that is left out
                    p = (f @ a.mT @ al)[..., 0]
                    if best is None or float(e.mean()) < best[0]:                            # one setting for the group of problems: steadier than one per problem
                        best = (float(e.mean()), p)
                rid += (np.log(((best[1] - yy)[:, n:] ** 2).mean(1).numpy()) - start).tolist()
                P = [torch.nn.Parameter(p.detach()[None].repeat(8, *[1] * p.dim())) for p in trunk.parameters()] + [torch.nn.Parameter(torch.zeros(8, wide + U.D))]
                q = torch.optim.AdamW(P, lr=1e-3, weight_decay=1e-2)
                fw = lambda x: torch.nn.functional.gelu(torch.nn.functional.gelu(x @ P[0].mT + P[1][:, None]) @ P[2].mT + P[3][:, None])
                for s in range(200):
                    l = ((torch.einsum("tnf,tf->tn", torch.cat([fw(x[:, :n]), x[:, :n]], -1), P[4]) - yy[:, :n]) ** 2).mean(1).sum()
                    q.zero_grad(), l.backward(), q.step()
                with torch.no_grad():
                    p = torch.einsum("tnf,tf->tn", torch.cat([fw(x), x], -1), P[4])
                tun += (np.log(((p - yy)[:, n:] ** 2).mean(1).numpy()) - start).tolist()
            r = min((rid, tun), key=np.mean)                                                 # the better of its two ways, chosen in its favour
            out[f"{kind} {n}"] = {"gain": np.round(r, 4).tolist(), "truth": truth, "ridge": round(float(np.mean(rid)), 4), "tuned": round(float(np.mean(tun)), 4), "cpu_s": round(time.process_time() - t1, 2)}
    out["trunk"] = {"kept_out_loss": round(stop[0], 4), "steps": stop[2]}
    return out, meta


CELLS = ("sum2 24", "sum3 24", "nest2 24", "sum2 48", "sum3 48", "nest2 48")
ARMS = ("learned", "none", "direct", "random", "unrelated", "nearest", "together", "true", "learned ahead", "random ahead", "unrelated ahead", "true ahead", "direct ahead")


def run(seed=0, count=48, tn=24, curve=((4, 1), (8, 1), (16, 2), (32, 2)), arms=ARMS, network=True, exhaustive=16):
    """``exhaustive``: number of targets for "direct ahead", all pairs of the 80 two-step computations without any memory (about 14 million candidates per problem)."""
    t0, mechs = time.time(), Y.mechanisms(seed)
    c0 = time.process_time()
    mem = Y.learn(Y.Memory(), ("w", seed), count, mechs)
    meta = {"cpu_s": round(time.process_time() - c0, 1), **mem.log}
    lib = mem.library()
    mem.save(f"{M.RUNS}/memory_{seed}_store.json")
    lib = Y.Memory.load(f"{M.RUNS}/memory_{seed}_store.json").library()                      # used from the file, as after a restart
    who = [[j for j, m in enumerate(mechs) if Y.alike(t, m, 0.9)] for t in lib]
    other = Y.learn(Y.Memory(), ("u", seed), count, mechs, share=0.0).library() if "unrelated" in arms else []
    L = {"learned": lib, "none": [], "direct": U.two_steps(), "random": Y.mechanisms(seed, max(4, len(lib)), avoid=mechs), "unrelated": other, "nearest": lib, "together": lib, "true": mechs}
    out = {"seed": seed, "experience": meta, "mechanisms": [str(m) for m in mechs], "library": [str(t) for t in lib], "which": who, "found": len({j for w in who for j in w}), "unrelated_library": [str(t) for t in other], "arms": {}, "without": {}, "curve": {}}
    for a in arms:
        b, full = a.split()[0], a == "direct ahead"
        out["arms"][a] = {c: solve(("w", seed), *c.split()[:1], int(c.split()[1]), mechs, L[b], exhaustive if full else tn, mode=a, split=8 if full else 2 if b == "direct" else 1, reach=b != "direct",
                                   ahead=a.endswith("ahead"), pairs=1 if full else 99) for c in (("nest2 48",) if full else CELLS)}
        print(seed, a, {k: (round(float(np.mean(v["gain"])), 2), v["per_problem"]) for k, v in out["arms"][a].items()}, round(time.time() - t0), "s", flush=True)
    if network:
        out["arms"]["network"], out["network_meta_cpu_s"] = shared_network(seed, mechs, count, ("sum2", "nest2", "sum3"), (24, 48), tn)
    n = 48
    for i, t in enumerate(lib):                                                              # remove one abstraction that corresponds to a mechanism
        if who[i]:
            for k in ("sum2", "nest2"):
                r, full = solve(("w", seed), k, n, mechs, [x for j, x in enumerate(lib) if not set(who[j]) & set(who[i])], tn, ahead=True), out["arms"]["learned ahead"][f"{k} {n}"]
                d, need = np.array(r["gain"]) - np.array(full["gain"]), np.array([bool(set(who[i]) & set(q)) for q in full["truth"]])
                out["without"][f"{i} {k}"] = {"mechanisms": who[i], "needs": d[need].round(4).tolist(), "needs_not": d[~need].round(4).tolist()}
    for c, support in curve:                                                                 # how much experience is needed. After few tasks nothing can have been found twice: once must do there
        l = Y.learn(Y.Memory(), ("w", seed), c, mechs).library(support=support)
        out["curve"][str(c)] = {"library": len(l), "support": support, **{f"{k} {n}": solve(("w", seed), k, n, mechs, l, tn, ahead=True)["gain"] for k in ("sum2", "nest2")}}
    out["wall_s"] = round(time.time() - t0)
    M.save(f"remembering_{seed}", out)
    print(seed, "found", out["found"], "without", {k: (round(float(np.mean(v["needs"] or [0])), 2), round(float(np.mean(v["needs_not"] or [0])), 2)) for k, v in out["without"].items()}, "curve", {c: (round(float(np.mean(v[f"sum2 {n}"])), 2), round(float(np.mean(v[f"nest2 {n}"])), 2)) for c, v in out["curve"].items()}, out["wall_s"], "s", flush=True)
