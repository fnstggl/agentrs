"""One state at eight rows, one slot in a fixed graph, only the operation in the slot exchanged (results/swm3/v3cpu/DESIGN_BODIES.md, R000042/F89)"""
import numpy as np
import torch

from . import invent as IN
from . import programs as PG
from . import relations as RE

SLOT = "slot"


def ordered(body, pairs, past):
    """The order of the inputs in every slot that explains the earlier problems of the origin better. ``past``: [(rows in the frame of the origin, classes, number of classes)] -> pairs"""
    out = []
    for a, b in pairs:
        g = []
        for p, q in ((a, b), (b, a)):
            Z = [PG.standard(PG.run((SLOT, p, q), X, {SLOT: body})[None]) for X, _, _ in past]
            g.append(sum(float(PG.alone(z, y, k)[0]) for z, (_, y, k) in zip(Z, past)))
        out.append((a, b) if g[0] >= g[1] else (b, a))
    return out


def fill(program, order):
    """The program with every slot's inputs in the given order. ``order``: unordered pair -> ordered pair"""
    if isinstance(program, int):
        return program
    if program[0] == SLOT and all(isinstance(q, int) for q in program[1:]):
        return (SLOT, *order[frozenset(program[1:])])
    return (program[0], *(fill(q, order) for q in program[1:]))


def slots(programs):
    """Unordered pairs of inputs on which a slot sits"""
    out = []
    for p in programs:
        if not isinstance(p, int):
            if p[0] == SLOT and all(isinstance(q, int) for q in p[1:]):
                out.append(frozenset(p[1:]))
            else:
                out += slots(p[1:])
    return list(dict.fromkeys(out))


def columns(body, graph, x, past, D):
    """What the learner sees of the rows x (in the frame of the origin): one column a program. ``body`` None: no retention, programs with a slot stay empty -> [rows, D]"""
    Z = np.zeros((len(x), D), np.float32)
    if body is not None:
        at = slots(graph)
        order = dict(zip(at, ordered(body, [tuple(sorted(p)) for p in at], past)))
    for j, p in enumerate(graph):
        if slots([p]):
            if body is None:
                continue
            p = fill(p, order)
        Z[:, j] = PG.standard(PG.run(p, x, {SLOT: body} if body is not None else {}))
    return torch.as_tensor(Z)[None]


@torch.no_grad()
def fork(m, ep, seen, bodies, reference, cuts=(8, 16, 32)):
    """``ep``: one problem {y [1, n], k [1], yq [1, q]}; ``seen``: name -> columns of rows and questions. The state after cuts[0] rows is made with ``reference`` and copied; every body goes on from there.
    -> name -> {"8": before anything new, "new", "replay", "restart"}: loss"""
    n, y, k = cuts[-1], ep["y"][:, :cuts[-1]], ep["k"]
    loss = lambda lq, f: float(-RE.right(torch.logsumexp(lq + f["logw"][:, :, None, None], 1), ep["yq"]).mean())
    N = ep["y"].shape[1]
    ref = seen[reference]
    start = m.start(1)
    R = m.rows(ref[:, :cuts[0]], y[:, :cuts[0]], k)
    for t in range(m.first):
        start = m.revise(start, R, True, None, t)
    out = {}
    for name in bodies:
        X, Xq = seen[name][:, :n], seen[name][:, N:]
        r = {}
        for way in ("new", "replay"):
            f, old = dict(start), cuts[0]
            R = m.rows(X[:, :old], y[:, :old], k)
            if way == "new":
                r["8"] = loss(m.forecast(f, R, Xq), f)
            for c in cuts[1:]:
                if way == "new":
                    lp = m.forecast(f, R, X[:, old:c])
                    s = torch.gather(lp, 3, y[:, None, old:c, None].expand(-1, m.K, -1, 1))[..., 0].sum(2)
                    f = dict(f, logw=torch.log_softmax(f["logw"] + m.tau.exp() * s, 1))
                    R, old = m.rows(X[:, :c], y[:, :c], k), c
                for t in range(m.again):
                    f = m.revise(f, R, True, None, t)
            r[way] = loss(m.forecast(f, R, Xq), f)
        o, _ = m.acquire(X, y, k, cuts, Xq, False)
        r["restart"] = float(-RE.right(o[-1][0], ep["yq"]).mean())
        out[name] = r
    return out


def bodies_of(space, origins, learned, blind, seed=0, more=112):
    """One body per arm from the origins of a history -> {arm: (body, {"seconds", "nats"})}"""
    import time

    from . import propose as PO
    from . import space as SP
    rest, out = [o.best() for o in origins], {}
    for arm, how in {"learned": dict(tries=16, ask=PO.Asker(space, learned, seed=seed)), "blind": dict(tries=16, ask=PO.Asker(space, blind, mode="free", seed=seed)), "random": dict(tries=more, best=4)}.items():
        t = time.process_time()
        op, l = SP.find(space, origins, seed=seed, rest=rest, **how)
        out[arm] = (op, {"seconds": round(time.process_time() - t, 2), "nats": round(l - sum(rest), 2)})
    return out
