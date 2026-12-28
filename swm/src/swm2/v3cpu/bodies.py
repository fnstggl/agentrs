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


ARMS = ("learned", "blind", "random", "random, long", "learned, again", "random, again")


def bodies_of(space, origins, learned, blind, seed=0, more=340, extra=70, long=dict(tries=850, best=8), arms=ARMS):
    """One body per arm from the origins of a history -> {arm: (body, {"seconds", "nats"})}"""
    import time

    from . import propose as PO
    from . import space as SP
    rest, out = [o.best() for o in origins], {}
    for arm, how in {"learned": dict(tries=16, ask=PO.Asker(space, learned, seed=seed)), "blind": dict(tries=extra, ask=PO.Asker(space, blind, mode="free", seed=seed)), "random": dict(tries=more), "random, long": dict(long)}.items():
        if arm not in arms:
            continue
        t = time.process_time()
        op, l = SP.find(space, origins, seed=seed, rest=rest, **how)
        out[arm] = (op, {"seconds": round(time.process_time() - t, 2), "nats": round(l - sum(rest), 2), "from": arm})
    for arm in ("learned", "random"):
        if arm + ", again" in arms:
            t = time.process_time()
            op, _ = SP.refind(space, origins, out[arm][0], seed=seed)
            sec = out[arm][1]["seconds"] + time.process_time() - t
            out[arm + ", again"] = (op, {"seconds": round(sec, 2), "nats": round(float(SP.posterior(space, op, origins, rest)) - sum(rest), 2), "from": arm})
    return out


def lived(m, key, B, T, op, fams):
    """B origins of one operation, each with T problems -> problems, true pairs [B], libraries with the given operations that have seen all problems"""
    from . import lives as LI
    P, dom, _ = LI.life(key, B, T, fams=fams, steps=1, unknown=True, taste=(op,))
    L = [PG.Library(m) for _ in range(B)]
    for ep in P:
        for b, l in enumerate(L):
            l.rest(ep["raw"][b], ep["y"][b].numpy(), int(ep["k"][b]), ep["sd"][b].numpy() > 0)
    return P, [list(dict.fromkeys(tuple(p[1:]) for p in d["made"])) for d in dom], L


def exchange(m, key, op, fams, reference, sets, B=6, T=9, before=4, D=20):
    """``sets``: [(labels of the rows, {arm: body})]. Beside them always: unchanged (twice), empty and the true operation -> rows"""
    from . import lives as LI
    P, dom, _ = LI.life((*key, "recipients"), B, T, fams=fams, steps=1, unknown=True, taste=(op,))
    sets = [({}, {"unchanged": reference, "unchanged, other name": reference, "empty": None, "true": LI.UNKNOWN[op]}), *sets]
    rows = []
    for b in range(B):
        pairs = list(dict.fromkeys(tuple(p[1:]) for p in dom[b]["made"]))
        lib = PG.Library(m, words={SLOT: reference})
        for ep in P[:before]:
            lib.rest(ep["raw"][b], ep["y"][b].numpy(), int(ep["k"][b]), ep["sd"][b].numpy() > 0)
        graphs = {"true pairs": [(SLOT, *sorted(p)) for p in pairs], "found": list(lib.kept)}
        past = list(lib.past)
        for t in range(before, T):
            ep = {k: v[b:b + 1] for k, v in P[t].items() if isinstance(v, torch.Tensor)}
            x = lib.view(np.concatenate([P[t]["raw"][b], P[t]["rawq"][b]]))
            for g, graph in graphs.items():
                ref = columns(reference, graph, x, past, D)
                for label, who in sets:
                    seen = {a: columns(v, graph, x, past, D) for a, v in who.items()} | {"reference": ref}
                    for a, r in fork(m, ep, seen, list(who), "reference").items():
                        rows.append({"operation": op, "history": -1, **label, "recipient": b, "problem": t, "graph": g, "arm": a, "slots": len(slots(graph)), **{k: round(v, 5) for k, v in r.items()}})
    return rows


def experiment(m, space, learned, blind, key, op, other, fams, H=3, N=4, B=6, T=9, before=4, D=20, say=print):
    """One operation, one trained learner: H histories of N origins -> bodies of every arm; B recipients. ``other``: an operation of another kind (its bodies must cost)
    -> rows {history, recipient, problem, graph, arm, 8, new, replay, restart}, log of the searches"""
    _, _, L = lived(m, (*key, "donors"), H * N, 8, op, fams)
    O = [IN.Origin(l) for l in L]
    made = [bodies_of(space, O[h * N:(h + 1) * N], learned, blind, seed=h) for h in range(H)]
    say("bodies", op)
    _, _, W = lived(m, (*key, "wrong"), N, 8, other, fams)
    wrong = bodies_of(space, [IN.Origin(l) for l in W], learned, blind, arms=("random",))["random"][0]
    _, _, F = lived(m, (*key, "reference"), N, 8, op, fams)
    reference = bodies_of(space, [IN.Origin(l) for l in F], learned, blind, seed=99, arms=("random",))["random"][0]      # belongs to no arm
    rows = exchange(m, key, op, fams, reference, [({}, {"wrong operation": wrong}), *(({"history": h}, {a: v[0] for a, v in x.items()}) for h, x in enumerate(made))], B, T, before, D)
    return rows, [dict(operation=op, history=h, arm=a, z=[round(float(c), 4) for c in v[0].z], **v[1]) for h, x in enumerate(made) for a, v in x.items()]
