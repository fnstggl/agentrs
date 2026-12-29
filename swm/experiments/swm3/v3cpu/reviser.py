"""The learned revisor (results/swm3/v3cpu/DESIGN_REVISE.md, second part):
  reviser.py make practice|test START STOP OUT.npz     groups with seven kinds of change, donor's forecasts included
  reviser.py train OUT.pt SEED STEPS full|deaf DATA.npz ...
  reviser.py judge LOCK.json OUT.jsonl DATA.npz FROM TO full_1.pt deaf_1.pt ...     test groups with seven kinds, beside the policies locked by changes.py
  reviser.py read LOCK.json OUT.jsonl ..."""
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src")]

from swm2.investigation import episodes as E                                                 # noqa: E402
from swm2.v3cpu import pins, revise as RV, reviser as RW                                     # noqa: E402

spec = importlib.util.spec_from_file_location("revise_room", os.path.join(HERE, "revise.py"))
ROOM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ROOM)
KINDS, W = RW.PRACTISED + RW.NOVEL, RV.LOT * RV.LOTS


def make(part, a, b, f):
    fams, R = {"practice": E.TRAIN_FAM, "test": E.HELD_FAM}[part], []
    for i in range(int(a), int(b)):
        g = RW.group((part, i), fams)
        X = RV.inputs(g["seed"], g["d"], RV.DONOR + 2048)
        P = ROOM.fit(X[:RV.DONOR], g["donor_y"], g["k"], trees=100)(X[g["rows"]])
        x, p, s = RW.seen(X[g["rows"]], P, g["column"], g["side"], g["k"])
        R.append(dict(x=x, p=p, s=s, y=g["y"], k=g["k"], number=i))
        if i % 50 == 0:
            print(i, round(time.process_time(), 1), flush=True)
    np.savez(f, **{q: np.stack([r[q] for r in R]) for q in R[0]})


def load(files):
    D = [np.load(f) for f in files]
    return {q: torch.from_numpy(np.concatenate([d[q] for d in D])) for q in D[0].files}


def batch(D, g, kind, live_n, live_m, asked=None):
    """``asked``: which of the 128 questions (all)"""
    y, k, e = D["y"][g, kind].long(), D["k"][g].long(), RV.FIRST + 2 * W
    c = torch.arange(y.shape[1]) if asked is None else torch.cat([torch.arange(e), e + torch.as_tensor(asked)])
    return D["x"][g][:, c], D["p"][g][:, c], D["s"][g][:, c], y[:, :e], RW.bought(live_n, live_m), torch.arange(4)[None] < k[:, None], y[:, c[e:]]


def losses(l, y):
    return -l.clamp_min(np.log(1e-4)).gather(-1, y[..., None])[..., 0].mean(-1)


def train(out, seed, steps, way, files, width=48, size=48):
    """First two thirds of the steps: forecasts only. Last third: beside them the worth of lots, taught by what lots really changed in the present network's loss"""
    torch.manual_seed(int(seed))
    r, D, steps = np.random.default_rng(int(seed)), load(files), int(steps)
    n, deaf = len(D["k"]), way == "deaf"
    M = RW.Reviser(width)
    o = torch.optim.AdamW(M.parameters(), 1e-3, weight_decay=.01)
    t0, log = time.time(), []
    for t in range(steps):
        for q in o.param_groups:
            q["lr"] = 1e-3 * min((t + 1) / 200, .5 * (1 + np.cos(np.pi * t / steps)) + .02)
        g, kind = torch.from_numpy(r.integers(n, size=size)), torch.from_numpy(r.integers(len(RW.PRACTISED), size=size))
        a, b = r.integers(0, RV.LOTS + 1, size), r.integers(0, 3, size) * r.integers(0, 2, size)
        x, p, s, y, live, real, yq = batch(D, g, kind, a, b, r.permutation(RW.ASKED)[:32])
        l, worth = M(x, p, s, y, live, real, deaf)
        now = losses(l, yq)
        z = now.mean()
        if t >= 2 * steps // 3:
            more, which = 2 ** r.integers(0, 3, size), r.integers(0, 2, size)                # one, two or four further lots, telling or placebo
            c, e = np.where(which == 0, np.minimum(a + more, RV.LOTS), a), np.where(which == 1, np.minimum(b + more, RV.LOTS), b)
            with torch.no_grad():
                then = losses(M(x, p, s, y, RW.bought(c, e), real, deaf)[0], yq)
            z = z + ((worth[torch.arange(size), torch.from_numpy(which * 3 + np.log2(more).astype(int))] - (now.detach() - then)) ** 2).mean()
        o.zero_grad()
        z.backward()
        torch.nn.utils.clip_grad_norm_(M.parameters(), 1.)
        o.step()
        log.append(float(now.mean().detach()))
        if (t + 1) % 250 == 0:
            print(t + 1, round(float(np.mean(log[-250:])), 4), round(time.time() - t0), "s", flush=True)
            torch.save({"state": M.state_dict(), "width": width, "way": way, "seed": int(seed), "step": t + 1, "steps": steps, "log": log}, out)


def restore(f):
    Z = torch.load(f, weights_only=True)
    M = RW.Reviser(Z["width"])
    M.load_state_dict(Z["state"])
    return M.eval(), Z["way"] == "deaf"


@torch.no_grad()
def act(M, deaf, D, g, kind, hears=None, fixed=None):
    """Buys while the forecast worth of a purchase exceeds its price (or a fixed number of telling lots) -> loss, telling lots, placebo lots. ``hears``: kind whose replies are heard after the first eight rows"""
    n, m = np.zeros(1, int), np.zeros(1, int)
    x, p, s, y, live, real, yq = batch(D, torch.tensor([g]), torch.tensor([kind]), n, m)
    if hears is not None:
        y = torch.cat([y[:, :RV.FIRST], D["y"][g, hears].long()[None, RV.FIRST:RV.FIRST + 2 * W]], 1)
    if fixed is not None:
        n[:] = fixed
    else:
        price = torch.tensor([1, 2, 4] * 2) * RV.PRICE
        while True:
            v = M(x, p, s, y, RW.bought(n, m), real, deaf)[1][0] - price
            for q in range(6):                                                               # no more than there is
                if (n if q < 3 else m)[0] + 2 ** (q % 3) > RV.LOTS:
                    v[q] = -1
            q = int(v.argmax())
            if v[q] <= 0:
                break
            (n if q < 3 else m)[0] += 1                                                      # one lot at a time, then it thinks again
    return float(losses(M(x, p, s, y, RW.bought(n, m), real, deaf)[0], yq)), int(n[0]), int(m[0])


HEARS = {"holds": "reversed", "reversed": "other", "renamed": "holds", "other": "holds", "shifted": "reversed", "merged": "other", "column swapped": "holds"}


def _changes():
    spec = importlib.util.spec_from_file_location("changes", os.path.join(HERE, "changes.py"))
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    return M


def rivals(CH, law, D, g, y, yq, rules):
    """The locked policies of ``changes.py`` on the same rows, with the donor's forecasts the network got; *exchanges* ask the donor's own model again"""
    k, x = int(D["k"][g]), D["x"][g].numpy()
    d = int((np.abs(x).sum(0) > 0).sum())
    X, P, s = x[:, :d] / (10 / d) ** .5, D["p"][g][:, :k].numpy().astype(float), D["s"][g].numpy()
    I, outs, at, out = CH.ideas(X, law, P, k), np.arange(RV.FIRST + W, RV.FIRST + 2 * W), np.arange(RV.FIRST + 2 * W, len(x)), {}
    y = y.numpy().astype(int)
    for rule in rules:
        way, n = rule.rsplit(" ", 1)
        rows = np.r_[np.arange(RV.FIRST), outs[:int(n) * RV.LOT]]
        out[rule] = [RV.loss(CH.answer(way, I, P, X, y[rows], rows, at, s, k), yq), int(n)]
    return out


def judge(lock, out, data, a, b, *nets):
    """Groups a to b of ``data``; every network acts freely, with crossed replies, and with fixed numbers of telling lots"""
    D, N, CH, K = load([data]), {f: restore(f) for f in nets}, _changes(), json.load(open(lock))
    CH.ROOM = ROOM                                                                           # one cache
    rules = list(dict.fromkeys([*K["plan"].values(), "maps 6", "renamings 6", "maps and exchanges 6"]))
    with open(out, "a") as h:
        for g in range(int(a), int(b)):
            ROOM._CACHE.clear()
            G = RW.group(("test", int(D["number"][g])), E.HELD_FAM)
            X = RV.inputs(G["seed"], G["d"], RV.DONOR + 2048)
            law = ROOM.fit(X[:RV.DONOR], G["donor_y"], G["k"], trees=100)
            assert np.allclose(law(X[G["rows"][:4]]), D["p"][g][:4, :G["k"]].numpy(), atol=1e-5) and (G["y"] == D["y"][g].numpy()).all()
            for j, kind in enumerate(KINDS):
                y = D["y"][g, j]
                r = dict(group=g, k=int(D["k"][g]), kind=kind, rivals=rivals(CH, law, D, g, y, y[RV.FIRST + 2 * W:].numpy().astype(int), rules), nets={})
                for f, (M, dumb) in N.items():
                    r["nets"][os.path.basename(f)[:-3]] = {"free": act(M, dumb, D, g, j), "crossed": act(M, dumb, D, g, j, KINDS.index(HEARS[kind])), **{str(n): act(M, dumb, D, g, j, fixed=n) for n in (0, 1, 2, 4, 6)}}
                h.write(json.dumps(r) + "\n")
            h.flush()


def read(lock, *files):
    """By the rules of the second part and its addendum. Groups as units, seeds averaged; with more than one seed also t over seeds"""
    K, R = json.load(open(lock)), [json.loads(l) for f in files for l in open(f)]
    G, seeds = sorted({r["group"] for r in R}), sorted({n.rsplit("_", 1)[1] for r in R for n in r["nets"]})
    V = {}
    for r in R:
        at = (G.index(r["group"]), KINDS.index(r["kind"]))
        for a, (l, n) in r["rivals"].items():
            V.setdefault(a, np.full((len(G), len(KINDS), 1), np.nan))[at] = l + RV.PRICE * n
        for net, P in r["nets"].items():
            way, s = net.rsplit("_", 1)[0].split("_")[-1], seeds.index(net.rsplit("_", 1)[1])
            for p, (l, n, m) in P.items():
                V.setdefault(f"{way} {p}", np.full((len(G), len(KINDS), len(seeds)), np.nan))[(*at, s)] = l + RV.PRICE * (n + m)
                V.setdefault(f"lots {way} {p}", np.full((len(G), len(KINDS), len(seeds)), np.nan))[(*at, s)] = n + 100 * m
    assert all(np.isfinite(v).all() for v in V.values())
    c = lambda a, b, q: RV.interval(np.mean([(V[b] - V[a]).mean(2)[:, KINDS.index(i)] for i in q], 0))
    cheap, mix = K["cheap"], K["plan"]["maps and exchanges"]
    show = [a for a in V if not a.startswith("lots")]
    old, new = ("holds", "reversed", "other"), RW.NOVEL
    o = {"groups": len(G), "seeds": len(seeds), "cheap": cheap, "loss with price": {a: {q: round(float(V[a][:, i].mean()), 3) for i, q in enumerate(KINDS)} for a in sorted(show, key=lambda a: V[a].mean())},
         "telling lots bought": {a: {q: round(float((V[f"lots {a}"][:, i] % 100).mean()), 2) for i, q in enumerate(KINDS)} for a in ("full free", "full crossed", "deaf free")}, "placebo lots bought": round(float((V["lots full free"] // 100).mean()), 3)}
    for b in (cheap, K["plan"]["local gate"], mix, "deaf free", "full crossed", K["plan"]["discard"]):
        o[f"full over {b}"] = {"holds, reversed, other": c("full free", b, old), "merged and column swapped": c("full free", b, new), **{q: c("full free", b, (q,)) for q in KINDS}}
    o["full over deaf, six lots each"] = {q: c("full 6", "deaf 6", (q,)) for q in KINDS}
    a, b = np.mean([V["full free"][:, KINDS.index(q)].mean() for q in old]), np.mean([V[cheap][:, KINDS.index(q)].mean() for q in old])
    f = o[f"full over {cheap}"]
    o["rules"] = {"1, as registered: a tenth below cheap on holds, reversed, other; lower bound above zero; better on reversed; at most 2% worse on holds; gain gone when crossed":
                  bool(1 - a / b >= .1 and f["holds, reversed, other"][1] > 0 and f["reversed"][1] > 0 and V["full free"][:, 0].mean() <= 1.02 * V[cheap][:, 0].mean() and c("full crossed", cheap, old)[1] <= 0),
                  "2, as registered: merged and swapped together over cheap and over the mixture": bool(f["merged and column swapped"][1] > 0 and o[f"full over {mix}"]["merged and column swapped"][1] > 0),
                  "credit for revising inputs (F95): column swapped alone over cheap, deaf and learning anew": bool(all(o[f"full over {b}"]["column swapped"][1] > 0 for b in (cheap, "deaf free", K["plan"]["discard"])))}
    return o


if __name__ == "__main__":
    pins.preflight()
    torch.set_num_threads(1)
    a = sys.argv[2:]
    {"make": lambda: make(*a), "train": lambda: train(*a[:4], a[4:]), "judge": lambda: judge(*a), "read": lambda: print(json.dumps(read(*a), indent=1))}[sys.argv[1]]()
