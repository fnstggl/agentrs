"""The learned revisor (results/swm3/v3cpu/DESIGN_REVISE.md, second part):
  reviser.py make practice|test START STOP OUT.npz     groups with seven kinds of change, donor's forecasts included
  reviser.py train OUT.pt SEED STEPS full|deaf DATA.npz ...
  reviser.py judge LOCK.json OUT.json DATA.npz FULL.pt[,..] DEAF.pt[,..]     test groups with seven kinds, beside the locked cheap control and the exact mixture"""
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


def rivals(D, g, kind, y, plans=(0, 1, 2, 4, 6)):
    """Cheap controls and the exact mixture on the same rows and donor's forecasts (``use`` of the screen)"""
    k, x = int(D["k"][g]), D["x"][g].numpy()
    d = int((np.abs(x).sum(0) > 0).sum())
    x, P, s, y = x[:, :d] / (10 / d) ** .5, D["p"][g][:, :k].numpy().astype(float), D["s"][g].numpy(), y.numpy().astype(int)
    out, ins, outs, at, yq = {}, np.arange(RV.FIRST, RV.FIRST + W), np.arange(RV.FIRST + W, RV.FIRST + 2 * W), np.arange(RV.FIRST + 2 * W, len(x)), D["y"][g, kind].numpy()[RV.FIRST + 2 * W:].astype(int)
    H = type("H", (), {})()
    H.X, H.k, H.P, H.pub, H.far = x, k, P, dict(first=np.arange(RV.FIRST), lots=np.stack([ins, outs])), 1
    told = np.log(P[outs[:RV.LOT], y[outs[:RV.LOT]]]).mean() > -np.log(k)
    for way in ("discard", "gate", "local gate", "stack", "mixture"):
        for n in plans:
            rows = np.r_[np.arange(RV.FIRST), outs[:n * RV.LOT]]
            out[f"{ROOM.WAYS[way]} {n}"] = [RV.loss(ROOM.use(way, H, at, y[rows], rows, rows >= RV.FIRST + W), yq), n]
        out[f"{ROOM.WAYS[way]} as the first lot says"] = out[f"{ROOM.WAYS[way]} {1 if told else 4}"]
    return out


def judge(lock, out, data, full, deaf):
    D, nets = load([data]), {f: restore(f) for f in full.split(",") + deaf.split(",")}
    hears = {"holds": "reversed", "reversed": "other", "renamed": "holds", "other": "holds", "shifted": "reversed", "merged": "other", "column swapped": "holds"}
    R = []
    for g in range(len(D["k"])):
        ROOM._CACHE.clear()
        for j, kind in enumerate(KINDS):
            x = KINDS.index(hears[kind])
            r = dict(group=int(D["number"][g]), k=int(D["k"][g]), kind=kind, rivals=rivals(D, g, j, D["y"][g, j]), nets={}, crossed_diagnostic=rivals(D, g, j, torch.cat([D["y"][g, j][:RV.FIRST], D["y"][g, x][RV.FIRST:]]), (1, 4)) if g % 2 == 0 else None)
            for f, (M, dumb) in nets.items():
                r["nets"][os.path.basename(f)] = {"free": act(M, dumb, D, g, j), "crossed": act(M, dumb, D, g, j, x), **{str(n): act(M, dumb, D, g, j, fixed=n) for n in (0, 1, 2, 4, 6)}}
            R.append(r)
        with open(out, "w") as h:
            json.dump({"lock": json.load(open(lock)), "rows": R}, h)


if __name__ == "__main__":
    pins.preflight()
    torch.set_num_threads(1)
    a = sys.argv[2:]
    {"make": lambda: make(*a), "train": lambda: train(*a[:4], a[4:]), "judge": lambda: judge(*a)}[sys.argv[1]]()
