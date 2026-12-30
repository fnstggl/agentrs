"""Round 56, practice: my own copy of the CPU worker's world of formulas (v3cpu/formulas.py, public list of Udrescu and Tegmark 2020), VOLUME I ONLY; volumes II and III are closed until a frozen learner is registered.
A problem: the inputs of one formula, uniform 1 to 5, in units of their own, among 2 to 5 columns that do not matter; the value cut into 2 to 5 classes by rank with noise 0, .1 or .3, names shuffled. Class sizes are drawn for every
problem (none under a twelfth) and told to nobody (F147); ``cuts=even``: equally large and known to be.
    physics.py work OUT [labels=32,64,128,256 millions=1,10 formulas=all key=1]      is search short of work, or are labels short?"""
import math
import os
import sys
import time

import numpy as np
import torch

import evidence
from swm2.v3gpu import contract, formulae as FM, records as RD

s, c, e, q = torch.sin, torch.cos, torch.exp, torch.sqrt
F = {
    "I.6.2": (2, lambda a, b: e(-(b / a) ** 2 / 2) / a), "I.6.2b": (3, lambda a, b, d: e(-((b - d) / a) ** 2 / 2) / a), "I.8.14": (4, lambda a, b, x, y: q((b - a) ** 2 + (y - x) ** 2)),
    "I.9.18": (9, lambda g, m, n, a, b, u, v, x, y: g * m * n / ((b - a) ** 2 + (v - u) ** 2 + (y - x) ** 2 + 1e-2)), "I.10.7": (3, lambda m, v, w: m / q(1 - (v / (w + 5)) ** 2)),
    "I.11.19": (6, lambda a, b, u, v, x, y: a * b + u * v + x * y), "I.12.1": (2, lambda a, b: a * b), "I.12.2": (4, lambda a, b, d, r: a * b / (d * r ** 2)), "I.12.4": (3, lambda a, d, r: a / (d * r ** 2)),
    "I.12.11": (5, lambda a, E, B, v, t: a * (E + B * v * s(t))), "I.13.4": (4, lambda m, u, v, w: m * (u ** 2 + v ** 2 + w ** 2)), "I.13.12": (5, lambda g, m, n, r, t: g * m * n * (1 / r - 1 / t)), "I.14.3": (3, lambda m, g, z: m * g * z),
    "I.14.4": (2, lambda k, x: k * x ** 2), "I.15.3x": (4, lambda x, u, w, t: (x - u * t) / q(1 - (u / (w + 5)) ** 2)), "I.15.3t": (4, lambda x, w, u, t: (t - u * x / (w + 5) ** 2) / q(1 - (u / (w + 5)) ** 2)),
    "I.15.1": (3, lambda m, v, w: m * v / q(1 - (v / (w + 5)) ** 2)), "I.16.6": (3, lambda w, u, v: (u + v) / (1 + u * v / w ** 2)), "I.18.4": (4, lambda m, n, r, t: (m * r + n * t) / (m + n)), "I.18.12": (3, lambda r, f, t: r * f * s(t)),
    "I.18.14": (4, lambda m, r, v, t: m * r * v * s(t)), "I.24.6": (4, lambda m, w, u, x: m * (w ** 2 + u ** 2) * x ** 2), "I.25.13": (2, lambda a, b: a / b), "I.26.2": (2, lambda n, t: torch.asin(n / 5 * s(t))),
    "I.27.6": (3, lambda a, b, n: 1 / (1 / a + n / b)), "I.29.16": (4, lambda x, y, a, b: q((x ** 2 + y ** 2 - 2 * x * y * c(a - b)).clamp(min=0))), "I.30.3": (3, lambda i, n, t: i * s(n * t / 2) ** 2 / (s(t / 2) ** 2 + 1e-3)),
    "I.32.5": (4, lambda a, b, d, w: a ** 2 * b ** 2 / (d * w ** 3)), "I.32.17": (6, lambda d, w, E, r, o, u: d * w * E ** 2 * r ** 2 * o ** 4 / ((o ** 2 - (u + 5) ** 2) ** 2 + 1e-3)), "I.34.8": (4, lambda a, v, B, p: a * v * B / p),
    "I.34.10": (3, lambda w, v, o: o / (1 - v / (w + 5))), "I.34.14": (3, lambda w, v, o: o * (1 + v / (w + 5)) / q(1 - (v / (w + 5)) ** 2)), "I.37.4": (3, lambda a, b, d: a + b + 2 * q(a * b) * c(d)), "I.38.12": (4, lambda d, h, m, a: d * h ** 2 / (m * a ** 2)),
    "I.39.11": (3, lambda g, p, V: p * V / g), "I.39.22": (4, lambda n, T, V, k: n * k * T / V), "I.40.1": (6, lambda n, m, x, T, g, k: n * e(-m * g * x / (k * T))), "I.41.16": (5, lambda o, T, h, k, w: h * o ** 3 / (w ** 2 * (e(h * o / (k * T)) - 1))),
    "I.44.4": (5, lambda n, k, T, a, b: n * k * T * torch.log(b / a)), "I.47.23": (3, lambda g, p, r: q(g * p / r)), "I.50.26": (4, lambda x, o, t, a: x * (c(o * t) + a * c(o * t) ** 2)),
}
NAMES = sorted(F)
# the judge's shortest writing of every law in the language, up to a function that keeps or turns the ranks; it is used to tell "not found" from "not decided by the labels", never shown to a learner
TRUE = {
    "I.6.2": "a b: log(a) + sq(b / a) * .5", "I.6.2b": "a b d: log(a) + sq((b - d) / a) * .5", "I.8.14": "a b x y: sq(b - a) + sq(y - x)", "I.9.18": "g m n a b u v x y: g * m * n / (sq(b - a) + sq(v - u) + sq(y - x))", "I.10.7": "m v w: m / root(1 - sq(v / (w + 5)))",
    "I.11.19": "a b u v x y: a * b + u * v + x * y", "I.12.1": "a b: a * b", "I.12.2": "a b d r: a * b / (d * sq(r))", "I.12.4": "a d r: a / (d * sq(r))", "I.12.11": "a E B v t: a * (E + B * v * sin(t))", "I.13.4": "m u v w: m * (sq(u) + sq(v) + sq(w))",
    "I.13.12": "g m n r t: g * m * n * (inv(r) - inv(t))", "I.14.3": "m g z: m * g * z", "I.14.4": "k x: k * sq(x)", "I.15.3x": "x u w t: (x - u * t) / root(1 - sq(u / (w + 5)))", "I.15.3t": "x w u t: (t - u * x / sq(w + 5)) / root(1 - sq(u / (w + 5)))",
    "I.15.1": "m v w: m * v / root(1 - sq(v / (w + 5)))", "I.16.6": "w u v: (u + v) / (1 + u * v / sq(w))", "I.18.4": "m n r t: (m * r + n * t) / (m + n)", "I.18.12": "r f t: r * f * sin(t)", "I.18.14": "m r v t: m * r * v * sin(t)",
    "I.24.6": "m w u x: m * (sq(w) + sq(u)) * sq(x)", "I.25.13": "a b: a / b", "I.26.2": "n t: n * sin(t)", "I.27.6": "a b n: inv(a) + n / b", "I.29.16": "x y a b: sq(x) + sq(y) - 2 * x * y * cos(a - b)", "I.30.3": "i n t: i * sq(sin(n * t * .5) / sin(t * .5))",
    "I.32.5": "a b d w: sq(a * b) / (d * w * sq(w))", "I.32.17": "d w E r o u: d * w * sq(E * r * sq(o) / (sq(o) - sq(u + 5)))", "I.34.8": "a v B p: a * v * B / p", "I.34.10": "w v o: o / (1 - v / (w + 5))", "I.34.14": "w v o: o * (1 + v / (w + 5)) / root(1 - sq(v / (w + 5)))",
    "I.37.4": "a b d: a + b + 2 * root(a * b) * cos(d)", "I.38.12": "d h m a: d * sq(h / a) / m", "I.39.11": "g p V: p * V / g", "I.39.22": "n T V k: n * k * T / V", "I.40.1": "n m x T g k: log(n) - m * g * x / (k * T)",
    "I.41.16": "o T h k w: h * o * sq(o / w) / (exp(h * o / (k * T)) - 1)", "I.44.4": "n k T a b: n * k * T * log(b / a)", "I.47.23": "g p r: g * p / r", "I.50.26": "x o t a: x * (cos(o * t) + a * sq(cos(o * t)))",
}


def written(name, at, L=23):
    """The law as a program over the problem's columns"""
    import ast
    names, body = TRUE[name].split(":")
    names, out = names.split(), []
    one_ = dict(neg="neg", inv="inv", sq="square", root="root", exp="exp", log="log", sin="sin", cos="cos")

    def walk(t):
        if isinstance(t, ast.Name):
            out.append(FM.X0 + int(at[names.index(t.id)]))
        elif isinstance(t, ast.Constant):
            out.append(FM.C0 + FM.CONST.index(float(t.value)))
        elif isinstance(t, ast.Call):
            walk(t.args[0]), out.append(FM.U0 + FM.UNARY.index(one_[t.func.id]))
        else:
            walk(t.left), walk(t.right), out.append(FM.B0 + {ast.Add: 0, ast.Sub: 1, ast.Mult: 2, ast.Div: 3}[type(t.op)])
    walk(ast.parse(body.strip(), mode="eval").body)
    return out + [0] * (max(L, len(out)) - len(out))
ROWS, ASKED = 512, 1024


RANGES = torch.tensor([[a, b] for a in (1., 1.75, 2.5) for b in (3.5, 4.25, 5.)])


def offered(X):
    """Every column (given between 1 and 5 by its smallest and largest value) in each of nine ranges it may have had: [n, C] -> [n, 9 C]; the evidence of the labels chooses"""
    lo, hi = RANGES.to(X.device).unbind(1)
    return (lo + (hi - lo) * ((X[..., None] - 1) / 4)).flatten(-2)


def problem(name, key, cuts="varied", ranges="same"):
    """-> dict of the learner's view (inputs brought back to 1..5 by the smallest and largest value of all rows, no labels used) and of the judge's (value, true columns)"""
    g = torch.Generator("cuda").manual_seed(56000 + 1000 * key + NAMES.index(name))
    m, f = F[name]
    rand = lambda *n: torch.rand(*n, device="cuda", generator=g, dtype=torch.float64)
    d = m + 2 + int(rand(1) * 4)
    X, at = rand(ROWS + ASKED + 4096, d), rand(d).argsort()[:m]
    lo, hi = (1 + 1.5 * rand(d), 3.5 + 1.5 * rand(d)) if ranges == "moved" else (1., 5.)     # "moved": every input of every problem on a range of its own, told to nobody
    X = lo + (hi - lo) * X
    v = f(*X[:, at].T)
    last = v[ROWS + ASKED:].sort().values.contiguous()
    t = torch.special.ndtri(((torch.searchsorted(last, v.contiguous()) + .5) / (len(last) + 1)).clamp(1e-4, 1 - 1e-4))
    noise, k = [0., .1, .3][int(rand(1) * 3)], 2 + int(rand(1) * 4)
    z = t + noise * torch.randn(len(t), device="cuda", generator=g, dtype=torch.float64)
    share = torch.full((k,), 1 / k, device="cuda", dtype=torch.float64)
    if cuts == "varied":
        size = torch._standard_gamma(torch.full((k,), 1.5, dtype=torch.float64, device="cuda"), generator=g)
        share = 1 / 12 + (1 - k / 12) * size / size.sum()
    y = rand(k).argsort()[torch.searchsorted(torch.quantile(z[ROWS + ASKED:], share.cumsum(0)[:-1]), z)]
    X = X[:ROWS + ASKED]
    lo, hi = X.amin(0), X.amax(0)                                                            # units and zeros of the columns are undone by the common range
    X = torch.nn.functional.pad(1 + 4 * (X - lo) / (hi - lo), (0, FM.MOST - d), value=1.).float()
    if ranges == "moved":
        X, d = offered(X), 9 * d
    return dict(name=name, key=key, ranges=ranges, X=X[:ROWS], y=y[:ROWS], Z=X[ROWS:], yq=y[ROWS:ROWS + ASKED], k=k, d=d, noise=noise, value=v[:ROWS + ASKED].float(), t=t[:ROWS + ASKED].float(), at=at.cpu(), cuts=cuts)


def lost(P, yq):
    return -P.gather(-1, yq[..., None])[..., 0].clamp(min=1e-4).log().mean(-1)


def told(p, n):
    """The ceiling: the true value given, the law of reading as for every program"""
    if p["cuts"] == "varied":
        return float(lost(FM.whole(p["t"][None, :n], p["y"][:n], p["k"], p["t"][None, ROWS:])[1][0], p["yq"]))
    v = p["value"][None]
    ref = v[:, ROWS:]
    _, w = FM.heard(FM.scores(v[:, :n], ref), p["y"][None, :n], p["k"])
    return float(lost(FM.foretold(FM.scores(ref, ref), w, p["k"])[0], p["yq"]))


def truth_scores(p, n, per):
    """What the law itself would have scored as a program, among n labels -> score, symbols, its rank correlation with the value"""
    if p["ranges"] == "moved":                                                               # the law in the common range is only near the truth there
        return -1e9, 0, 0.
    w = torch.tensor([written(p["name"], p["at"])], device="cuda")
    v, fine = FM.run(w, torch.cat([p["X"][:n], p["Z"]])[None], torch.zeros(1, dtype=torch.long, device="cuda"))
    e = FM.Reading(p["y"][None, :n], p["k"])(v[None, :, :n])[0, 0] if p["cuts"] == "varied" else FM.heard(FM.scores(v[:, :n]), p["y"][None, :n], p["k"])[0]
    return float(e + FM.price(w, torch.tensor([p["d"]], device="cuda"), per)) if bool(fine) else -1e9, int((w > 0).sum()), float(alike(v[:, n:], p["value"][ROWS:])[0])


def alike(values, truth):
    """Largest rank correlation (either way) of found values [n, m] with the true one"""
    r = lambda v: (lambda o: (o - o.mean(-1, keepdim=True)) / o.std(-1, keepdim=True))(v.argsort(-1).argsort(-1).float())
    return (r(values) * r(truth[None])).mean(-1).abs()


@torch.no_grad()
def work(names, key, labels, millions, say, part=4, cuts="varied", ranges="same", **kw):
    P, out = [problem(n, key, cuts, ranges) for n in names], {}
    by = {}
    for p in P:
        by.setdefault(p["k"], []).append(p)
    for n in labels:
        for k, ps in sorted(by.items()):
            for i in range(0, len(ps), part):
                some, t0, done = ps[i:i + part], time.time(), 0
                S = FM.Search(torch.stack([p["X"][:n] for p in some]), torch.stack([p["y"][:n] for p in some]), k, torch.tensor([p["d"] for p in some], device="cuda"), 7 * key + n, probe=torch.stack([p["X"][-64:] for p in some]), equal=cuts == "even", **kw)
                Z = torch.stack([p["Z"] for p in some])
                true = [truth_scores(p, n, S.per) for p in some]
                for m in millions:
                    S.go(max(0, int((m * 1e6 - S.worked) / (S.I * S.K))))
                    A, v, prog, l = S.answer(Z, others=torch.stack([p["X"][n:] for p in some]))
                    for b, p in enumerate(some):
                        a = alike(v[b], p["value"][ROWS:])
                        out[p["name"], n, m] = dict(loss=float(lost(A[b], p["yq"])), one=float(lost(S.single[b], p["yq"])), told=told(p, n), alike=float(a[0]), found=float((l[b].exp() * (a > .99)).sum()), k=k, noise=p["noise"], d=p["d"], score=float(S.found(1)[1][b, 0]), true=true[b][0], symbols=true[b][1], program=FM.text(prog[b, 0].tolist()), seconds=time.time() - t0)
                        say(f"{n:4d} labels {m:5g} M  {p['name']:8s} k {k} noise {p['noise']} {true[b][1]:2d} symbols, missed {true[b][0] - out[p['name'], n, m]['score']:6.1f}  loss {out[p['name'], n, m]['loss']:.3f} told {out[p['name'], n, m]['told']:.3f} found {out[p['name'], n, m]['found']:.2f} alike {float(a[0]):.3f}  {out[p['name'], n, m]['program'][:90]}  {time.time() - t0:.0f} s")
    return out


def together(tables):
    """One habit per problem of a batch -> a prior for Search"""
    T = torch.stack([h.table() for h in tables])                                             # [B, places, kinds]

    def prior(p, columns, which):
        seat, kind, used = FM.seats(p)
        l = T.flatten(1)[which[:, None], seat * FM.KINDS + kind]
        choice = torch.where(kind == FM.KINDS - 2, (columns[:, None] - used).clamp(min=1).float().log(), torch.where(kind == FM.KINDS - 1, used.clamp(min=1).float().log(), 0.))
        return ((l - choice) * (p > 0)).sum(1)
    return prior


@torch.no_grad()
def habit(names, key, labels, million, say, part=8, strength=20., **kw):
    """Is it the prior? The same search under the plain prior; the habit without experience; the habit learned from the true laws of the OTHER formulas (privileged: an upper mark for learning from solved ones); from the laws of the others with every symbol exchanged for another of its class"""
    P, out, by = [problem(n, key) for n in names], {}, {}
    every = {n: torch.tensor([written(n, list(range(F[n][0])))], device="cuda") for n in NAMES}
    g = torch.Generator("cuda").manual_seed(5)
    swap = torch.arange(FM.WORDS, device="cuda")
    for lo, hi in ((FM.U0, FM.B0), (FM.B0, FM.C0), (FM.C0, FM.X0)):
        swap[lo:hi] = lo + torch.randperm(hi - lo, device="cuda", generator=g)
    for p in P:
        by.setdefault(p["k"], []).append(p)
    for n in labels:
        for k, ps in sorted(by.items()):
            for i in range(0, len(ps), part):
                some, t0 = ps[i:i + part], time.time()
                H = {a: [FM.Habit(strength) for _ in some] for a in ("no experience", "true laws of the others", "their symbols exchanged")}
                for b, p in enumerate(some):
                    for o in NAMES:
                        if o != p["name"]:
                            H["true laws of the others"][b].learn(every[o], torch.ones(1, device="cuda")), H["their symbols exchanged"][b].learn(swap[every[o]], torch.ones(1, device="cuda"))
                for arm in ("plain", *H):
                    S = FM.Search(torch.stack([p["X"][:n] for p in some]), torch.stack([p["y"][:n] for p in some]), k, torch.tensor([p["d"] for p in some], device="cuda"), 7 * key + n, probe=torch.stack([p["X"][-64:] for p in some]), prior=None if arm == "plain" else together(H[arm]), **kw)
                    S.go(int(million * 1e6 / (S.I * S.K)))
                    A, v, prog, l = S.answer(torch.stack([p["Z"] for p in some]), others=torch.stack([p["X"][n:] for p in some]))
                    for b, p in enumerate(some):
                        a = alike(v[b], p["value"][ROWS:])
                        out[p["name"], n, arm] = dict(loss=float(lost(A[b], p["yq"])), one=float(lost(S.single[b], p["yq"])), told=told(p, n), found=float((l[b].exp() * (a > .99)).sum()), alike=float(a[0]), k=k, program=FM.text(prog[b, 0].tolist()))
                say(f"  {n} labels, {[p['name'] for p in some]} {time.time() - t0:.0f} s")
    return out


@torch.no_grad()
def buy(names, key, say, part=12, first=32, lot=8, last=64, million=1., marks=(32, 48, 64), arms=("chance", "disagreement"), **kw):
    """Rows of an open pool (their inputs known) are paid for one after another. ``chance``: any row; ``disagreement``: where the programs held now, weighed by their evidence, say different things with confidence (information of the
    label about the program), weighed again after every label; a new search after every ``lot``. Same first rows, same work, same reading"""
    P, out, by = [problem(n, key) for n in names], {}, {}
    for p in P:
        by.setdefault(p["k"], []).append(p)
    for k, ps in sorted(by.items()):
        for i in range(0, len(ps), part):
            some, t0 = ps[i:i + part], time.time()
            B, b = len(some), torch.arange(len(some), device="cuda")
            X, Y, Z = torch.stack([p["X"] for p in some]), torch.stack([p["y"] for p in some]), torch.stack([p["Z"] for p in some])
            for arm in arms:
                j, g = torch.arange(first, device="cuda").expand(B, -1), torch.Generator("cuda").manual_seed(11)
                at = lambda T: T[b[:, None], j]
                S = FM.Search(at(X), at(Y), k, torch.tensor([p["d"] for p in some], device="cuda"), 7 * key, probe=X[:, -64:], **kw)
                S.go(int(million * 1e6 / (S.I * S.K)))
                deaf = arm == "disagreement of the deaf"                                     # its programs come from a search that heard the same labels in another order; the reading that is judged hears the true ones
                mixed = lambda y, g=torch.Generator("cuda").manual_seed(12): y.gather(1, torch.rand(y.shape, device="cuda", generator=g).argsort(1))
                if deaf:
                    D, y_deaf = FM.Search(at(X), mixed(at(Y)), k, S.columns, 7 * key, probe=X[:, -64:], **kw), None
                    D.go(int(million * 1e6 / (S.I * S.K)))
                while True:
                    n = j.shape[1]
                    if n in marks:
                        A, v, prog, l = S.answer(Z, others=X)
                        for q, p in enumerate(some):
                            a = alike(v[q], p["value"][ROWS:])
                            out[p["name"], n, arm] = dict(loss=float(lost(A[q], p["yq"])), one=float(lost(S.single[q], p["yq"])), found=float((l[q].exp() * (a > .99)).sum()), alike=float(a[0]), program=FM.text(prog[q, 0].tolist()), rows=j[q].tolist())
                    if n >= last:
                        break
                    taken = torch.zeros(B, ROWS, dtype=torch.bool, device="cuda").scatter(1, j, True)
                    if arm == "chance":
                        new = torch.rand(B, ROWS, device="cuda", generator=g).masked_fill(taken, -1).topk(lot, 1).indices
                    else:
                        T, w = (D if deaf else S).answer(X, others=X, apart=True)            # [B, programs, ROWS, k]
                        new, heard_ = [], Y.gather(1, torch.rand(B, ROWS, device="cuda", generator=g).argsort(1)) if deaf else Y
                        for _ in range(lot):
                            m = torch.einsum("bn,bnmk->bmk", w.exp(), T)
                            told_ = -(m * m.log()).sum(2) + torch.einsum("bn,bnm->bm", w.exp(), (T * T.log()).sum(3))
                            r = told_.masked_fill(taken, -1).argmax(1)
                            taken[b, r] = True
                            new.append(r)
                            w = torch.log_softmax(w + T[b, :, r].gather(2, heard_[b, r][:, None, None].expand(-1, T.shape[1], 1))[..., 0].log(), 1)
                        new = torch.stack(new, 1)
                    j = torch.cat([j, new], 1)
                    S.more(at(X), at(Y))
                    S.go(int(million * 1e6 / (S.I * S.K)))
                    if deaf:
                        D.more(at(X), mixed(at(Y))), D.go(int(million * 1e6 / (S.I * S.K)))
            say(f"  k {k}", {(p["name"]): [round(out[p["name"], last, a]["loss"], 3) for a in arms] for p in some}, f"{time.time() - t0:.0f} s, {S.worked / 1e6:.1f} M programs an arm")
    return out


if __name__ == "__main__":
    contract.check()
    what, dest, *a = sys.argv[1:]
    kw, say, t0 = dict(z.split("=", 1) for z in a), (lambda *z: print(*z, flush=True)), time.time()
    torch.set_grad_enabled(False)
    say("card", RD.cap(float(kw.get("gb", 6))), "GB, class sizes", kw.get("cuts", "varied"))
    names = NAMES if kw.get("formulas", "all") == "all" else NAMES[::int(kw["formulas"][5:])] if kw["formulas"].startswith("every") else kw["formulas"].split(",")
    if what == "check":                                                                      # every law is in the language and keeps the ranks
        for z in names:
            p = problem(z, 1)
            say(z, truth_scores(p, 64, 1.), "told", round(told(p, 64), 3))
    if what == "work":
        labels, millions = [int(z) for z in kw.get("labels", "32,64,128,256").split(",")], [float(z) for z in kw.get("millions", "1,10").split(",")]
        R = work(names, int(kw.get("key", 1)), labels, millions, say, part=int(kw.get("part", 4)), cuts=kw.get("cuts", "varied"), ranges=kw.get("ranges", "same"), islands=int(kw.get("islands", 16)), wide=int(kw.get("wide", 512)), per=float(kw.get("per", 1)))
        torch.save(R, dest)
        for n in labels:
            for m in millions:
                v = [R[z, n, m] for z in names]
                say(f"{n} labels, {m:g} M programs: loss {np.mean([z['loss'] for z in v]):.3f}  told the value {np.mean([z['told'] for z in v]):.3f}  belief in the true computation {np.mean([z['found'] for z in v]):.3f}  the law scores higher than anything found in {np.mean([z['true'] > z['score'] + .5 for z in v]):.3f}, found or beaten by an equal {np.mean([z['alike'] > .99 for z in v]):.3f}")
            if len(millions) > 1:
                say("   most work over least:", evidence.pair(torch.tensor([R[z, n, millions[0]]["loss"] for z in names]), torch.tensor([R[z, n, millions[-1]]["loss"] for z in names]), len(names)))
    if what == "buy":
        arms = ("chance", "disagreement", "disagreement of the deaf")[:int(kw.get("arms", 2))]
        R = buy(names, int(kw.get("key", 1)), say, part=int(kw.get("part", 12)), million=float(kw.get("million", 1)), arms=arms, islands=int(kw.get("islands", 16)), wide=int(kw.get("wide", 1024)))
        torch.save(R, dest)
        for n in (32, 48, 64):
            v = {a: torch.tensor([R[z, n, a]["loss"] for z in names]) for a in arms}
            say(f"{n} labels:", {a: (round(float(v[a].mean()), 3), "belief in the true computation", round(float(np.mean([R[z, n, a]["found"] for z in names])), 3)) for a in arms})
            for a in arms[:1] + arms[2:]:
                say(f"    disagreement better than {a}:", evidence.pair(v[a], v["disagreement"], len(names)))
    if what == "habit":
        labels = [int(z) for z in kw.get("labels", "64").split(",")]
        R = habit(names, int(kw.get("key", 1)), labels, float(kw.get("million", 3)), say, part=int(kw.get("part", 12)), strength=float(kw.get("strength", 20)), islands=int(kw.get("islands", 16)), wide=int(kw.get("wide", 1024)))
        torch.save(R, dest)
        arms = ("plain", "no experience", "true laws of the others", "their symbols exchanged")
        for n in labels:
            for m in arms:
                v = [R[z, n, m] for z in names]
                say(f"{n} labels, {m:26s} loss {np.mean([z['loss'] for z in v]):.3f}  told the value {np.mean([z['told'] for z in v]):.3f}  belief in the true computation {np.mean([z['found'] for z in v]):.3f}")
            for a, b in ((0, 1), (1, 2), (3, 2), (0, 2)):
                say(f"   '{arms[b]}' better than '{arms[a]}':", evidence.pair(torch.tensor([R[z, n, arms[a]]["loss"] for z in names]), torch.tensor([R[z, n, arms[b]]["loss"] for z in names]), len(names)))
    say("done", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")
