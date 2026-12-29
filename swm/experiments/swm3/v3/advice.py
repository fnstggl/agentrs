"""Round 30, the decision. python advice.py NAME ADVISED TWIN RIVALS exam=8 [fit=8 batches=8 B=64 gb=4]
ADVISED: the core that saw its tools in practice; TWIN: the same practice without them (records of advised.py; both runs must agree in everything else); RIVALS: record of rivals.py on the same problems. All read all rows at once.
What the core has to beat are ordinary ways to combine the same four learners (twin, library's mixture, its best graph, raw solver), fitted on practice problems of their own (half kinds, half programs), for every number of rows apart:
  one weight           probabilities of twin and library mixed (as shelf.py)
  fixed pool           log probabilities of all four added with fixed factors (an audit found that this alone beats the one weight)
  pool by scores       the factors move with how well each learner forecast the rows that were bought: trust per problem, without a core (R000048's kind of question: is it more than calibration?)
fitted on the first half of the practice problems; the best of the three on the other half is "the strongest combination" for that number of rows. "small": the same with a library of 16 graphs and 2 starts for both sides.
Controls of the core: "foreign" all advice of another problem; "blame" the tools' answers are right, their errors and scores are those of another problem.
Decision on the four new mechanisms at 32 AND 128 rows, t over 16 blocks: more than an ordinary combination = ahead of the strongest combination AND harmed by foreign blame; absolute gain = ahead of the ordinary blend of rivals.py AND of
the strongest pool of the three ordinary learners without any reader."""
import math
import sys
import time

import torch

from swm2.v3gpu import contract, programs as PR, records as RD, solve as SO, teach as T, worlds as W
from advised import Advised, Tools, read
from evidence import donors, pair
from read import Library

ROWS, GRID = (8, 32, 128), (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 1.0)


def forecast(net, env, key, n):
    """Mean log probability of the last three quarters of the rows, forecast by the reader from the first quarter (all from half at 8 rows): its score, comparable to a leave-one-out score but earlier"""
    a = max(2, n // 4) if n > 8 else 4
    X, y, _ = env.rows(torch.full((env.B,), n, device=env.dev))

    class Few:                                                                               # only the first rows are there
        B, dev, k, classes = env.B, env.dev, env.k, env.classes

        def rows(self, m):
            return X[:, :a], y[:, :a], torch.ones(env.B, a, dtype=torch.bool, device=env.dev)
    return read(net, Few(), key, [a], X[:, a:], None)[-1].gather(2, y[:, a:, None])[..., 0].mean(1)


def pooled(A, S, x, classes):
    """A [P, q, L, C] log probabilities, S [P, L] scores, x [2, L] -> log probabilities [P, q, C]"""
    f = x[0] + x[1] * S
    return torch.log_softmax((A.clamp(min=-9) * f[:, None, :, None]).sum(2).masked_fill(~classes[:, None], -1e9), -1)


def fitted(A, S, y, classes, scores):
    """Factors by maximum likelihood (LBFGS), started at the average"""
    x = torch.zeros(2, A.shape[2], device=A.device)
    x[0] = 1 / A.shape[2]
    x.requires_grad_()
    m = torch.tensor([[1.0], [float(scores)]], device=A.device)
    o = torch.optim.LBFGS([x], max_iter=200, line_search_fn="strong_wolfe")

    def go():
        o.zero_grad()
        l = -pooled(A, S, x * m, classes).gather(2, y[..., None]).mean() + 1e-3 * (x * m).square().sum()
        l.backward()
        return l
    with torch.enable_grad():
        o.step(go)
    return (x * m).detach()


def mixed(a, b, w):
    return a if w == 1 else b if w == 0 else torch.logaddexp(a + math.log(w), b + math.log(1 - w))


class Combination:
    """The three ordinary ways, fitted and chosen on practice. ``use``: which learners"""

    def __init__(self, A, S, y, classes, use, weight=True):
        h, self.use, self.ways, self.mean, self.dev = len(A) // 2, use, {}, S[:, use].mean(0), S[:, use].std(0) + 1e-6
        s, a = (S[:, use] - self.mean) / self.dev, A[:, :, use]
        if weight:
            l = lambda w, i: -mixed(A[i][:, :, 0], A[i][:, :, 1], w).gather(2, y[i][..., None]).mean()
            w = min(GRID, key=lambda w: float(l(w, slice(0, h))))
            self.ways["one weight"] = ("weight", w)
        for word, sc in (("fixed pool", False), ("pool by scores", True)):
            self.ways[word] = ("pool", fitted(a[:h], s[:h], y[:h], classes[:h], sc))
        i = slice(h, None)
        self.held = {k: round(-float(self(A[i], S[i], classes[i], k).gather(2, y[i][..., None]).mean()), 4) for k in self.ways}
        self.best = min(self.held, key=self.held.get)

    def __call__(self, A, S, classes, way=None):
        kind, x = self.ways[way or self.best]
        return mixed(A[:, :, 0], A[:, :, 1], x) if kind == "weight" else pooled(A[:, :, self.use], (S[:, self.use] - self.mean) / self.dev, x, classes)

    def words(self):
        return dict(chosen=self.best, held_out_practice=self.held, factors={k: v[1] if v[0] == "weight" else [[round(float(z), 3) for z in r] for r in v[1]] for k, v in self.ways.items()})


if __name__ == "__main__":
    contract.check()
    name, adv, twin, riv, kw = *sys.argv[1:5], dict(x.split("=", 1) for x in sys.argv[5:])
    num = lambda k, v: type(v)(float(kw.pop(k, v)))
    seed, batches, B, nfit, t0 = int(kw.pop("exam")), num("batches", 8), num("B", 64), num("fit", 8), time.time()
    print("card", RD.cap(num("gb", 4)), "GB", flush=True)
    assert not kw, list(kw)
    nets, conf = {}, {}
    for w, n in (("advised", adv), ("twin", twin)):
        d = RD.load(f"v3_advised_{n}")
        nets[w], conf[w] = Advised(**d["cfg"]).cuda().eval(), d["conf"]
        nets[w].load_state_dict(d["m"], strict=True)
    differ = [k for k in conf["twin"] if conf["twin"][k] != conf["advised"][k]]
    assert set(differ) <= {"name", "tools"} and conf["advised"]["tools"] and not conf["twin"]["tools"], ("not twins", differ)
    small = Tools(Library(conf["advised"]["library"]), 16, 2)
    libs = {"whole": small.of(154, 4), "small": small}
    V = RD.facts(f"v3_rivals_{riv}")
    assert V["seed"] == seed and V["complete"]
    res, D, C_, work = {}, {}, {}, {}
    with torch.no_grad():
        for part, fams, s0, nb in (("practice", W.TRAIN, seed + 2000, nfit), ("new", W.DEVELOP, seed, batches), ("known", W.TRAIN, seed, batches)):
            L, fam = {}, []
            for q in range(nb):
                key, w, env, _ = PR.problems(f"shelf {s0} {part} {q}", B, 0.5) if part == "practice" else T.problems(f"shelf {s0} {part} {q}", B, fams, ties=False)
                J, away = W.Judge(w, 256), donors(env.k)
                fam += [] if part == "practice" else [w.name(b) for b in range(B)]
                for n in ROWS:
                    say = lambda p: p.gather(2, J.y[..., None])[..., 0]
                    put = lambda k, a: L.setdefault(f"{k} {n}", []).append(-a.mean(1).cpu())
                    X, y, on = env.rows(torch.full((B,), n, device="cuda"))
                    plain, known = read(nets["twin"], env, key, [n], J.X, None)[-1], forecast(nets["twin"], env, key, n)
                    for size, tools in libs.items():
                        said = tools(X, y, on, env.classes, key, J.X)
                        A, S = torch.cat([plain[:, :, None], said[2]], 2), torch.cat([known[:, None], said[1][:, 0, -3:] - torch.log(env.k.float())[:, None]], 1)
                        if part == "practice":
                            for x, v in zip("ASyc", (A, S, J.y, env.classes)):
                                D.setdefault((size, n, x), []).append(v)
                            continue
                        tail = "" if size == "whole" else ", small"
                        given = lambda *a, **k: said                                         # the advice was computed once
                        put(f"advised{tail}", say(read(nets["advised"], env, key, [n], J.X, given)[-1]))
                        put(f"strongest combination{tail}", say(C_[size, n](A, S, env.classes)))
                        if size == "whole":
                            put("library", say(said[2][:, :, 0])), put("twin", say(plain)), put("ordinary pool", say(C_["ordinary", n](A, S, env.classes)))
                            for way in C_[size, n].ways:
                                put(way, say(C_[size, n](A, S, env.classes, way)))
                            put("advised, foreign", say(read(nets["advised"], env, key, [n], J.X, given, away)[-1])), put("advised, blame", say(read(nets["advised"], env, key, [n], J.X, given, blame=away)[-1]))
                            m = torch.full((B,), float(n), device="cuda")
                            f = SO.Fit(tools.g, torch.zeros(tools.M, dtype=torch.long, device="cuda"), X[:1], y[:1], on[:1], env.classes[:1], key[:1].repeat(tools.M), "advice", J.X[:1, :1], E=tools.E, chunk=256)
                            work[n] = {"thought, questions left out": round(float(nets["advised"].core.flops(m)[0]) / 1e9, 3), "library, 256 answers included": round(float(SO.cost(f.plan.flops, n, tools.E, 256).sum()) / 1e9, 3)}
                print(part, q, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
            if part == "practice":
                for size in libs:
                    for n in ROWS:
                        A, S, y, c = (torch.cat(D.pop((size, n, x))) for x in "ASyc")
                        C_[size, n] = Combination(A, S, y, c, [0, 1, 2, 3])
                        if size == "whole":
                            C_["ordinary", n] = Combination(A, S, y, c, [1, 2, 3], weight=False)
                print("locked", {f"{a} {n}": c.words() for (a, n), c in C_.items()}, flush=True)
                continue
            v = V["results"][part]
            assert v["families"] == fam, "not the same problems"
            A = {k: torch.cat(x) for k, x in L.items()} | {f"ordinary blend {n}": torch.tensor(v["by_problem"][f"blend {n}"]) for n in ROWS}
            over = lambda a, b, n: pair(A[f"{b} {n}"], A[f"{a} {n}"], 16)
            res[part] = dict(loss={k: round(float(x.mean()), 4) for k, x in A.items()}, by_problem={k: [round(float(z), 4) for z in x] for k, x in A.items()}, families=fam,
                             over={f"{a} over {b}, {n} rows": over(a, b, n) for n in ROWS for a, b in [("advised", x) for x in ("strongest combination", "one weight", "fixed pool", "pool by scores", "ordinary blend", "ordinary pool", "library", "twin", "advised, foreign", "advised, blame")]
                                   + [("advised, small", "strongest combination, small"), ("strongest combination", "ordinary blend"), ("strongest combination", "ordinary pool")]},
                             by_family={f: {k: round(float(x[[i for i, z in enumerate(fam) if z == f]].mean()), 3) for k, x in A.items()} for f in sorted(set(fam))})
            print(part, res[part]["loss"], flush=True)
            for k, x in res[part]["over"].items():
                print("  ", part, k, x, flush=True)
    up = lambda p, *b: all(res[p]["over"][f"advised over {x}, {n} rows"][1] > 0 for n in (32, 128) for x in b)
    verdict = {p: dict(more_than_an_ordinary_combination=up(p, "strongest combination", "advised, blame"), absolute_gain=up(p, "ordinary blend", "ordinary pool"), ahead_with_a_small_library=all(res[p]["over"][f"advised, small over strongest combination, small, {n} rows"][1] > 0 for n in (32, 128))) for p in ("new", "known")}
    print("VERDICT", verdict, "GFLOP a problem", work, flush=True)
    RD.save(f"v3_advice_{name}", dict(advised=adv, twin=twin, rivals=riv, seed=seed, problems=batches * B, practice=nfit * B, combinations={f"{a} {n}": c.words() for (a, n), c in C_.items()}, gflop=work, results=res, verdict=verdict, complete=True))
