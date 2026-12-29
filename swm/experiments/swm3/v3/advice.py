"""Round 30, the decision. python advice.py NAME ADVISED TWIN RIVALS [seed=5 batches=8 B=64 M=154 starts=4 gb=4]
ADVISED: the core that saw its tools in practice; TWIN: the same practice without them (records of advised.py); RIVALS: record of rivals.py on the same problems. All read all rows at once.
  advised              with the whole library as its adviser; "small": with 16 graphs and 2 starts; "foreign": with advice about another problem of as many classes
  twin and library     the twin's answers mixed with the library's, one weight for every number of rows, fitted on practice problems of their own (half kinds, half programs); also with a weight of the problem's own is left to shelf.py
Decision on the four new mechanisms at 32 AND 128 rows, t over 16 blocks: ahead of "twin and library" (it learned more than a weight) and ahead of the ordinary blend (absolute gain)."""
import math
import sys
import time

import torch

from swm2.v3gpu import contract, programs as PR, records as RD, teach as T, worlds as W
from advised import Advised, Tools, read
from evidence import donors, pair
from read import Library

ROWS, GRID = (8, 32, 128), (0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 1.0)


def mixed(a, b, w):
    return a if w == 1 else b if w == 0 else torch.logaddexp(a + math.log(w), b + math.log(1 - w))


if __name__ == "__main__":
    contract.check()
    name, adv, twin, riv, kw = *sys.argv[1:5], dict(x.split("=", 1) for x in sys.argv[5:])
    num = lambda k, v: type(v)(float(kw.get(k, v)))
    seed, batches, B, t0 = num("seed", 5), num("batches", 8), num("B", 64), time.time()
    print("card", RD.cap(num("gb", 4)), "GB", flush=True)
    nets = {}
    for w, n in (("advised", adv), ("twin", twin)):
        d = RD.load(f"v3_advised_{n}")
        nets[w] = Advised(**d["cfg"]).cuda().eval()
        nets[w].load_state_dict(d["m"], strict=True)
        assert bool(d["conf"]["tools"]) == (w == "advised"), "the wrong run"
    small = Tools(Library("cho1"), 16, 2)
    whole = small.of(num("M", 154), num("starts", 4))
    V = RD.load(f"v3_rivals_{riv}")
    res, fit, W_ = {}, {}, {}
    with torch.no_grad():
        for part, fams, s0, nb in (("practice", W.TRAIN, seed + 2000, num("fit", 4)), ("known", W.TRAIN, seed, batches), ("new", W.DEVELOP, seed, batches)):
            L, fam = {}, []
            for q in range(nb):
                key, w, env, _ = PR.problems(f"shelf {s0} {part} {q}", B, 0.5) if part == "practice" else T.problems(f"shelf {s0} {part} {q}", B, fams, ties=False)
                J, away = W.Judge(w, 256), donors(env.k)
                fam += [] if part == "practice" else [w.name(b) for b in range(B)]
                for n in ROWS:
                    say = lambda p: p.gather(2, J.y[..., None])[..., 0]
                    put = lambda k, a: L.setdefault(f"{k} {n}", []).append(-a.mean(1).cpu())
                    X, y, on = env.rows(torch.full((B,), n, device="cuda"))
                    said = whole(X, y, on, env.classes, key, J.X, fits=616)
                    shelf, plain = say(said[2][:, :, 0]), say(read(nets["twin"], env, key, [n], J.X, None)[-1])
                    given = lambda *a, **k: said                                             # the advice was computed once
                    own = say(read(nets["advised"], env, key, [n], J.X, given)[-1])
                    put("library", shelf), put("twin", plain), put("advised", own)
                    if part == "practice":
                        for x in GRID:
                            fit.setdefault((n, x), []).append(-float(mixed(plain, shelf, x).mean()))
                        continue
                    x = min((sum(v), k[1]) for k, v in fit.items() if k[0] == n)[1]
                    W_[n] = x
                    put("twin and library", mixed(plain, shelf, x))
                    put("advised, small", say(read(nets["advised"], env, key, [n], J.X, small)[-1])), put("advised, foreign", say(read(nets["advised"], env, key, [n], J.X, given, away)[-1]))
                print(part, q, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
            if part != "practice":
                v = V["results"][part]
                assert v["families"] == fam and V["seed"] == seed, "not the same problems"
                A = {k: torch.cat(x) for k, x in L.items()} | {f"ordinary blend {n}": torch.tensor(v["by_problem"][f"blend {n}"]) for n in ROWS}
                res[part] = dict(loss={k: round(float(x.mean()), 4) for k, x in A.items()}, by_problem={k: [round(float(z), 4) for z in x] for k, x in A.items()}, families=fam,
                                 over={f"{a} over {b}, {n} rows": pair(A[f"{b} {n}"], A[f"{a} {n}"], 16) for n in ROWS for a, b in (("advised", "ordinary blend"), ("advised", "twin and library"), ("advised", "library"), ("advised", "twin"), ("advised", "advised, foreign"),
                                                                                                                                ("advised", "advised, small"), ("twin and library", "ordinary blend"))},
                                 by_family={f: {k: round(float(x[[i for i, z in enumerate(fam) if z == f]].mean()), 3) for k, x in A.items()} for f in sorted(set(fam))})
                print(part, res[part]["loss"], flush=True)
                for k, x in res[part]["over"].items():
                    print("  ", part, k, x, flush=True)
    up = lambda p, b: all(res[p]["over"][f"advised over {b}, {n} rows"][1] > 0 for n in (32, 128))
    verdict = {p: dict(more_than_a_weight=up(p, "twin and library"), absolute_gain=up(p, "ordinary blend"), advice_is_about_the_problem=up(p, "advised, foreign")) for p in ("new", "known")}
    print("VERDICT", verdict, flush=True)
    RD.save(f"v3_advice_{name}", dict(advised=adv, twin=twin, rivals=riv, seed=seed, problems=batches * B, M=whole.M, starts=whole.E, weights={str(n): x for n, x in W_.items()}, results=res, verdict=verdict, complete=True))
