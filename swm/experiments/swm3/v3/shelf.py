"""Readers beside the strong rival of few rows, on the same problems. python shelf.py NAME CHOICE readers=RECORD,RECORD.. [seed=5 batches=8 B=64 ties=0 depths=1,2,4,8]
Rival: the whole library of CHOICE (choice.py), every graph solved on the rows, mixed by leave-one-out scores. A reader answers directly from the rows, without any trial, read in one portion ("at once") or in its last three doublings, n/4, n/2, n
("by portions": its state goes on; practice never had more than three stages). "even", "fitted": mixture of reader and library with weight one half, or one weight for all fitted on other problems of practice (half the known mechanisms, half random programs).
"by evidence": every problem has its own weight. The reader forecast the rows after its first portion before their labels were bought; these forecasts against the library's leave-one-out scores on the same purchase, sigmoid(b + c rows (reader - library)),
b and c fitted on the same practice problems. "one weight": the same reader state with c = 0, the control for the value of own evidence (a verifier found that "fitted" uses another state). "foreign evidence": the evidence
of another problem with as many classes; it does harm of its own and only shows that the evidence is about the problem."""
import json
import math
import sys
import time

import torch

from swm2.v3gpu import contract, keyed as KE, programs as PR, records as RD, solve as SO, teach as T, workspace as WS, worlds as W
from evidence import donors, losses, pair
from read import Library, stages

ROWS = (8, 32, 128)


def truth(logp, y):
    return logp.gather(2, y[..., None])[..., 0]


def mixed(a, b, w):
    """Log probabilities of the truth [problems, questions] mixed with weight w (one, or [problems]) for the first -> loss [problems]"""
    w = torch.as_tensor(w, dtype=torch.float32, device=a.device).expand(len(a))[:, None].clamp(1e-6, 1 - 1e-6)
    return -torch.logaddexp(a + torch.log(w), b + torch.log1p(-w)).mean(1)


def own_weight(gain, b, c):
    return torch.sigmoid(b + c * gain)


GRID = [(b, c) for b in (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0) for c in (0.0, 0.03, 0.1, 0.2, 0.4, 0.7, 1.0)]


if __name__ == "__main__":
    contract.check()
    name, lib, kw = sys.argv[1], Library(sys.argv[2]), dict(a.split("=", 1) for a in sys.argv[3:])
    num = lambda k, v: type(v)(float(kw.get(k, v)))
    seed, batches, B, ties, depths, t0 = num("seed", 5), num("batches", 8), num("B", 64), bool(num("ties", 0)), [int(x) for x in kw.get("depths", "1,2,4,8").split(",")], time.time()
    print("card", RD.cap(num("gb", 4)), "GB", len(lib.graphs), "graphs", flush=True)
    nets = {}
    for r in kw.get("readers", "").split(","):
        if r:
            d = RD.load(r)
            a = WS.Investigator(**d["cfg"]).cuda().eval()
            a.load_state_dict(d["m"], strict=True)
            nets[r] = a
    res, fitted, keep = {}, {}, {}
    with torch.no_grad():
        for part, fams, s0, nb in (("practice", W.TRAIN, seed + 1000, num("fit", 4)), ("known", W.TRAIN, seed, batches), ("new", W.DEVELOP, seed, batches)):
            L, fam = {}, []
            for q in range(nb):
                if part == "practice":
                    key, w, env, _ = PR.problems(f"shelf {s0} {part} {q}", B, 0.5)
                else:
                    key, w, env, _ = T.problems(f"shelf {s0} {part} {q}", B, fams, ties=ties)
                    fam += [w.name(b) for b in range(B)]
                J, away = W.Judge(w, 256), donors(env.k)
                for n in ROWS:
                    put = lambda k, v: L.setdefault(f"{k} {n}", []).append(v.float().cpu())
                    at = torch.full((B,), n, device="cuda")
                    a, s = losses(lib.graphs.pick(torch.arange(len(lib.graphs), device="cuda").repeat(B)), env, at, key, J, len(lib.graphs), E_=4, chunk=num("chunk", 2), whole=True)
                    shelf = torch.logsumexp(torch.log_softmax(SO.SURE * n * s, 1)[..., None] + a, 1)
                    keep.setdefault(f"{part} library {n}", []).append(shelf.half().cpu()), put("library", -shelf.mean(1)), put("even odds", torch.log(env.k.float()))
                    for r, net in nets.items():
                        with torch.autocast("cuda", torch.bfloat16):
                            asked, later = net.rows(J.X), net.rows(env.rows(torch.full((B,), 128, device="cuda"))[0])
                        usual = net.cfg["depth"]
                        for word, ns, dep in [("at once", [n], usual), ("by portions", [m for m in (n // 4, n // 2, n) if m >= 8], usual)] + [(f"at once, {x} passes", [n], x) for x in depths if x != usual and net.cfg["kind"] == "shared"]:
                            net.depth = dep
                            if word == "by portions" and n > 8:                              # forecasts of the next portion, made before it is bought
                                out = stages(net, env, key, ns, torch.cat([asked, later], 1))[0]
                                said = truth(out[-1].direct[:, :256], J.y)
                                y = env.rows(at)[1]
                                before = torch.cat([truth(o.direct[:, 256 + a_:256 + b_], y[:, a_:b_]) for o, a_, b_ in zip(out, ns, ns[1:])], 1)
                                gain = before.sum(1) - (n - ns[0]) * (torch.logsumexp(n * s, 1) - math.log(s.shape[1])) / n
                                if part == "practice":
                                    for x in GRID:
                                        fitted.setdefault((r, n, "evidence", x), []).append(float(mixed(said, shelf, own_weight(gain, *x)).mean()))
                                else:
                                    x = min((sum(v), k[3]) for k, v in fitted.items() if k[:3] == (r, n, "evidence"))[1]
                                    put(f"{r} and library, by evidence", mixed(said, shelf, own_weight(gain, *x)))
                                    put(f"{r} and library, foreign evidence", mixed(said, shelf, own_weight(gain[away], *x)))
                                    put(f"weight of {r}", own_weight(gain, *x))
                                    x = min((sum(v), k[3]) for k, v in fitted.items() if k[:3] == (r, n, "evidence") and k[3][1] == 0)[1]
                                    put(f"{r} and library, one weight", mixed(said, shelf, own_weight(gain, *x)))
                            else:
                                said = truth(stages(net, env, key, ns, asked)[0][-1].direct, J.y)
                            put(f"{r}, {word}", -said.mean(1))
                            if dep == usual and part != "practice":
                                keep.setdefault(f"{part} {r}, {word} {n}", []).append(said.half().cpu())
                            if word == "at once":
                                put(f"{r} and library, even", mixed(said, shelf, 0.5))
                                if part == "practice":
                                    for x in (0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95):
                                        fitted.setdefault((r, n, x), []).append(float(mixed(said, shelf, x).mean()))
                                else:
                                    put(f"{r} and library, fitted", mixed(said, shelf, min((sum(v), x) for k_, v in fitted.items() for x in k_[2:3] if k_[:2] == (r, n) and len(k_) == 3)[1]))
                        net.depth = usual
                print(part, q, round(time.time() - t0), "s", flush=True)
            A = {k: torch.cat(v) for k, v in L.items()}
            if part != "practice":
                res[part] = dict(loss={k: round(float(v.mean()), 4) for k, v in A.items()}, over_library={k: pair(A[f"library {k.split()[-1]}"], v, 16) for k, v in A.items() if k.startswith("v3_")}, families=fam,
                                 by_family={f: {k: round(float(v[[i for i, x in enumerate(fam) if x == f]].mean()), 3) for k, v in A.items()} for f in sorted(set(fam))}, by_problem={k: [round(float(x), 4) for x in v] for k, v in A.items()})
                for k in sorted(A, key=lambda k: (int(k.split()[-1]), k)):
                    print("  ", part, k.ljust(60), res[part]["loss"][k], res[part]["over_library"].get(k, ""), flush=True)
    torch.save({k: torch.cat(v) for k, v in keep.items()}, f"{RD.RUNS}/v3_shelf_{name}.pt")          # for mixtures with other learners (rivals.py)
    RD.save(f"v3_shelf_{name}", dict(choice=sys.argv[2], seed=seed, problems=batches * B, ties=ties, readers=list(nets), weights={f"{r} {n} {e}": min((sum(v), str(k_[2:])) for k_, v in fitted.items() if k_[:2] == (r, n) and len(k_) == e)[1] for r in nets for n in ROWS for e in (3, 4) if e == 3 or n > 8}, results=res, complete=True))
