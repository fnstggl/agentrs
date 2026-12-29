"""The strongest ordinary answer at few rows, on the problems of shelf.py. python rivals.py NAME CHOICE [seed=5 exam=SEED batches=8 B=64 rows=8,32,128 tune=96 configs=20 copies=8 parts=known,new workers=3]
Learners: the whole library of solved graphs, the same exact solver on the raw inputs, forests, extremely random trees, boosting, and dense networks and small transformers with a trained share of random answers (average of ``copies``).
Everything that is chosen is chosen for every number of rows on ``tune`` // B batches of practice problems (as called: 64 problems; half of the eleven kinds, half random programs) that nobody else uses (``seed``; ``exam``: seed of the problems that are judged, so that one tuning can serve another set): the network shapes and steps out of ``configs`` drawn by chance, and
  best single    the learner with the lowest loss there
  blend          a mixture of all of them, put together greedily there (with repetition, 20 picks)
Kept for every problem and question: the log probability of the truth, so that a reader can be mixed with it later (RUNS/v3_rivals_NAME.pt)."""
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import torch

from swm2.v3gpu import contract, conventional as CV, keyed as KE, programs as PR, records as RD, solve as SO, teach as T, worlds as W
from evidence import losses, pair
from read import Library


def drawn(r):
    kind = r.choice(("dense", "transformer"))
    return dict(kind=kind, width=r.choice((64, 128, 256) if kind == "dense" else (16, 24, 32)), depth=r.choice((1, 2, 3)), drop=r.choice((0.0, 0.3)), lr=r.choice((1e-3, 3e-3, 1e-2, 2e-2)), wd=r.choice((0.01, 0.1, 1.0)), steps=r.choice((60, 150, 400)))


def nets(c, copies, X, y, on, classes, key, Z, t, chunk=512):
    """Log probability of the truth [B, q] of the average of ``copies`` networks"""
    B, chunk = len(X), chunk * 32 // max(32, X.shape[1])                                    # the memory of a step grows with the rows
    prob = torch.arange(B, device=X.device).repeat_interleave(copies)
    out = []
    for i in range(0, len(prob), chunk):
        p = prob[i:i + chunk]
        n = CV.Net(KE.sub(KE.mix(key + 77), copies)[i:i + chunk], 4, c["kind"], c["width"], c["depth"], c["drop"], share=True)
        with torch.enable_grad():
            CV.fit(n, X, y, on, classes, p, c["steps"], batch=min(128, X.shape[1]), lr=c["lr"], wd=c["wd"])
        out.append(CV.logp(n, Z, classes, p).gather(2, t[p][..., None])[..., 0])
    return torch.logsumexp(torch.cat(out).view(B, copies, -1), 1) - math.log(copies)


def tree(a):
    kind, X, y, k, Z, t = a
    if (y == y[0]).all():                                                                    # only one class was seen: counts are all there is
        return torch.log((torch.as_tensor(t) == int(y[0])).float() * len(y) + 1).sub(math.log(len(y) + k)).float()
    return torch.as_tensor(CV.trees(kind, X, y, k, Z)).gather(1, torch.as_tensor(t)[:, None])[:, 0].float()


def everybody(env, J, key, n, lib, pool, configs, copies):
    """-> {learner: log probability of the truth [B, q] on the card}"""
    B = env.B
    at = torch.full((B,), n, device="cuda")
    X, y, on = env.rows(at)
    a, s = losses(lib.graphs.pick(torch.arange(len(lib.graphs), device="cuda").repeat(B)), env, at, key, J, len(lib.graphs), E_=4, chunk=2, whole=True)
    out = {"library": torch.logsumexp(torch.log_softmax(SO.SURE * n * s, 1)[..., None] + a, 1)}
    said = SO.solve(X[..., :4].flatten(2), J.X[..., :4].flatten(2), y, on, env.classes)[1]
    out["kernel"] = said.gather(2, J.y[..., None])[..., 0]
    x, z = X[..., :4].flatten(2).cpu().numpy(), J.X[..., :4].flatten(2).cpu().numpy()
    for kind in ("forest", "extra", "boost"):
        if kind != "boost" or n >= 32:
            jobs = [(kind, x[b], y[b].cpu().numpy(), int(env.k[b]), z[b], J.y[b].cpu().numpy()) for b in range(B)]
            out[kind] = torch.stack(list(pool.map(tree, jobs, chunksize=4))).cuda()
    out["even odds"] = -torch.log(env.k.float())[:, None].expand(-1, J.y.shape[1]).to(out["kernel"].dtype)      # an audit of round 24: without it the blend could not hedge at 8 rows
    for i, c in configs.items():
        out[f"net {i}"] = nets(c, copies, X[..., :4], y, on, env.classes, key, J.X[..., :4], J.y)
    return out


def blend(P, picks=20):
    """Greedy mixture on practice: {learner: [B, q]} -> weights"""
    names, w, now = list(P), {}, None
    A = torch.stack([P[k] for k in names])
    for t in range(picks):
        z = A if now is None else torch.logaddexp(now + math.log(t / (t + 1)), A - math.log(t + 1))
        i = int(z.mean((1, 2)).argmax())
        now = z[i]
        w[names[i]] = w.get(names[i], 0) + 1 / picks
    return w


if __name__ == "__main__":
    contract.check()
    name, lib, kw = sys.argv[1], Library(sys.argv[2]), dict(a.split("=", 1) for a in sys.argv[3:])
    num = lambda k, v: type(v)(float(kw.get(k, v)))
    seed, batches, B, tune, copies, t0 = num("seed", 5), num("batches", 8), num("B", 64), num("tune", 96), num("copies", 8), time.time()
    rows, r = [int(x) for x in kw.get("rows", "8,32,128").split(",")], random.Random(f"rivals {seed}")
    exam = num("exam", seed)
    print("card", RD.cap(num("gb", 4)), "GB", flush=True)
    configs = {i: drawn(r) for i in range(num("configs", 20))}
    chosen, keep, res, notes = {}, {}, {}, f"{RD.RUNS}/v3_rivals_{name}_chosen.json"
    if os.path.exists(notes):                                                                # tuned before an interruption, with the same seed and the same candidates
        d = json.load(open(notes))
        assert d["seed"] == seed and d["configs"] == {str(i): c for i, c in configs.items()}
        chosen = {int(n): c for n, c in d["chosen"].items()}
        print("tuned before:", list(chosen), flush=True)
    with ProcessPoolExecutor(num("workers", 3)) as pool, torch.no_grad():
        for n in rows:
            if n in chosen:
                continue
            P = {}
            for q in range(max(1, tune // B)) if tune >= B else range(1):
                key, w, env, _ = PR.problems(f"rivals practice {seed} {n} {q}", min(B, tune), 0.5)
                for k, v in everybody(env, W.Judge(w, 256), key, n, lib, pool, configs, copies).items():
                    P.setdefault(k, []).append(v)
            P = {k: torch.cat(v) for k, v in P.items()}
            order = sorted(P, key=lambda k: -float(P[k].mean()))
            top = [k for k in order if k.startswith("net")][:3]                              # three networks go on; the others are not paid for on the targets
            w_ = blend({k: v for k, v in P.items() if not k.startswith("net") or k in top})
            chosen[n] = dict(single=order[0] if not order[0].startswith("net") else top[0], nets=top, blend=w_, practice={k: round(-float(P[k].mean()), 4) for k in order})
            print("rows", n, "chosen", chosen[n]["single"], {k: round(v, 2) for k, v in w_.items()}, {k: chosen[n]["practice"][k] for k in order[:6]}, [configs[int(k[4:])] for k in top[:1]], round(time.time() - t0), "s", flush=True)
            json.dump(dict(seed=seed, configs=configs, chosen=chosen), open(notes, "w"))
        for part, fams in (("known", W.TRAIN), ("new", W.DEVELOP)):
            if part not in kw.get("parts", "known,new").split(","):
                continue
            L, fam = {}, []
            for q in range(batches):
                key, w, env, _ = T.problems(f"shelf {exam} {part} {q}", B, fams, ties=False)
                J = W.Judge(w, 256)
                fam += [w.name(b) for b in range(B)]
                for n in rows:
                    c = chosen[n]
                    a = everybody(env, J, key, n, lib, pool, {int(k[4:]): configs[int(k[4:])] for k in c["nets"]}, copies)
                    a = {("net, " + str(c["nets"].index(k) + 1) + ". of practice") if k.startswith("net ") else k: v for k, v in a.items()} | {"blend": torch.logsumexp(torch.stack([a[k] + math.log(v) for k, v in c["blend"].items()]), 0)}
                    a["best single"] = a["net, 1. of practice" if c["single"].startswith("net ") else c["single"]]
                    for k, v in a.items():
                        L.setdefault(f"{k} {n}", []).append(-v.mean(1).cpu())
                        if k in ("blend", "library", "best single"):
                            keep.setdefault(f"{part} {k} {n}", []).append(v.half().cpu())
                print(part, q, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
            A = {k: torch.cat(v) for k, v in L.items()}
            res[part] = dict(loss={k: round(float(v.mean()), 4) for k, v in A.items()}, over_library={k: pair(A[f"library {k.split()[-1]}"], v, 16) for k, v in A.items() if len(v) >= 32 and not k.startswith("library")}, families=fam, by_problem={k: [round(float(x), 4) for x in v] for k, v in A.items()})
            for k in sorted(A, key=lambda k: (int(k.split()[-1]), float(A[k].mean()))):
                print("  ", part, k.ljust(34), res[part]["loss"][k], res[part]["over_library"].get(k, ""), flush=True)
    torch.save({k: torch.cat(v) for k, v in keep.items()}, f"{RD.RUNS}/v3_rivals_{name}.pt")
    RD.save(f"v3_rivals_{name}", dict(choice=sys.argv[2], seed=exam, tuned_with=seed, problems=batches * B, ties=False, copies=copies, configs=configs, chosen=chosen, results=res, complete=True))
