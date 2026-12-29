"""Does the core that sees its tools' errors add anything to EVERYTHING ordinary? (round 41, the lesson of round 37 applied to round 30)
python everything.py members NAME RIVALS exam=10 [fit=8 new=8 known=4 B=64 gb=3 workers=3]      RIVALS: record of rivals.py; its networks chosen on practice are used, nothing is tuned here. Full forecasts of the ordinary learners that round 30 left out
        (forest, extremely random trees, boosting, the three best networks, each the average of 8 copies, even odds), on the problems of advice.py: practice (seed + 2000), new, known. Every batch is stored, an interrupted run goes on.
python everything.py decide NAME ADVISED,.. TWIN,.. MEMBERS [gb=4]      several trainings: names divided by commas, first to first; a training is judged for itself, then all together with trainings as units
Ordinary side, for every number of rows apart, everything fitted on practice problems: twin (the same reader with as much practice, without tools), library, its best graph, raw solver, and the learners above.
  powers     log probabilities added with fixed factors, fitted on the first half of the practice problems          shares     a mixture whose weights are fitted on the first half (EM)          three strongest ways of round 30 are candidates too
  the best of these on the other half is "everything ordinary". "+ core" is the same with the core among the learners (as many ways to choose from); "+ blamed core" with the core that is shown the errors of other problems.
Decision on new mechanisms at 32 AND 128 rows, t over 16 blocks of 32 problems: the core adds something = + core over everything ordinary AND over + blamed core. "Alone": the core by itself against everything ordinary."""
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import torch

from swm2.v3gpu import contract, conventional as CV, keyed as KE, programs as PR, records as RD, teach as T, worlds as W
from evidence import pair

ROWS, C = (8, 32, 128), 4


def drawn(seed, part, q, B):
    if part == "practice":
        return PR.problems(f"shelf {seed + 2000} practice {q}", B, 0.5)
    return T.problems(f"shelf {seed} {part} {q}", B, W.DEVELOP if part == "new" else W.TRAIN, ties=False)


def nets(c, copies, X, y, on, classes, key, Z, chunk=512):
    """Full log probabilities [B, q, C] of the average of ``copies`` networks: rivals.nets without the last step"""
    B, chunk = len(X), chunk * 32 // max(32, X.shape[1])
    prob, out = torch.arange(B, device=X.device).repeat_interleave(copies), []
    for i in range(0, len(prob), chunk):
        p = prob[i:i + chunk]
        n = CV.Net(KE.sub(KE.mix(key + 77), copies)[i:i + chunk], 4, c["kind"], c["width"], c["depth"], c["drop"], share=True)
        with torch.enable_grad():
            CV.fit(n, X, y, on, classes, p, c["steps"], batch=min(128, X.shape[1]), lr=c["lr"], wd=c["wd"])
        out.append(CV.logp(n, Z, classes, p))
    return torch.logsumexp(torch.cat(out).view(B, copies, *out[0].shape[1:]), 1) - math.log(copies)


def tree(a):
    kind, X, y, k, Z = a
    if (y == y[0]).all():
        return torch.log(((torch.arange(C) == int(y[0])).float() * len(y) + 1) / (len(y) + k)).masked_fill(torch.arange(C) >= k, -25.).expand(len(Z), -1).float()
    return torch.as_tensor(CV.trees(kind, X, y, k, Z)).float()


def members(name, riv, kw):
    V, t0 = RD.facts(f"v3_rivals_{riv}"), time.time()
    seed, B, copies = int(kw["exam"]), int(kw.get("B", 64)), V["copies"]
    todo = [("practice", q) for q in range(int(kw.get("fit", 8)))] + [("new", q) for q in range(int(kw.get("new", 8)))] + [("known", q) for q in range(int(kw.get("known", 4)))]
    f = f"{RD.RUNS}/v3_everything_{name}.pt"
    done = torch.load(f, weights_only=False) if os.path.exists(f) else {}
    with ProcessPoolExecutor(int(kw.get("workers", 3))) as pool, torch.no_grad():
        for part, q in todo:
            if (part, q) in done:
                continue
            key, w, env, _ = drawn(seed, part, q, B)
            J, out = W.Judge(w, 256), {}
            for n in ROWS:
                X, y, on = env.rows(torch.full((B,), n, device="cuda"))
                x, z = X[..., :4].flatten(2).cpu().numpy(), J.X[..., :4].flatten(2).cpu().numpy()
                for kind in ("forest", "extra") + (("boost",) if n >= 32 else ()):
                    out[f"{kind} {n}"] = torch.stack(list(pool.map(tree, [(kind, x[b], y[b].cpu().numpy(), int(env.k[b]), z[b]) for b in range(B)], chunksize=4)))
                c = V["chosen"][str(n)] if str(n) in V["chosen"] else V["chosen"][n]
                for j, k in enumerate(c["nets"]):
                    i = k.split()[-1]
                    out[f"net {j + 1} {n}"] = nets(V["configs"][i] if i in V["configs"] else V["configs"][int(i)], copies, X[..., :4], y, on, env.classes, key, J.X[..., :4]).cpu()
            done[part, q] = {k: v.clamp(min=-25).half() for k, v in out.items()} | {"y": J.y.cpu().to(torch.int8), "k": env.k.cpu().to(torch.int8), "first": env.rows(torch.full((B,), 2, device="cuda"))[0].flatten(1)[:, :8].float().cpu()}
            torch.save(done, f + ".new"), os.replace(f + ".new", f)
            print(part, q, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    RD.save(f"v3_everything_{name}", dict(rivals=riv, seed=seed, batches=[list(t) for t in todo], B=B, copies=copies, complete=True))


def powers(A, x, classes):
    return torch.log_softmax((A.clamp(min=-9) * x[:, None]).sum(2).masked_fill(~classes[:, None], -1e9), -1)


def fit_powers(A, y, classes):
    """A [P, q, L, C] -> factors [L]"""
    x = torch.full((A.shape[2],), 1 / A.shape[2], device=A.device, requires_grad=True)
    o = torch.optim.LBFGS([x], max_iter=200, line_search_fn="strong_wolfe")

    def go():
        o.zero_grad()
        l = -powers(A, x, classes).gather(2, y[..., None]).mean() + 1e-3 * x.square().sum()
        l.backward()
        return l
    with torch.enable_grad():
        o.step(go)
    return x.detach()


def fit_shares(P, steps=400):
    """P [N, L] log probability of the truth -> log weights by EM"""
    w = torch.full((P.shape[1],), -math.log(P.shape[1]), device=P.device)
    for _ in range(steps):
        w = torch.logsumexp(torch.log_softmax(P + w, 1), 0) - math.log(len(P))
    return w


class Everything:
    """names -> the strongest of the ways, fitted on the first half of practice, chosen on the second"""

    def __init__(self, D, names, extra=()):
        """D {learner: [P, q, C]} with "y", "classes"; ``extra``: ready answers that stand beside the fitted ways"""
        self.names, h, self.extra = names, len(D["y"]) // 2, extra
        A, y, c = torch.stack([D[k] for k in names], 2), D["y"], D["classes"]
        self.x = fit_powers(A[:h], y[:h], c[:h])
        self.w = fit_shares(A[:h].gather(3, y[:h, :, None, None].expand(-1, -1, len(names), 1)).flatten(0, 1)[..., 0].float())
        self.held = {k: round(-float(self(D, k)[h:].gather(2, y[h:, :, None]).mean()), 4) for k in ("powers", "shares", *extra)}
        self.best = min(self.held, key=self.held.get)

    def __call__(self, D, way=None):
        way = way or self.best
        if way in self.extra:
            return D[way]
        A = torch.stack([D[k] for k in self.names], 2)
        return powers(A, self.x, D["classes"]) if way == "powers" else torch.logsumexp(A + self.w[:, None], 2)

    def words(self):
        return dict(chosen=self.best, held_out_practice=self.held, powers=dict(zip(self.names, [round(float(v), 3) for v in self.x])), shares=dict(zip(self.names, [round(float(v), 3) for v in self.w.exp()])))


@torch.no_grad()
def forecasts(adv, twin, seed, todo, B, stored):
    """All readers and tools on these problems -> {part: {n: {learner: [P, q, C]}}}, scores for round 30's own ways"""
    from advice import donors, forecast
    from advised import Advised, Tools, read
    from read import Library
    net, conf = {}, {}
    for w, n in (("core", adv), ("twin", twin)):
        d = RD.load(f"v3_advised_{n}")
        net[w], conf[w] = Advised(**d["cfg"]).cuda().eval(), d["conf"]
        net[w].load_state_dict(d["m"], strict=True)
    assert {k for k in conf["twin"] if conf["twin"][k] != conf["core"][k]} <= {"name", "tools"}, "not twins"
    tools, out = Tools(Library(conf["core"]["library"]), 16, 2).of(154, 4), {}
    for part, q in todo:
        key, w, env, _ = drawn(seed, part, q, B)
        J, away, S_ = W.Judge(w, 256), donors(env.k), stored[part, q]
        assert torch.equal(S_["y"].long(), J.y.cpu()) and torch.equal(S_["k"].long(), env.k.cpu().long()), "not the same problems"
        for n in ROWS:
            X, y, on = env.rows(torch.full((B,), n, device="cuda"))
            said = tools(X, y, on, env.classes, key, J.X)
            given = lambda *a, **k: said
            r = {"twin": read(net["twin"], env, key, [n], J.X, None)[-1], "library": said[2][:, :, 0], "best graph": said[2][:, :, 1], "raw": said[2][:, :, 2], "core": read(net["core"], env, key, [n], J.X, given)[-1],
                 "blamed core": read(net["core"], env, key, [n], J.X, given, blame=away)[-1], "even odds": torch.where(env.classes, -torch.log(env.k.float())[:, None], -1e9)[:, None].expand(-1, 256, -1)}
            r |= {k[:-len(str(n)) - 1]: v.cuda().float() for k, v in S_.items() if k.endswith(f" {n}")}
            r = {k: v.float() for k, v in r.items()} | {"y": J.y, "classes": env.classes, "scores": torch.cat([forecast(net["twin"], env, key, n)[:, None], said[1][:, 0, -3:] - torch.log(env.k.float())[:, None]], 1)}
            for k, v in r.items():
                out.setdefault(part, {}).setdefault(n, {}).setdefault(k, []).append(v)
        out.setdefault(part, {}).setdefault("families", []).extend([w.name(b) for b in range(B)] if part != "practice" else [])
    return {p: {n: v if n == "families" else {k: torch.cat(x) for k, x in v.items()} for n, v in d.items()} for p, d in out.items()}


def decide(name, advs, twins, mem, kw):
    from advice import Combination
    M, stored, t0 = RD.facts(f"v3_everything_{mem}"), torch.load(f"{RD.RUNS}/v3_everything_{mem}.pt", weights_only=False), time.time()
    assert M["complete"]
    res, kept = {}, {}
    for adv, twin in zip(advs, twins):
        D = forecasts(adv, twin, M["seed"], [tuple(t) for t in M["batches"]], M["B"], stored)
        L, words = {}, {}
        for n in ROWS:
            P, four = D["practice"][n], ("twin", "library", "best graph", "raw")
            old = Combination(torch.stack([P[k] for k in four], 2), P["scores"], P["y"], P["classes"], [0, 1, 2, 3])
            for part in D:
                D[part][n]["combination of round 30"] = old(torch.stack([D[part][n][k] for k in four], 2), D[part][n]["scores"], D[part][n]["classes"])
            base = [k for k in P if k not in ("y", "classes", "scores", "core", "blamed core", "combination of round 30")]
            side = {"everything ordinary": Everything(P, base, ("combination of round 30",)), "+ core": Everything(P, base + ["core"], ("combination of round 30", "core")), "+ blamed core": Everything(P, base + ["blamed core"], ("combination of round 30", "blamed core"))}
            words[n] = {k: s.words() for k, s in side.items()}
            print(adv, n, "rows", json.dumps(words[n]), flush=True)
            for part in [p for p in D if p != "practice"]:
                d = D[part][n]
                lost = lambda a: -a.gather(2, d["y"][..., None])[..., 0].mean(1).cpu()
                L.setdefault(part, {}).update({f"{k} {n}": lost(s(d)) for k, s in side.items()} | {f"{k} {n}": lost(d[k]) for k in (*base, "core", "combination of round 30")})
        res[adv] = {"fitted": words}
        for part, A in L.items():
            fam = D[part]["families"]
            over = {f"{a} over {b}, {n} rows": pair(A[f"{b} {n}"], A[f"{a} {n}"], 16) for n in ROWS for a, b in (("+ core", "everything ordinary"), ("+ core", "+ blamed core"), ("core", "everything ordinary"), ("core", "combination of round 30"), ("everything ordinary", "combination of round 30"))}
            for a, b in (("core", "everything ordinary"), ("+ core", "everything ordinary"), ("core", "net 1"), ("core", "twin")):      # R000062/F110: does the lead over the SAME rival grow with later rows?
                lead = {n: A[f"{b} {n}"] - A[f"{a} {n}"] for n in ROWS}
                over |= {f"growth of the lead of {a} over {b}, 8 to {n} rows": pair(lead[n], lead[8], 16) for n in ROWS[1:]}
            res[adv][part] = dict(loss={k: round(float(v.mean()), 4) for k, v in A.items()}, over=over, by_family={f: {k: round(float(v[[i for i, z in enumerate(fam) if z == f]].mean()), 4) for k, v in A.items() if k.split(" ")[0] in ("+", "everything", "core", "combination")} for f in sorted(set(fam))})
            print(adv, part, res[adv][part]["loss"], flush=True)
            for k, v in over.items():
                print("  ", adv, part, k, v, flush=True)
        kept[adv] = L
        res[adv]["adds"] = all(res[adv]["new"]["over"][f"+ core over {b}, {n} rows"][1] > 0 for b in ("everything ordinary", "+ blamed core") for n in (32, 128))
    verdict = dict(every_training_adds=all(res[a]["adds"] for a in advs), trainings=len(advs))
    print("VERDICT", {a: res[a]["adds"] for a in advs}, verdict, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    RD.save(f"v3_everything_{name}", dict(advised=advs, twins=twins, members=mem, seed=M["seed"], results=res, verdict=verdict, complete=True))
    torch.save(kept, f"{RD.RUNS}/v3_everything_{name}_losses.pt")


if __name__ == "__main__":
    contract.check()
    kw = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    a = [x for x in sys.argv[1:] if "=" not in x]
    print("card", RD.cap(float(kw.get("gb", 3))), "GB", flush=True)
    if a[0] == "members":
        members(a[1], a[2], kw)
    else:
        decide(a[1], a[2].split(","), a[3].split(","), a[4], kw)
