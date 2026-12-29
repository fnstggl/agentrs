"""Round 32: only the features are learned from the past, the inference is exact. A conventional control with the practice of the reader.
python kernel.py train NAME SEED stream=STREAM programs=0|0.5 [steps=8000 B=256 lr=4e-4 d=192 layers=3 M=8 D=64 split=4 every=2000 gb=5]
A network with fixed topology (a small transformer over the eight positions of ONE example) gives M sets of D features; each set is solved on the labelled rows by solve.py, the solver of the library, and the M answers are mixed by their
leave-one-out scores. Learned by descent through the solve on the same stream of practice problems, portions of rows and questions as read.py (same names, same draws). Nothing about a new problem is learned but the solve.
python kernel.py exam NAME KERNELS READERS RIVALS exam=8 [fit=8 batches=8 B=64 gb=4]      KERNELS, READERS: names divided by commas (records v3_kernel_*, v3_read_*); RIVALS: record of rivals.py on the same problems"""
import json
import math
import os
import random
import sys
import time

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from swm2.v3gpu import contract, graph as G, programs as PR, records as RD, solve as SO, teach as T, workspace as WS, worlds as W
from evidence import pair

ROWS = (8, 32, 128)


class Kernel(nn.Module):
    def __init__(self, d=192, layers=3, M=8, D=64):
        super().__init__()
        self.cfg, self.M, self.D = dict(d=d, layers=layers, M=M, D=D), M, D
        self.x, self.pos = nn.Linear(4, d), nn.Parameter(torch.randn(G.L, d) * 0.5)
        self.net, self.out = nn.ModuleList(WS.Block(d, d // 64) for _ in range(layers)), nn.Linear(G.L * d, M * D)

    def features(self, X):
        """X [B, n, L, CH] -> [B, n, M * D]"""
        t = (self.x(X[..., :4]) + self.pos).flatten(0, 1)
        for b in self.net:
            t = checkpoint(b, t, use_reentrant=False) if torch.is_grad_enabled() else b(t)   # recomputed in the backward pass instead of kept
        return self.out(WS.norm(t).flatten(1)).view(*X.shape[:2], -1)

    def answers(self, F, Q, y, on, classes):
        """Features of rows and questions -> log probabilities [B, q, C], scores [B, M]"""
        B, M = len(F), self.M
        cut = lambda v: v.float().view(B, v.shape[1], M, self.D).transpose(1, 2).flatten(0, 1)
        up = lambda v: v.repeat_interleave(M, 0)
        with torch.autocast("cuda", enabled=False):
            _, said, s = SO.solve(cut(F), cut(Q), up(y), up(on), up(classes))
            w = torch.log_softmax(SO.SURE * on.sum(1, keepdim=True).float() * s.view(B, M), 1)
            return torch.logsumexp(said.view(B, M, -1, SO.C) + w[..., None, None], 1), s.view(B, M)

    def forward(self, env, ns, Q):
        """Answers after each number of rows in ``ns``; every problem has its rows at once"""
        X, y, on = env.rows(torch.full((env.B,), max(ns), device=env.dev))
        with torch.autocast("cuda", torch.bfloat16):
            F = self.features(torch.cat([X, Q], 1))
        F, Q = F[:, :X.shape[1]], F[:, X.shape[1]:]
        return [self.answers(F[:, :n], Q, y[:, :n], on[:, :n], env.classes)[0] for n in ns]

    def flops(self, n, q=0):
        """Of one problem: features of rows and questions, the solves"""
        m = sum(p.numel() for p in self.net.parameters())
        one = 2 * G.L * m + 4 * G.L ** 2 * self.cfg["d"] * self.cfg["layers"] + 2 * self.out.weight.numel()
        return one * (n + q) + self.M * float(SO.cost(torch.zeros(1), n, self.D // G.H, q))


@torch.no_grad()
def look(a, seed, part, batches=4, B=64):
    L = {}
    for i in range(batches):
        _, w, env, _ = T.problems(f"shelf {seed} {part} {i}", B, W.TRAIN if part == "known" else W.DEVELOP, ties=False)
        J = W.Judge(w, 256)
        for n, p in zip(ROWS, a(env, ROWS, J.X)):
            L.setdefault(n, []).append(-p.gather(2, J.y[..., None])[..., 0].mean(1).cpu())
    return {n: torch.cat(v) for n, v in L.items()}


def train(name, seed, kw):
    num = lambda k, v: type(v)(float(kw.pop(k, v)))
    stream, programs, steps, B, q, lr, warm, every, split, t0 = kw.pop("stream"), num("programs", 0.0), num("steps", 8000), num("B", 256), num("q", 64), num("lr", 4e-4), num("warm", 300), num("every", 2000), num("split", 4), time.time()
    cfg = dict(d=num("d", 192), layers=num("layers", 3), M=num("M", 8), D=num("D", 64))
    print("card", RD.cap(num("gb", 5)), "GB", flush=True)
    if kw:
        raise SystemExit(f"unknown arguments {list(kw)}")
    torch.manual_seed(seed)
    a = Kernel(**cfg).cuda()
    par = list(a.parameters())
    o = torch.optim.AdamW([dict(params=[p for p in par if p.dim() >= 2], weight_decay=0.02), dict(params=[p for p in par if p.dim() < 2], weight_decay=0.0)], lr=lr, betas=(0.9, 0.98), fused=True)
    conf = dict(name=name, seed=seed, model=cfg, steps=steps, B=B, q=q, lr=lr, warm=warm, programs=programs, stream=stream, split=split, params=sum(p.numel() for p in par))
    print(json.dumps(conf), "GFLOP with 256 questions", {n: round(a.flops(n, 256) / 1e9, 2) for n in ROWS}, flush=True)
    half, first, spent, log, hist = f"v3_{name}_half", 0, 0.0, [], []
    if os.path.exists(f"{RD.RUNS}/{half}.pt"):
        d = RD.load(half)
        assert d["conf"] == conf, "the unfinished run had other settings"
        a.load_state_dict(d["m"]), o.load_state_dict(d["o"])
        first, spent, log = d["s"], d["spent"], d["log"]
        print("goes on at", first, flush=True)
    for s in range(first, steps):
        r = random.Random(f"read {stream} 0 {s}")                                            # read.py's draws: portions of rows, depth (unused here), problems
        for g in o.param_groups:
            g["lr"] = lr * min(1, (s + 1) / warm) * (0.05 + 0.95 * (0.5 + 0.5 * math.cos(math.pi * s / steps)))
        b = r.choice((8, 8, 16, 32, 64, 128))
        r.choice((1, 2, 2, 3))
        ns = [b * 2 ** j for j in range(r.randint(1, 3)) if b * 2 ** j <= 128]
        key, w, env, judge = (PR.problems(f"read {stream} 0 {s}", B, programs, q=q) if programs else T.problems(f"read {stream} 0 {s}", B, W.TRAIN, q=q, ties=False))
        o.zero_grad()
        said = []
        for i in torch.arange(B, device="cuda").chunk(split):
            l = [-x.gather(2, judge.y[i][..., None])[..., 0].mean(1) for x in a(env.pick(i), ns, judge.X[i])]
            (torch.stack([x.mean() for x in l]).mean() * len(i) / B).backward()
            said.append(l[-1].detach())
        gn = nn.utils.clip_grad_norm_(par, 1.0)
        if torch.isfinite(gn):
            o.step()
        l, m = torch.cat(said), B - round(B * programs)
        hist.append({f"kinds {ns[-1]}": l[:m].mean(), **({f"programs {ns[-1]}": l[m:].mean()} if programs else {}), "norm": gn})
        if s % 250 == 249 or s == first + 9:
            h = hist = hist[-250:]
            print(s + 1, {k: round(float(torch.stack([v[k] for v in h if k in v]).mean()), 4) for k in sorted({x for v in h for x in v}, key=lambda x: (len(x), x))}, round(spent + time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
        if s % every == every - 1 or s == steps - 1:
            save = lambda: RD.keep(half, dict(conf=conf, m=a.state_dict(), o=o.state_dict(), s=s + 1, spent=spent + time.time() - t0, log=log))
            save()
            log.append(dict(step=s + 1, seconds=round(spent + time.time() - t0), **{p: {n: round(float(v.mean()), 4) for n, v in look(a, 6, p).items()} for p in ("known", "new")}))
            print(json.dumps(log[-1]), flush=True)
            save()
    RD.save(f"v3_kernel_{name}", dict(conf=conf, log=log, seconds=round(spent + time.time() - t0), complete=True))
    RD.keep(f"v3_kernel_{name}", dict(conf=conf, m={k: v.cpu() for k, v in a.state_dict().items()}, cfg=a.cfg))
    os.remove(f"{RD.RUNS}/{half}.pt")


def exam(name, kernels, readers, riv, kw):
    from advice import Combination, forecast
    from advised import Tools, read as ask, Advised, USE
    from read import Library
    seed, nfit, batches, B, t0 = int(kw.pop("exam")), int(kw.pop("fit", 8)), int(kw.pop("batches", 8)), int(kw.pop("B", 64)), time.time()
    print("card", RD.cap(float(kw.pop("gb", 4))), "GB", flush=True)
    assert not kw, list(kw)
    K, R = {}, {}
    for n in kernels.split(","):
        d = RD.load(f"v3_kernel_{n}")
        K[n] = Kernel(**d["cfg"]).cuda().eval()
        K[n].load_state_dict(d["m"], strict=True)
    for n in readers.split(","):
        d = RD.load(f"v3_read_{n}")
        R[n] = Advised(**d["cfg"]).cuda().eval()                                             # without advice it is the reader (tests/swm2/v3gpu/test_advised.py)
        R[n].core.load_state_dict({k: v for k, v in d["m"].items() if k.startswith(USE)}, strict=False)
    tools, V = Tools(Library("cho1"), 154, 4), RD.facts(f"v3_rivals_{riv}")
    assert V["seed"] == seed and V["complete"]
    names, res, D, C_ = [*R, "library", "best graph", "raw", *K], {}, {}, {}
    old = [i for i, n in enumerate(names) if n not in K]
    with torch.no_grad():
        for part, fams, s0, nb in (("practice", W.TRAIN, seed + 2000, nfit), ("new", W.DEVELOP, seed, batches), ("known", W.TRAIN, seed, batches)):
            L, fam = {}, []
            for q in range(nb):
                key, w, env, _ = PR.problems(f"shelf {s0} {part} {q}", B, 0.5) if part == "practice" else T.problems(f"shelf {s0} {part} {q}", B, fams, ties=False)
                J = W.Judge(w, 256)
                fam += [] if part == "practice" else [w.name(b) for b in range(B)]
                for n in ROWS:
                    X, y, on = env.rows(torch.full((B,), n, device="cuda"))
                    said = tools(X, y, on, env.classes, key, J.X)
                    A, S = [ask(a, env, key, [n], J.X, None)[-1][:, :, None] for a in R.values()] + [said[2]], [forecast(a, env, key, n)[:, None] for a in R.values()] + [said[1][:, 0, -3:] - torch.log(env.k.float())[:, None]]
                    for a in K.values():
                        A.append(a(env, [n], J.X)[0][:, :, None])
                        with torch.autocast("cuda", torch.bfloat16):
                            F = a.features(X)
                        S.append(a.answers(F, F[:, :1], y, on, env.classes)[1].amax(1, keepdim=True))
                    A, S = torch.cat(A, 2), torch.cat(S, 1)
                    if part == "practice":
                        for x, v in zip("ASyc", (A, S, J.y, env.classes)):
                            D.setdefault((n, x), []).append(v)
                        continue
                    say = lambda p: -p.gather(2, J.y[..., None])[..., 0].mean(1).cpu()
                    for i, x in enumerate(names):
                        L.setdefault(f"{x} {n}", []).append(say(A[:, :, i]))
                    for x in ("without kernels", "with kernels"):
                        L.setdefault(f"strongest combination {x} {n}", []).append(say(C_[x, n](A, S, env.classes)))
                print(part, q, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
            if part == "practice":
                for n in ROWS:
                    A, S, y, c = (torch.cat(D.pop((n, x))) for x in "ASyc")
                    C_["without kernels", n], C_["with kernels", n] = Combination(A, S, y, c, old, weight=False), Combination(A, S, y, c, list(range(len(names))), weight=False)
                print("locked", names, {f"{a} {n}": c.words() for (a, n), c in C_.items()}, flush=True)
                continue
            v = V["results"][part]
            assert v["families"] == fam, "not the same problems"
            A = {k: torch.cat(x) for k, x in L.items()} | {f"ordinary blend {n}": torch.tensor(v["by_problem"][f"blend {n}"]) for n in ROWS}
            pairs = [(k, x) for k in K for x in (*R, "library", "ordinary blend")] + [("strongest combination with kernels", "strongest combination without kernels")] + [(f"strongest combination {x}", "ordinary blend") for x in ("without kernels", "with kernels")] + [(a, b) for a in K for b in K if a < b]
            res[part] = dict(loss={k: round(float(x.mean()), 4) for k, x in A.items()}, by_problem={k: [round(float(z), 4) for z in x] for k, x in A.items()}, families=fam,
                             over={f"{a} over {b}, {n} rows": pair(A[f"{b} {n}"], A[f"{a} {n}"], 16) for n in ROWS for a, b in pairs},
                             by_family={f: {k: round(float(x[[i for i, z in enumerate(fam) if z == f]].mean()), 3) for k, x in A.items()} for f in sorted(set(fam))})
            print(part, res[part]["loss"], flush=True)
            for k, x in res[part]["over"].items():
                print("  ", part, k, x, flush=True)
    RD.save(f"v3_kernelexam_{name}", dict(kernels=kernels, readers=readers, rivals=riv, seed=seed, problems=batches * B, gflop={k: {n: round(a.flops(n, 256) / 1e9, 2) for n in ROWS} for k, a in K.items()}, combinations={f"{a} {n}": c.words() for (a, n), c in C_.items()}, results=res, complete=True))


if __name__ == "__main__":
    contract.check()
    kw = dict(x.split("=", 1) for x in sys.argv[2:] if "=" in x)
    a = [x for x in sys.argv[2:] if "=" not in x]
    train(a[0], int(a[1]), kw) if sys.argv[1] == "train" else exam(*a, kw)
