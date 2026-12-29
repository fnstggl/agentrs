"""The core reads the forecasts of its own tools. python advised.py NAME SEED from=READER [steps=4000 B=256 lr=2e-4 programs=0.5 tools=1 M=8,16,16,32,32,64,154 starts=2 split=2 stream=STREAM every=1000 gb=5]
Tools: graphs of the solved library, in the order in which they together cover the practice problems of choice.py (the first M of them, M drawn anew for every step; the examination uses all 154), the same exact solver on the raw inputs. For every stage of thought they are solved on the rows bought so far. What the core sees of a tool
  at a labelled row   its forecast made without that row (leave-one-out) and its loss on it          at a question   its answer
for three advisers: the mixture of the graphs by leave-one-out scores, the one graph with the best score, the raw solver; and the scores themselves. The answer of the core: its own head plus the advisers' forecasts, each with a weight that
the core sets anew for every question (zero at the start: it begins as the reader it comes from). Nothing it sees contains a label that was not bought. ``tools=0``: the twin with the same practice whose advisers say nothing.
Looks: the problems of shelf.py and rivals.py (seed 5 is kept for the decision; the looks during practice use seed 6)."""
import json
import math
import os
import random
import sys
import time

import torch
from torch import nn

from swm2.v3gpu import contract, keyed as KE, programs as PR, records as RD, solve as SO, teach as T, workspace as WS, worlds as W
from evidence import pair
from read import Library

A_, FEAT = 3, 3 * 5 + 3
USE = ("rows", "net", "slots", "gates", "answer", "now", "surprise")


def covering(lib, M):
    """M graphs that together, each problem taking its best one, lose least on the KNOWN problems of choice.py at 32 and 128 rows (half its judged starts); the open new mechanisms are not consulted"""
    t = torch.cat([lib.tables[f"known {n}"][0] - lib.tables[f"known {n}"][0].amin(1, keepdim=True) for n in (32, 128)])      # [problems, graphs]
    got, best = [], torch.full((len(t),), 9.0, device=t.device)
    for _ in range(M):
        v = torch.minimum(best[:, None], t).mean(0)
        v[got] = 9.0
        got.append(int(v.argmin()))
        best = torch.minimum(best, t[:, got[-1]])
    return got


class Tools:
    def __init__(self, lib, M=16, starts=2, order=None):
        self.lib, self.order = lib, order or covering(lib, len(lib.graphs))
        self.g, self.M, self.E = lib.graphs.pick(torch.tensor(self.order[:M], device="cuda")), M, starts

    def of(self, M, starts=None):
        return Tools(self.lib, M, starts or self.E, self.order)

    @torch.no_grad()
    def __call__(self, X, y, on, classes, key, Q, fits=1024):
        """In pieces that need as much memory as ``fits`` graphs with 2 starts on 128 rows and 64 questions; see ``one``"""
        fits = fits * 384 // (self.E * (X.shape[1] + Q.shape[1]))
        r = [self.one(*(v[i] for v in (X, y, on, classes, key, Q))) for i in torch.arange(len(X), device=X.device).split(max(1, fits // self.M))]
        return tuple(torch.cat(v) for v in zip(*r))

    def one(self, X, y, on, classes, key, Q):
        """Rows X [B, n, ..], y, on; questions Q [B, q, ..] -> features of the rows [B, n, FEAT], of the questions [B, q, FEAT], forecasts for the questions [B, q, A, C] (log probabilities)"""
        B, n, many = len(X), X.shape[1], on.sum(1).float()
        prob = torch.arange(B, device=X.device).repeat_interleave(self.M)
        f = SO.Fit(self.g.pick(torch.arange(self.M, device=X.device).repeat(B)), prob, X, y, on, classes, KE.sub(KE.mix(key + KE.phase("advice")), self.M), "advice", Q, E=self.E, chunk=256)
        own, said, s = f.own.view(B, self.M, n, -1), f.said.view(B, self.M, Q.shape[1], -1), f.score.view(B, self.M)
        w, one = torch.log_softmax(SO.SURE * many[:, None] * s, 1)[..., None, None], s.argmax(1)
        r = torch.arange(B, device=X.device)
        ko, ks, kv = SO.solve(X[..., :4].flatten(2), Q[..., :4].flatten(2), y, on, classes)
        rows = torch.stack([torch.logsumexp(own + w, 1), own[r, one], ko], 2)                # [B, n, A, C]
        asked = torch.stack([torch.logsumexp(said + w, 1), said[r, one], ks], 2)
        score = torch.stack([(s * w[..., 0, 0].exp()).sum(1), s[r, one], kv], 1) + torch.log(classes.sum(1).float())[:, None]
        k = torch.log(classes.sum(1).float())[:, None, None, None]
        see = lambda a: torch.where(classes[:, None, None], (a.clamp(min=-7) + k) / 2, 0.0)
        lost = -rows.gather(3, y[:, :, None, None].expand(-1, -1, A_, 1))[..., 0].clamp(max=7) / 2
        con = lambda m: score[:, None].expand(-1, m, -1)
        F_ = torch.cat([see(rows).flatten(2), lost, con(n)], 2) * on[..., None]
        return F_, torch.cat([see(asked).flatten(2), torch.zeros(B, Q.shape[1], A_, device=X.device), con(Q.shape[1])], 2), asked


class Advised(nn.Module):
    def __init__(self, **cfg):
        super().__init__()
        self.core = WS.Investigator(**cfg)
        d = self.core.d
        self.row, self.ask = (nn.Sequential(nn.Linear(FEAT, d), nn.SiLU(), nn.Linear(d, d)) for _ in range(2))
        self.trust = nn.Linear(d, A_)
        for l in (self.row[2], self.ask[2], self.trust):
            nn.init.zeros_(l.weight), nn.init.zeros_(l.bias)

    def used(self):
        return [p for k, p in self.core.named_parameters() if k.startswith(USE)] + [*self.row.parameters(), *self.ask.parameters(), *self.trust.parameters()]


PURSE = math.log(1e9) / 10                                                                    # what the reader was told of its purse in its practice (episode._info with read.BUD); without this number it reads worse


def read(a, env, key, ns, Q, tools, away=None, depth=None, blame=None):
    """Rows bought in portions ``ns``, a stage of thought after each, with fresh advice. Controls: ``away`` [B], all advice is about another problem; ``blame`` [B], the answers to the questions are right, but everything that tells how good
    the tools are here (their forecasts and losses on the rows, their scores) comes from another problem. -> [log probabilities of the questions after every stage]"""
    c, B, out = a.core, env.B, []
    Z, E, old = c.slots[None].expand(B, -1, -1), None, 0
    with torch.autocast("cuda", torch.bfloat16):
        asked = c.rows(Q)
    for j, n in enumerate(ns):
        X, y, on = env.rows(torch.full((B,), n, device=env.dev))
        fr = fq = said = None
        if tools is not None:
            fr, fq, said = tools(X, y, on, env.classes, key, Q)
            if away is not None:
                fr, fq, said = fr[away], fq[away], said[away]
            if blame is not None:
                fr, fq = fr[blame], torch.cat([fq[..., :-A_], fq[blame][..., -A_:]], -1)      # the last three numbers are the scores
        info = torch.zeros(B, 6, device=env.dev)
        info[:, 0], info[:, 1], info[:, 3], info[:, 4], info[:, 5] = math.log(n + 1) / 5, env.k / 4, PURSE, j / 8, n / 128
        with torch.autocast("cuda", torch.bfloat16):
            e = c.label(X[:, old:], y[:, old:], torch.full_like(y[:, old:], torch.nan, dtype=torch.float32))
            E = e if E is None else torch.cat([E.to(e.dtype), e], 1)
            q = asked
            if tools is not None:
                E, q = E + a.row(fr), q + a.ask(fq)
            Z, E, t = c.think(Z, E, on, info, q, depth)
            t = WS.norm(t)
            z = c.answer(t).float()
            if tools is not None:
                z = z + (a.trust(t).float()[..., None] * said.clamp(min=-9)).sum(2)
        out.append(torch.log_softmax(z.masked_fill(~env.classes[:, None], -1e9), -1))
        old = n
    return out


@torch.no_grad()
def look(a, tools, seed, part, B=64, batches=2, foreign=False, keep=None):
    """The problems of shelf.py, read at once -> {rows: loss by problem}"""
    from evidence import donors
    L, fam = {}, []
    for i in range(batches):
        key, w, env, _ = T.problems(f"shelf {seed} {part} {i}", B, W.TRAIN if part == "known" else W.DEVELOP, ties=False)
        J = W.Judge(w, 256)
        fam += [w.name(b) for b in range(B)]
        for n in (8, 32, 128):
            p = -read(a, env, key, [n], J.X, tools, donors(env.k) if foreign else None)[-1].gather(2, J.y[..., None])[..., 0]
            L.setdefault(n, []).append(p.mean(1).cpu())
            if keep is not None:
                keep.setdefault(f"{part} {n}", []).append(-p.half().cpu())
    return {n: torch.cat(v) for n, v in L.items()}, fam


if __name__ == "__main__":
    contract.check()
    name, seed, kw = sys.argv[1], int(sys.argv[2]), dict(x.split("=", 1) for x in sys.argv[3:])
    num = lambda k, v: type(v)(float(kw.pop(k, v)))
    steps, B, q, lr, warm, every, programs, use, M, E_, split = num("steps", 4000), num("B", 256), num("q", 64), num("lr", 2e-4), num("warm", 200), num("every", 1000), num("programs", 0.5), num("tools", 1), [int(x) for x in kw.pop("M", "8,16,16,32,32,64,154").split(",")], num("starts", 2), num("split", 2)
    stream, src, library, t0 = kw.pop("stream"), kw.pop("from"), kw.pop("library", "cho1"), time.time()
    print("card", RD.cap(num("gb", 5)), "GB", flush=True)
    if kw:
        raise SystemExit(f"unknown arguments {list(kw)}")
    tools = Tools(Library(library), 16, E_) if use else None
    sizes = {m: tools.of(m) for m in set(M)} if use else {}
    d = RD.load(src)
    torch.manual_seed(seed)
    a = Advised(**d["cfg"]).cuda()
    a.core.load_state_dict({k: v for k, v in d["m"].items() if k.startswith(USE)}, strict=False)
    par = a.used()
    o = torch.optim.AdamW([dict(params=[p for p in par if p.dim() >= 2], weight_decay=0.02), dict(params=[p for p in par if p.dim() < 2], weight_decay=0.0)], lr=lr, betas=(0.9, 0.98), fused=True)
    conf = dict(name=name, seed=seed, start=src, model=a.core.cfg, steps=steps, B=B, q=q, lr=lr, programs=programs, tools=bool(use), M=M, starts=E_, stream=stream, split=split, warm=warm, library=library)
    print(json.dumps(conf), flush=True)
    half, first, spent, log, hist = f"v3_{name}_half", 0, 0.0, [], []
    if os.path.exists(f"{RD.RUNS}/{half}.pt"):
        d = RD.load(half)
        assert d["conf"] == conf, "the unfinished run had other settings"
        a.load_state_dict(d["m"]), o.load_state_dict(d["o"])
        first, spent, log = d["s"], d["spent"], d["log"]
        print("goes on at", first, flush=True)
    for s in range(first, steps):
        r = random.Random(f"advised {stream} {seed} {s}")
        for g in o.param_groups:
            g["lr"] = lr * min(1, (s + 1) / warm) * (0.05 + 0.95 * (0.5 + 0.5 * math.cos(math.pi * s / steps)))
        n = r.choice((8, 8, 16, 32, 32, 64, 128, 128))
        ns = [n] if n == 8 or r.random() < 0.5 else [n // 2, n]
        depth, m_ = r.choice((1, 2, 3)), r.choice(M)
        key, w, env, judge = PR.problems(f"advised {stream} {seed} {s}", B, programs, q=q)
        o.zero_grad()
        said = []
        for i in torch.arange(B, device="cuda").chunk(split):
            out = read(a, env.pick(i), key[i], ns, judge.X[i], sizes.get(m_), depth=depth)
            l = [-x.gather(2, judge.y[i][..., None])[..., 0].mean(1) for x in out]
            (torch.stack([x.mean() for x in l]).mean() * len(i) / B).backward()
            said.append(l[-1].detach())
        gn = nn.utils.clip_grad_norm_(par, 1.0)
        if torch.isfinite(gn):
            o.step()
        l, m = torch.cat(said), B - round(B * programs)
        hist.append({f"kinds {n}": l[:m].mean(), f"programs {n}": l[m:].mean(), "norm": gn})
        if s % 250 == 249 or s == first + 9:
            h = hist[-250:]
            print(s + 1, {k: round(float(torch.stack([v[k] for v in h if k in v]).mean()), 4) for k in sorted({x for v in h for x in v}, key=lambda x: (len(x), x))}, round(spent + time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
            hist = h
        if s % every == every - 1 or s == steps - 1:
            save = lambda: RD.keep(half, dict(conf=conf, m=a.state_dict(), o=o.state_dict(), s=s + 1, spent=spent + time.time() - t0, log=log))
            save()
            now = {p: {n: round(float(v.mean()), 4) for n, v in look(a, tools, 6, p)[0].items()} for p in ("known", "new")}
            log.append(dict(step=s + 1, seconds=round(spent + time.time() - t0), **now))
            print(json.dumps(log[-1]), flush=True)
            save()
    RD.save(f"v3_advised_{name}", dict(conf=conf, log=log, seconds=round(spent + time.time() - t0), complete=True))
    RD.keep(f"v3_advised_{name}", dict(conf=conf, m={k: v.cpu() for k, v in a.state_dict().items()}, cfg=a.core.cfg, tools=dict(library=library, M=M, starts=E_) if use else None))
    os.remove(f"{RD.RUNS}/{half}.pt")
