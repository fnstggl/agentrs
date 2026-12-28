"""Reading alone: the trunk of the investigator learns from very many practice problems what evidence says, before it writes anything.
python read.py NAME SEED [steps=20000 B=256 lr=4e-4 q=64 every=2000 rate=4 M=12 within=0 library=.. early=0 cards=1 ties=1 deep= programs=0 split=1 stream=NAME d= depth= kind= K= from=..]
The states are those of episodes: a first portion of rows, thinking, more rows with the own surprise on them, thinking again. Taught are the answers to unlabelled rows after every stage and, every ``rate`` steps, what M chance
graphs would lose on this problem when they are solved (evidence.py). ``within``: weight of the errors of these forecasts AFTER the mean of the problem is taken off, the only part that can choose a graph (F82);
``library``: record of choice.py; half of the graphs then come from it, a quarter are such graphs rewritten from some node on, and the looks tell what choosing from it by the forecasts is worth. ``early``: so many steps with 128 rows first. Nothing here is deployed; judged is what the state knows: its direct answers, and its forecasts from the own state against a donor's."""
import json
import math
import os
import random
import sys
import time

import torch

from swm2.v3gpu import contract, episode as E, graph as G, keyed as KE, programs as PR, records as RD, teach as T, workspace as WS, worlds as W
from evidence import donors, losses, pair

BUD = E.Budget(work=1e9, labels=128, rounds=8, how="solve")


def stages(agent, env, key, ns, asked, cards=0):
    """Rows bought in portions ``ns``, a stage of thought after each. -> outputs of all stages, the state"""
    s = E.begin(agent, env, BUD, key)
    out = []
    for j, n in enumerate(ns):
        if j or n != env.first:
            old, s.n = s.n, torch.full_like(s.n, n)
            X, y, on = env.rows(s.n)
            fresh = torch.arange(n, device=env.dev)[None] >= old[:, None]
            miss = torch.full(y.shape, torch.nan, device=env.dev)
            with E._amp(s):
                e = agent.label(X, y, miss)
                s.E = torch.where(fresh[..., None], e, torch.nn.functional.pad(s.E, (0, 0, 0, n - s.E.shape[1])).to(e.dtype))
        out.append(E.think(agent, env, BUD, s, E.Intervention(), asked, cards))
        s.round += 1
    return out, s


class Library:
    """Graphs for all problems with what each lost on the problems of the looks, with starts nobody has seen (choice.py)."""

    def __init__(self, name):
        d = RD.load(f"v3_choice_{name}")
        self.graphs, self.tables, self.ranking = G.parse(d["library"]).to("cuda"), {k: v.float().cuda() for k, v in d["tables"].items()}, {int(k): v.cuda() for k, v in d["ranking"].items()}

    def draw(self, key, M):
        """M candidates a problem: half from the library, a quarter of its graphs rewritten from some node on, the rest by chance."""
        B, a, b = len(key), M // 2, M // 4
        some = KE.uniform(key, "of the library", len(self.graphs)).argsort(1)[:, :a + b]
        k1, k2 = KE.sub(KE.mix(key + KE.phase("rewrite")), b), KE.sub(KE.mix(key + KE.phase("by chance")), M - a - b)
        parts = [self.graphs.pick(some[:, :a].flatten()), G.randomly(k1, name="rewrite", base=self.graphs.pick(some[:, a:].flatten()), cut=KE.integers(k1, "cut", G.N)), G.randomly(k2, name="lesson")]
        at, j = 0, []
        for m in (a, b, M - a - b):
            j.append(at + torch.arange(B * m, device=key.device).view(B, m))
            at += B * m
        return G.Graphs.cat(parts).pick(torch.cat(j, 1).flatten())

    def judge(self, cell, first, said):
        """said [B, graphs]: forecasts. -> loss of the graph chosen by them, of the best fixed one, of the limit, and the mean over the library, all by the second starts"""
        t, n = self.tables[cell][:, first:first + len(said)], int(cell.split()[1])
        at = lambda j: t[1].gather(1, j[:, None])[:, 0]
        return at(said.argmin(1)), at(self.ranking[n].argmin().expand(len(said))), at(t[0].argmin(1)), t[1].mean(1)


@torch.no_grad()
def look(agent, families, seed, B=128, batches=4, M=32, lib=None, ties=True):
    res = {}
    for n in (8, 32, 128):
        r = {}
        for i in range(batches):
            key, w, env, _ = T.problems(f"evidence {seed} {i}", B, families, ties=ties)
            judge, away = W.Judge(w, 256), donors(env.k)
            with torch.autocast("cuda", torch.bfloat16):
                q = agent.rows(judge.X)
            out, s = stages(agent, env, key, [8 * 2 ** j for j in range(int(math.log2(n // 8)) + 1)], q)
            r.setdefault("direct", []).append(judge.loss(out[-1].direct))
            r.setdefault("even odds", []).append(torch.log(env.k.float()))
            r.setdefault("fam", []).append(w.fam)
            if agent.cfg.get("cards"):
                c = G.randomly(KE.sub(KE.mix(key + KE.phase("cards")), M), name="cards")
                t = losses(c, env, s.n, key, judge, M).clamp(max=T.CAP) - torch.log(env.k.float())[:, None]
                with torch.autocast("cuda", torch.bfloat16):
                    a = agent.card(agent.writer.encode(c)[1]).view(B, M, -1).float()
                every = torch.arange(B, device=env.dev)
                for k, j in (("forecast error", every), ("forecast error, foreign state", away)):
                    z = s.pick(j)
                    z.n, z.work, z.alive = s.n, s.work, torch.ones_like(s.alive)
                    f = E.think(agent, env, BUD, z, E.Intervention(), a, M).cards[..., 0]
                    r.setdefault(k, []).append(((f - t) ** 2).mean(1))
                    r.setdefault(k.replace("error", "order"), []).append(torch.stack([torch.corrcoef(torch.stack([x.argsort().argsort().float(), v.argsort().argsort().float()]))[0, 1] for x, v in zip(f, t)]))
                r.setdefault("spread of losses", []).append((t - t.mean()).square().mean(1))
                if lib:                                                                      # one graph of the library chosen by the forecasts of the own state, and by those of a donor's
                    L, cell = len(lib.graphs), f"{'known' if families == W.TRAIN else 'new'} {n}"
                    with torch.autocast("cuda", torch.bfloat16):
                        a = agent.card(agent.writer.encode(lib.graphs)[1])[None].expand(B, -1, -1).float()
                    for k, j in (("", every), (", foreign state", away)):
                        z = s.pick(j)
                        z.n, z.work, z.alive = s.n, s.work, torch.ones_like(s.alive)
                        f = E.think(agent, env, BUD, z, E.Intervention(), a, L).cards[..., 0]
                        for w_, v in zip((f"chosen{k}", "fixed", "limit", "library mean"), lib.judge(cell, i * B, f)):
                            if not k or w_.startswith("chosen"):
                                r.setdefault(w_, []).append(v)
        r = {k: torch.cat(v) for k, v in r.items()}
        o = {k: round(float(v.float().mean()), 4) for k, v in r.items() if k != "fam"}
        o["below even odds"] = pair(r["even odds"], r["direct"])
        if "forecast error" in r:
            o["cost of a foreign state"] = pair(r["forecast error, foreign state"], r["forecast error"])
        if "chosen" in r:
            o["choice against the fixed graph"], o["choice, cost of a foreign state"] = pair(r["fixed"], r["chosen"]), pair(r["chosen, foreign state"], r["chosen"])
        o["by family"] = {f: round(float(r["direct"][r["fam"] == j].mean()), 3) for j, f in enumerate(families) if (r["fam"] == j).any()}
        res[str(n)] = o
    return res


if __name__ == "__main__":
    contract.check()
    name, seed, kw = sys.argv[1], int(sys.argv[2]), dict(a.split("=", 1) for a in sys.argv[3:])
    num = lambda k, v: type(v)(float(kw.pop(k, v)))
    steps, B, q, lr, every, warm, rate, M = num("steps", 20000), num("B", 256), num("q", 64), num("lr", 4e-4), num("every", 2000), num("warm", 300), num("rate", 4), num("M", 12)
    within, early, src, libname = num("within", 0.0), num("early", 0), kw.pop("from", None), kw.pop("library", None)
    lib, ties = Library(libname) if libname else None, bool(num("ties", 1))                    # ties=0: repaired worlds (worlds.py)
    if lib and not ties:
        raise SystemExit("the library was judged on the old worlds")
    programs = num("programs", 0.0)                                                          # share of the practice problems whose mechanism is a random program (programs.py); they are always repaired worlds
    if programs and ties:
        raise SystemExit("programs need ties=0")
    stream = kw.pop("stream", name)                                                          # runs with the same stream and seed meet the same problems, portions of rows and depths
    split = num("split", 1)                                                                  # a step in so many parts, one after the other: the same gradient in less memory
    if split > 1 and rate:
        raise SystemExit("split is for reading alone (rate=0)")
    deep = [int(x) for x in kw.pop("deep", "").split(",") if x]                              # as many passes, drawn anew for every step (only where passes share their weights)
    gb = num("gb", 9)
    model = {k: v if k == "kind" else int(v) for k, v in {"cards": 1, **kw}.items()}
    if deep and model.get("kind", "shared") != "shared":
        raise SystemExit("only a shared core can think longer than it was built for")
    print("card", RD.cap(gb), "GB", flush=True)
    torch.manual_seed(seed)
    agent = WS.Investigator(**model).cuda()
    if src:
        agent.load_state_dict(RD.load(src)["m"])
    use = ("rows", "net", "slots", "gates", "answer", "now", "surprise", "card", "rate", "writer.op", "writer.slot", "writer.reg", "writer.arg", "writer.round")
    par, t0 = [p for k, p in agent.named_parameters() if k.startswith(use)], time.time()
    o = torch.optim.AdamW(par, lr=lr, betas=(0.9, 0.98), weight_decay=0.02, fused=True)
    conf = json.loads(json.dumps(dict(name=name, seed=seed, model=agent.cfg, steps=steps, B=B, q=q, lr=lr, rate=rate, M=M, **(dict(within=within, early=early, library=libname) if within or early or lib else {}), **({} if ties else dict(ties=False)), **(dict(deep=deep) if deep else {}), **(dict(stream=stream) if stream != name else {}), **(dict(programs=programs) if programs else {}), start=src, params=sum(p.numel() for p in par))))
    print(json.dumps(conf), flush=True)
    half, first, spent, log, hist = f"v3_{name}_half", 0, 0.0, [], []
    if os.path.exists(f"{RD.RUNS}/{half}.pt"):
        d = RD.load(half)
        if d["conf"] != conf:
            raise SystemExit("the unfinished run had other settings")
        agent.load_state_dict(d["m"])
        o.load_state_dict(d["o"])
        first, spent, log = d["s"], d["spent"], d["log"]
        print("goes on at", first, flush=True)
    keep = lambda: RD.keep(half, dict(conf=conf, m=agent.state_dict(), o=o.state_dict(), s=s + 1, spent=spent + time.time() - t0, log=log))
    for s in range(first, steps):
        r = random.Random(f"read {stream} {seed} {s}")
        for g in o.param_groups:
            g["lr"] = lr * min(1, (s + 1) / warm) * (0.05 + 0.95 * (0.5 + 0.5 * math.cos(math.pi * s / steps)))
        a = r.choice((8, 8, 16, 32, 64, 128))
        if deep:
            agent.depth = r.choice(deep)
        ns = [a * 2 ** j for j in range(r.randint(1, 3)) if a * 2 ** j <= 128] if s >= early else [128]
        key, w, env, judge = T.problems(f"read {stream} {seed} {s}", B, W.TRAIN, q=q, ties=ties) if not programs else PR.problems(f"read {stream} {seed} {s}", B, programs, q=q)
        o.zero_grad()
        said = []
        for i in torch.arange(B, device="cuda").chunk(split) if split > 1 else ():
            with torch.autocast("cuda", torch.bfloat16):
                asked = agent.rows(judge.X[i])
            out, _ = stages(agent, env.pick(i), key[i], ns, asked, 0)
            (torch.stack([-x.direct.gather(2, judge.y[i][..., None]).mean() for x in out]).mean() * len(i) / B).backward()
            said.append(-out[-1].direct.detach().gather(2, judge.y[i][..., None])[..., 0].mean(1))
        if split == 1:
            with torch.autocast("cuda", torch.bfloat16):
                asked, cards = agent.rows(judge.X), 0
                if rate and s % rate == 0:
                    c = lib.draw(key, M) if lib else G.randomly(KE.sub(key, M), name="lesson")
                    asked, cards = torch.cat([asked, agent.card(agent.writer.encode(c)[1]).view(B, M, -1)], 1), M
        else:
            cards = 0
        out, st = stages(agent, env, key, ns, asked, cards) if split == 1 else (None, None)
        l = {} if split > 1 else {"direct": torch.stack([-x.direct.gather(2, judge.y[..., None]).mean() for x in out]).mean()}
        if cards:
            t = losses(c, env, st.n, key, judge, M, chunk=256).clamp(max=T.CAP) - torch.log(env.k.float())[:, None]
            l["rating"] = torch.nn.functional.smooth_l1_loss(out[-1].cards[..., 0], t, beta=0.1)
            if within:
                f_, t_ = out[-1].cards[..., 0] - out[-1].cards[..., 0].mean(1, keepdim=True), t - t.mean(1, keepdim=True)
                l["within"] = within * torch.nn.functional.smooth_l1_loss(f_, t_, beta=0.1)
                inside = (f_.detach() - t_).square().mean() / t_.square().mean()
            err = (out[-1].cards[..., 0].detach() - t).square().mean() / (t - t.mean()).square().mean()
        if split == 1:
            sum(l.values()).backward()
        gn = torch.nn.utils.clip_grad_norm_(par, 1.0)
        if torch.isfinite(gn):
            o.step()
        at = torch.cat(said) if split > 1 else -out[-1].direct.detach().gather(2, judge.y[..., None])[..., 0].mean(1)
        hist.append({f"direct {ns[-1]}": at[:B - round(B * programs)].mean(), **({f"program {ns[-1]}": at[B - round(B * programs):].mean()} if programs else {}), "norm": gn, **({"error": err} if cards else {}), **({f"within {ns[-1]}": inside} if cards and within else {})})
        if s % 250 == 249 or s == first + 19:
            h = hist[-250:]
            print(s + 1, {k: round(float(torch.stack([v[k] for v in h if k in v]).mean()), 4) for k in sorted({x for v in h for x in v}, key=lambda x: (len(x), x))}, round(spent + time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
            hist = hist[-250:]
        if s % every == every - 1 or s == steps - 1:
            keep()
            agent.depth = agent.cfg["depth"]
            log.append(dict(step=s + 1, seconds=round(spent + time.time() - t0), known=look(agent, W.TRAIN, 1, lib=lib, ties=ties), new=look(agent, W.DEVELOP, 1, lib=lib, ties=ties)))
            print(json.dumps(log[-1]), flush=True)
            keep()
    RD.save(f"v3_read_{name}", dict(conf=conf, log=log, seconds=round(spent + time.time() - t0), complete=True))
    RD.keep(f"v3_read_{name}", dict(m={k: v.cpu() for k, v in agent.state_dict().items()}, cfg=agent.cfg))
    os.remove(f"{RD.RUNS}/{half}.pt")
