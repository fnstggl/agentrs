"""Trains the integrated investigator through ``research_episode``. Interrupted runs go on exactly.
python train.py NAME SEED [steps=.. B=.. lr=.. q=.. phase=lessons|script|own  every=.. from=RECORD  archive=NAME  share=..  d= depth= kind= K= ..]
phase=lessons: no trials at all; the writer is taught what search over the same language found on practice problems (archive.py), the trunk to read. Its result is also the trained blind proposer.
phase=script: the kinds of actions follow written sequences (excellent experience first), everything else is learned. phase=own: the investigator chooses, values of actions from forks."""
import hashlib
import json
import math
import os
import random
import sys
import time

import torch

from swm2.v3gpu import contract, episode as E, graph as G, keyed as KE, records as RD, rivals as RV, teach as T, workspace as WS, worlds as W

SCRIPTS = (("observe",) * 4 + ("deploy",), ("observe", "observe", "probe", "revise", "probe"), ("observe", "observe", "observe", "revise", "probe", "revise", "probe"), ("probe", "revise", "observe", "observe", "probe", "revise", "probe"),
           ("observe", "observe", "observe", "observe", "probe", "revise", "probe"), ("observe", "observe", "observe", "observe", "revise", "probe", "revise"), ("observe", "observe", "observe", "observe", "probe", "revise", "probe", "revise"))
FULL = SCRIPTS[4]
LESSONS = tuple(("observe",) * j + ("revise",) + ("deploy",) for j in range(5)) + (("observe", "revise", "observe", "observe", "revise", "observe", "revise"), ("observe", "observe", "think", "observe", "observe", "revise", "deploy"))


class Archive:
    """What searchers found on practice problems: all on the card."""

    def __init__(self, name):
        r = json.load(open(f"{RD.RUNS}/v3_archive_{name}.json"))
        d = [RD.load(f"v3_archive_{name}_{r['seed']}_{i}") for i in range(r["shards"])]
        self.key, self.loss, self.work, self.m = torch.cat([KE.keys(x["seed"], r["B"]) for x in d]), torch.cat([x["loss"] for x in d]).cuda(), r["work"], d[0]["loss"].shape[1]
        self.graphs = {f: torch.cat([x["graphs"][f] for x in d]).cuda() for f in G.Graphs.F}

    def take(self, i):
        j = (i[:, None] * self.m + torch.arange(self.m, device=i.device)).flatten()
        return G.Graphs(**{f: v[j].long() for f, v in self.graphs.items()}), self.loss[i]


@torch.no_grad()
def proposed(agent, families, seed, B=48, batches=2, n=128, q=256):
    """The writer as a proposer without trials: its candidates against chance graphs in the same search and at the same purse; the same candidates given to the next problem."""
    out = []
    for i in range(batches):
        b = E.Budget(labels=n)
        key, w, env, _ = T.problems(f"proposed {seed} {i}", B, families)
        judge = W.Judge(w, q)
        g, paid = RV.proposals(agent, env, b, key, ("observe",) * int(math.log2(n // 8)) + ("revise",))
        m = len(g) // B
        prob = torch.arange(B, device=env.dev).repeat_interleave(m)
        away = g.pick((torch.arange(B, device=env.dev).roll(1)[:, None] * m + torch.arange(m, device=env.dev)).flatten())
        r = {}
        for k, (h, p) in {"own": (g, paid), "foreign": (away, paid), "chance": (None, 0.0)}.items():
            a, c = RV.search(env, b, key, given=h, paid=p)
            r[k], r[k + " tried"] = E.deploy(a, env, b, key, judge).loss, c.float()
            r[k + " mixed"] = RV.search(env, b, key, given=h, paid=p, judge=judge)[0]
        few = g.pick((torch.arange(B, device=env.dev)[:, None] * m + torch.arange(8, device=env.dev)).flatten())
        p8 = prob.view(B, m)[:, :8].flatten()
        a = RV.fixed(env.pick(p8), few, b, key[p8])
        r["mean of written"] = torch.nan_to_num(E.deploy(a, env, b, KE.sub(key, 8), judge, p8).loss, nan=3).clamp(max=3).view(B, 8).mean(1)
        r["different"] = torch.tensor([len({G.canon(g.text(j * m + x)) for x in range(16)}) / 16 for j in range(B)])
        out.append(r)
    return {k: torch.cat([o[k] for o in out]) for k in out[0]}


@torch.no_grad()
def measure(agent, policy, families, seed, B=64, batches=3, budget=None, q=256, iv=None, unseal=False):
    """Private loss of the deployed learner and of its rivals on the same problems."""
    out = []
    for i in range(batches):
        b = budget or E.Budget()
        key, w, env, _ = T.problems(f"measure {seed} {i}", B, families, unseal=unseal)
        judge = W.Judge(w, q)
        art, tr, s = E.research_episode(agent, env, b, key, iv, policy=policy, questions=judge.X)
        r = E.deploy(art, env, b, key, judge)
        m = E.deploy_together(E.together(agent, s, tr[-1].out.belief), env, b, key, judge)
        d = torch.stack([t.out.direct for t in tr])[-1] if tr[-1].out.direct is not None else None
        out.append(dict(loss=r.loss, mixture=m.loss, equal=m.equal, work=r.work, n=art.n.float(), rounds=torch.stack([t.alive for t in tr]).sum(0).float(), direct=judge.loss(d), chance=torch.log(env.k.float()), fam=w.fam,
                        **{f"act {a}": torch.stack([(t.act == j) & t.alive for t in tr[1:]]).sum(0).float() for a, j in E.A.items()}))
    return {k: torch.cat([o[k] for o in out]) for k in out[0]}


@torch.no_grad()
def rivals(families, seed, B=64, batches=3, budget=None, q=256, unseal=False):
    """Kept on disk: the same problems, purse and code give the same rivals."""
    used = "".join(open(os.path.join(RD.HERE, f)).read() for f in ("graph.py", "keyed.py", "learn.py", "rivals.py", "worlds.py"))
    f = "v3_rivals_" + hashlib.sha256(json.dumps([families, seed, B, batches, vars(budget or E.Budget()), q, used], default=str).encode()).hexdigest()[:16]
    if os.path.exists(f"{RD.RUNS}/{f}.pt"):
        return {k: v.cuda() for k, v in RD.load(f).items()}
    out = []
    for i in range(batches):
        b = budget or E.Budget()
        key, w, env, _ = T.problems(f"measure {seed} {i}", B, families, unseal=unseal)
        judge, r = W.Judge(w, q), {}
        for name, a in (("dense", RV.fixed(env, RV.usual(["dense"]), b, key)), ("linear", RV.fixed(env, RV.usual(["linear"]), b, key)), ("usual", RV.search(env, b, key, "usual")[0]), ("chance graphs", RV.search(env, b, key)[0]),
                        ("chance graphs, halving", RV.search(env, b, key, halving=True)[0])):
            r[name] = E.deploy(a, env, b, key, judge).loss
        r["usual, mixed"], r["chance graphs, mixed"] = RV.search(env, b, key, "usual", judge=judge)[0], RV.search(env, b, key, judge=judge)[0]
        out.append(r)
    RD.keep(f, {k: torch.cat([o[k] for o in out]).cpu() for k in out[0]})
    return {k: v.cuda() for k, v in RD.load(f).items()}


def short(d, fam=None, names=()):
    o = {k: round(float(v.nanmean()), 4) for k, v in d.items() if k != "fam"}
    if fam is not None:
        o["by family"] = {n: round(float(d["loss"][fam == j].mean()), 3) for j, n in enumerate(names) if (fam == j).any()}
    return o


if __name__ == "__main__":
    contract.check()
    name, seed, kw = sys.argv[1], int(sys.argv[2]), dict(a.split("=", 1) for a in sys.argv[3:])
    num = lambda k, v: type(v)(float(kw.pop(k, v)))
    steps, B, q, lr, every, warm, final = num("steps", 2000), num("B", 48), num("q", 64), num("lr", 3e-4), num("every", 250), num("warm", 200), num("final", 64)
    phase, src, arch, share = kw.pop("phase", "script"), kw.pop("from", None), kw.pop("archive", None), num("share", 0.0)
    model = {k: v if k == "kind" else int(v) for k, v in kw.items()}
    print("card", RD.cap(8), "GB", flush=True)
    torch.manual_seed(seed)
    agent = WS.Investigator(**model).cuda()
    if src:
        agent.load_state_dict(RD.load(src)["m"])
    par, t0 = [p for p in agent.parameters() if p.requires_grad], time.time()
    o = torch.optim.AdamW(par, lr=lr, betas=(0.9, 0.98), weight_decay=0.02, fused=True)
    conf = json.loads(json.dumps(dict(name=name, seed=seed, model=agent.cfg, steps=steps, B=B, q=q, lr=lr, final=final, phase=phase, start=src, archive=arch, share=share, params=sum(p.numel() for p in par))))
    print(json.dumps(conf), flush=True)
    half, first, spent, log, mem, hist = f"v3_{name}_half", 0, 0.0, [], {}, []
    if os.path.exists(f"{RD.RUNS}/{half}.pt"):
        d = RD.load(half)
        if d["conf"] != conf:
            raise SystemExit("the unfinished run had other settings")
        agent.load_state_dict(d["m"])
        o.load_state_dict(d["o"])
        first, spent, log, mem = d["s"], d["spent"], d["log"], {k: v.cuda() for k, v in d["mem"].items()}
        print("goes on at", first, flush=True)
    A = Archive(arch) if arch else None
    base = {k: rivals(f, 1) for k, f in (("known", W.TRAIN), ("new", W.DEVELOP))} if phase != "lessons" else {}
    print("rivals", {k: short(v) for k, v in base.items()}, round(time.time() - t0), "s", flush=True)
    for s in range(first, steps):
        r = random.Random(f"{name} {seed} {s}")
        for g in o.param_groups:
            g["lr"] = lr * min(1, (s + 1) / warm) * (0.05 + 0.95 * (0.5 + 0.5 * math.cos(math.pi * s / steps)))
        if phase == "lessons":
            i = torch.tensor(r.sample(range(len(A.key)), B // 2), device="cuda")
            key = torch.cat([A.key[i], KE.keys(f"train {name} {seed} {s}", B - len(i))])
            w = W.World(key, W.TRAIN, (0.0, 0.05, 0.1))
            env, judge = W.Public(w, name=f"evidence {s}"), W.Judge(w, q, f"practice {s}")
            _, tr, st = E.research_episode(agent, env, E.Budget(), KE.mix(key + KE.phase(("lesson", s))), E.Intervention(taught=True), policy=E.Script(*r.choice(LESSONS)), questions=judge.X)
            g, ls = A.take(i)
            l = dict(lesson=T.lesson(agent, tr, g, ls[..., int(st.n[0] >= 64)], s), trunk=torch.stack([-t.out.direct.gather(2, judge.y[..., None]).mean() for t in tr if bool(t.alive.any())]).mean())
            o.zero_grad()
            sum(T.WEIGHT[k] * v for k, v in l.items()).backward()
            gn = torch.nn.utils.clip_grad_norm_(par, 1.0)
            if torch.isfinite(gn):
                o.step()
            hist.append({**{k: v.detach() for k, v in l.items()}, "last": -tr[-1].out.direct.gather(2, judge.y[..., None]).mean().detach(), "norm": gn})
            if s % 100 == 99 or s == first + 4:
                h = hist[-100:]
                print(s + 1, {k: round(float(torch.stack([v[k] for v in h]).mean()), 3) for k in h[0]}, round(spent + time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
            if s % every == every - 1 or s == steps - 1:
                log.append(dict(step=s + 1, seconds=round(spent + time.time() - t0), **{f"{k} {n}": short(proposed(agent, f, 1, n=n)) for k, f in (("known", W.TRAIN), ("new", W.DEVELOP)) for n in (32, 128)}))
                print(json.dumps(log[-1]), flush=True)
                RD.keep(half, dict(conf=conf, m=agent.state_dict(), o=o.state_dict(), s=s + 1, spent=spent + time.time() - t0, log=log, mem={}))
            continue
        if A:                                                                                # half of the problems are known to a searcher: the writer is taught there, also when it revises after trials
            i = torch.tensor(r.sample(range(len(A.key)), B // 2), device="cuda")
            key = torch.cat([A.key[i], KE.keys(f"train {name} {seed} {s}", B - len(i))])
            w = W.World(key, W.TRAIN, (0.0, 0.05, 0.1))
            env, judge, key = W.Public(w, name=f"evidence {s}"), W.Judge(w, q, f"practice {s}"), KE.mix(key + KE.phase(("step", s)))
        else:
            key, w, env, judge = T.problems(f"train {name} {seed} {s}", B, W.TRAIN, q=q)
        bud = E.Budget(work=math.exp(r.uniform(math.log(40000), math.log(160000))))
        pol = E.Script(*r.choice(SCRIPTS)) if phase == "script" or r.random() < 0.25 else E.Learned()
        art, tr, st = E.research_episode(agent, env, bud, key, policy=pol, questions=judge.X)
        l, x = T.graphs_and_belief(agent, tr, env, bud, st, judge, key, final, mem, share)
        if A:
            g, ls = A.take(i)
            l["lesson"] = T.lesson(agent, tr, g, ls[..., int(st.n[0] >= 64)], s)
        o.zero_grad()
        sum(T.WEIGHT[k] * v for k, v in l.items()).backward()
        if phase == "own" and s % 2 == 0:
            key, w, env, judge = T.problems(f"fork {name} {seed} {s}", B // 2, W.TRAIN, q=q)
            f = T.actions(T.forks(agent, env, w, bud, key, judge, r.randint(1, 5), E.Learned()))
            if f:
                sum(T.WEIGHT[k] * v for k, v in f.items()).backward()
                l = {**l, **f}
        gn = torch.nn.utils.clip_grad_norm_(par, 1.0)
        if torch.isfinite(gn):
            o.step()
        hist.append({**{k: v.detach() for k, v in l.items()}, "best": x.table.min(1).values.mean(), "mean": x.table.mean(), "norm": gn, "keep": torch.stack([y.f["keep"].float().mean() for y in x.outs[1:]]).mean() if len(x.outs) > 1 else gn * 0})
        if s % 50 == 49 or s == first + 4:
            h = hist[-50:]
            print(s + 1, {k: round(float(torch.stack([v[k] for v in h if k in v]).mean()), 3) for k in sorted({a for v in h for a in v})}, round(spent + time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
        if s % every == every - 1 or s == steps - 1:
            pol = E.Script(*FULL) if phase == "script" else E.Learned(sure=True)
            j = {k: measure(agent, pol, f, 1) for k, f in (("known", W.TRAIN), ("new", W.DEVELOP))}
            log.append(dict(step=s + 1, seconds=round(spent + time.time() - t0), **{k: short(v, v["fam"], f) for (k, v), f in zip(j.items(), (W.TRAIN, W.DEVELOP))}))
            print(json.dumps(log[-1]), flush=True)
            RD.keep(half, dict(conf=conf, m=agent.state_dict(), o=o.state_dict(), s=s + 1, spent=spent + time.time() - t0, log=log, mem={k: v.cpu() for k, v in mem.items()}))
    RD.save(f"v3_train_{name}", dict(conf=conf, log=log, rivals={k: short(v) for k, v in base.items()}, seconds=round(spent + time.time() - t0), complete=True))
    RD.keep(f"v3_train_{name}", dict(m={k: v.cpu() for k, v in agent.state_dict().items()}, cfg=agent.cfg))
    os.remove(f"{RD.RUNS}/{half}.pt")
