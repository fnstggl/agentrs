"""Trains the integrated investigator through ``research_episode``. Interrupted runs go on exactly.
python train.py NAME SEED [steps=.. B=.. lr=.. q=.. phase=script|own  every=.. from=RECORD  d= depth= kind= K= ..]
phase=script: the kinds of actions follow written sequences (excellent experience first), everything else is learned. phase=own: the investigator chooses, values of actions from forks."""
import json
import math
import os
import random
import sys
import time

import torch

from swm2.v3gpu import contract, episode as E, keyed as KE, records as RD, rivals as RV, teach as T, workspace as WS, worlds as W

SCRIPTS = (("observe",) * 4 + ("deploy",), ("observe", "observe", "probe", "revise", "probe"), ("observe", "observe", "observe", "revise", "probe", "revise", "probe"), ("probe", "revise", "observe", "observe", "probe", "revise", "probe"),
           ("observe", "observe", "observe", "observe", "probe", "revise", "probe"), ("observe", "observe", "observe", "observe", "revise", "probe", "revise"), ("observe", "observe", "observe", "observe", "probe", "revise", "probe", "revise"))
FULL = SCRIPTS[4]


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
        d = torch.stack([t.out.direct for t in tr])[-1] if tr[-1].out.direct is not None else None
        out.append(dict(loss=r.loss, work=r.work, n=art.n.float(), rounds=torch.stack([t.alive for t in tr]).sum(0).float(), direct=judge.loss(d), chance=torch.log(env.k.float()), fam=w.fam,
                        **{f"act {a}": torch.stack([(t.act == j) & t.alive for t in tr[1:]]).sum(0).float() for a, j in E.A.items()}))
    return {k: torch.cat([o[k] for o in out]) for k in out[0]}


@torch.no_grad()
def rivals(families, seed, B=64, batches=3, budget=None, q=256, unseal=False):
    out = []
    for i in range(batches):
        b = budget or E.Budget()
        key, w, env, _ = T.problems(f"measure {seed} {i}", B, families, unseal=unseal)
        judge, r = W.Judge(w, q), {}
        for name, a in (("dense", RV.fixed(env, RV.usual(["dense"]), b, key)), ("linear", RV.fixed(env, RV.usual(["linear"]), b, key)), ("usual", RV.search(env, b, key, "usual")[0]), ("chance graphs", RV.search(env, b, key)[0]),
                        ("chance graphs, halving", RV.search(env, b, key, halving=True)[0])):
            r[name] = E.deploy(a, env, b, key, judge).loss
        out.append(r)
    return {k: torch.cat([o[k] for o in out]) for k in out[0]}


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
    phase, src = kw.pop("phase", "script"), kw.pop("from", None)
    model = {k: v if k == "kind" else int(v) for k, v in kw.items()}
    print("card", RD.cap(8), "GB", flush=True)
    torch.manual_seed(seed)
    agent = WS.Investigator(**model).cuda()
    if src:
        agent.load_state_dict(RD.load(src)["m"])
    par, t0 = [p for p in agent.parameters() if p.requires_grad], time.time()
    o = torch.optim.AdamW(par, lr=lr, betas=(0.9, 0.98), weight_decay=0.02, fused=True)
    conf = json.loads(json.dumps(dict(name=name, seed=seed, model=agent.cfg, steps=steps, B=B, q=q, lr=lr, final=final, phase=phase, start=src, params=sum(p.numel() for p in par))))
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
    base = {k: rivals(f, 1) for k, f in (("known", W.TRAIN), ("new", W.DEVELOP))}
    print("rivals", {k: short(v) for k, v in base.items()}, round(time.time() - t0), "s", flush=True)
    for s in range(first, steps):
        r = random.Random(f"{name} {seed} {s}")
        for g in o.param_groups:
            g["lr"] = lr * min(1, (s + 1) / warm) * (0.05 + 0.95 * (0.5 + 0.5 * math.cos(math.pi * s / steps)))
        key, w, env, judge = T.problems(f"train {name} {seed} {s}", B, W.TRAIN, q=q)
        bud = E.Budget(work=math.exp(r.uniform(math.log(40000), math.log(160000))))
        pol = E.Script(*r.choice(SCRIPTS)) if phase == "script" or r.random() < 0.25 else E.Learned()
        art, tr, st = E.research_episode(agent, env, bud, key, policy=pol, questions=judge.X)
        l, x = T.graphs_and_belief(agent, tr, env, bud, st, judge, key, final, mem)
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
