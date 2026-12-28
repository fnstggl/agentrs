"""The investigator learns to tell which children are worth a training, from histories of research on practice problems (field.py).
python scout.py NAME SEED FIELD [steps=4000 B=48 M=48 n=128 lr=2e-4 every=500 hear=all from=v3_rank0_1000 d= depth= kind=]
It reads ``n`` held rows with their labels and every trained graph as one token: what the graph is, how it scored, which rows it got wrong. Unpaid children are questions; the answer is how much more or less than the present best
they will lose. ``hear``: all | scores (no errors by row) | rows (no outcomes) | notes (no rows) | nothing (only the child, its parent and the cut: what practice alone teaches; a policy of its own, trained like the others).
Judged offline on 128 known and 128 new problems: from a pool of 96 trained children ``m`` are picked, the best of notes and picked by held score is kept, its private loss counts. Against chance, the closed-form solve,
a donor's notes and rows, and the limit (picked by private loss)."""
import glob
import json
import math
import os
import random
import sys
import time
from types import SimpleNamespace

import torch

from swm2.v3gpu import contract, graph as G, keyed as KE, records as RD, workspace as WS
from evidence import donors, pair

HEAR = dict(all={}, scores=dict(errors=False), rows=dict(heard=False), notes=dict(rows=False), nothing=dict(rows=False, heard=False))
FI = ("op", "a", "b", "c", "slot", "rounds", "nv", "ns")


class Field:
    """Histories on the card. ``first``: how many graphs were trained before the first pool."""

    def __init__(self, name, part, most=10 ** 9):
        ps = json.load(open(f"{RD.RUNS}/v3_field_{name}.json"))["pieces"][part] if os.path.exists(f"{RD.RUNS}/v3_field_{name}.json") else [f"v3_field_{name}_{part}_{i}" for i in range(len(glob.glob(f"{RD.RUNS}/v3_field_{name}_{part}_*.pt")))]
        ds = [RD.load(p) for p in ps[:most]]
        self.d = {k: torch.cat([x[k] for x in ds]).cuda() for k in ds[0]}
        self.B, self.N = self.d["held"].shape
        self.first = int((self.d["parent"][0] < 0).sum())
        self.classes = torch.arange(WS.C, device="cuda")[None] < self.d["k"][:, None]

    def graphs(self, b, j):
        """Graphs j [B', m] of the problems b [B'], flat"""
        return G.Graphs(**{f: self.d[f][b[:, None], j].flatten(0, 1).long() for f in FI})

    def batch(self, b, seen, kids, rows, swap=None, from_=None):
        """What ``study`` needs. ``seen`` [B', N] mask of the notes; kids [B', m]; rows [B', n]; ``swap`` [B', C]: another naming of the classes; ``from_`` [B']: rows and outcomes of these problems instead (the graphs stay the own)."""
        d, o, k = self.d, b if from_ is None else from_, b[:, None]
        G_ = int(seen.sum(1).max())
        js = (~seen).float().argsort(dim=1, stable=True)[:, :G_]                             # places of the notes, in their order
        on = seen.gather(1, js)
        y = d["y"][o[:, None], rows].long()
        said = d["said"][o[:, None, None], js[:, :, None], rows[:, None]]
        if swap is not None:
            y = swap.gather(1, y)
            said = torch.full_like(said, -20).scatter(3, swap[:, None, None].expand_as(said), said)
        back = torch.full((len(b), self.N), -1, device=js.device).scatter(1, js, torch.arange(G_, device=js.device).expand(len(b), -1))
        back = torch.where(seen, back, -1)
        new = lambda p: torch.where(p >= 0, back.gather(1, p.clamp(min=0).long()), -1)
        return dict(X=d["X"][o[:, None], rows].float(), y=y, k=d["k"][o],
                    notes=SimpleNamespace(g=self.graphs(b, js), held=d["held"][o[:, None], js], said=said, parent=new(d["parent"][k, js]), flops=d["flops"][k, js], on=on),
                    kids=SimpleNamespace(g=self.graphs(b, kids), parent=new(d["parent"][k, kids]), cut=d["cut"][k, kids].long(), flops=d["flops"][k, kids]))


def forecast(agent, x, hear, depth=None):
    with torch.autocast("cuda", torch.bfloat16):
        for v in (x["notes"], x["kids"]):
            if not hasattr(v, "whole"):
                w = agent.writer.encode(v.g)[1]
                v.whole = w.view(len(x["y"]), -1, w.shape[1])
        return agent.study(x["X"], x["y"], x["k"], x["notes"], x["kids"], depth, **HEAR[hear])


def seen_at(F, B, t, kids):
    """Everything trained before pool t (1, 2, ..): [B, N]"""
    return (torch.arange(F.N, device="cuda") < F.first + (t - 1) * kids).expand(B, -1)


@torch.no_grad()
def judge(agent, F, hear, n, kids=96, ms=(12, 24), B=32):
    """Picks from pools that are already paid. -> {pool: {m: {who: private loss after the pick}}}"""
    out, d = {}, F.d
    for t in range(1, (F.N - F.first) // kids + 1):
        pool = F.first + (t - 1) * kids + torch.arange(kids, device="cuda")
        s = {k: [] for k in ("own", "foreign")}
        for a in range(0, F.B, B):
            b = torch.arange(a, min(a + B, F.B), device="cuda")
            rows = torch.arange(n, device="cuda").expand(len(b), -1)
            for k in s:
                x = F.batch(b, seen_at(F, len(b), t, kids), pool.expand(len(b), -1), rows, from_=donors(d["k"])[b] if k == "foreign" else None)
                f = forecast(agent, x, hear)
                s[k].append(f[..., 0])
        h, l = d["held"], d["loss"]
        old = seen_at(F, F.B, t, kids)
        hold = h.masked_fill(~old, -1e9)
        start = l.gather(1, hold.argmax(1)[:, None])[:, 0]
        hp, lp = h[:, pool], l[:, pool]
        u = KE.uniform(KE.keys("pick", F.B), "chance", kids)
        who = {"investigator": -torch.cat(s["own"]), "foreign notes": -torch.cat(s["foreign"]), "chance": u, "solve": d["screen"][:, pool], "parent's score": h.gather(1, d["parent"][:, pool].long()), "limit": -lp}
        f = -who["investigator"]
        c = lambda v: v - v.mean(1, keepdim=True)
        T = ((lp - start[:, None]) / WS.GAIN).clamp(-6, 1.5)
        r = dict(start=start, error=((c(f) - c(T)) ** 2).mean(1) / (c(T) ** 2).mean().clamp(min=1e-6), order=torch.stack([torch.corrcoef(torch.stack([x.argsort().argsort().float(), y.argsort().argsort().float()]))[0, 1] for x, y in zip(f, lp)]))
        for m in ms:
            for k, v in who.items():
                j = v.topk(m, 1).indices
                hj = torch.cat([hold, hp.gather(1, j)], 1)
                r[f"{m} {k}"] = torch.cat([l, lp.gather(1, j)], 1).gather(1, hj.argmax(1)[:, None])[:, 0]
        r["all"] = torch.cat([l, lp], 1).gather(1, torch.cat([hold, hp], 1).argmax(1)[:, None])[:, 0]
        out[t] = r
    return out


def table(o, ms=(12, 24)):
    r = {k: torch.stack([o[t][k] for t in o]).mean(0) for k in o[1]}                         # both pools of a problem together: the problem is the unit
    return dict(loss={k: round(float(v.mean()), 4) for k, v in r.items()},
                gain={f"{m}, over {k}": pair(r[f"{m} {k}"], r[f"{m} investigator"]) for m in ms for k in ("chance", "solve", "foreign notes")}, limit={m: pair(r[f"{m} chance"], r[f"{m} limit"]) for m in ms})


if __name__ == "__main__":
    contract.check()
    name, seed, field, kw = sys.argv[1], int(sys.argv[2]), sys.argv[3], dict(a.split("=", 1) for a in sys.argv[4:])
    num = lambda k, v: type(v)(float(kw.pop(k, v)))
    steps, B, M, n, lr, every, hear, src, kids, listw = num("steps", 4000), num("B", 48), num("M", 48), num("n", 128), num("lr", 2e-4), num("every", 500), kw.pop("hear", "all"), kw.pop("from", "v3_rank0_1000"), num("kids", 96), num("listwise", 0.5)
    print("card", RD.cap(num("gb", 9)), "GB", flush=True)
    torch.manual_seed(seed)
    start = RD.load(src) if src != "none" else {}
    cfg = {**(start.get("cfg") or start.get("conf", {}).get("model", {})), **{k: v if k == "kind" else int(v) for k, v in kw.items()}, "cards": True, "notes": True}
    agent = WS.Investigator(**cfg).cuda()
    if src != "none":
        miss = agent.load_state_dict(start["m"], strict=False)
        assert not miss.unexpected_keys and all(k.split(".")[0] in ("note", "sign", "kin", "scene", "child", "gain") for k in miss.missing_keys), miss
    use = ("rows", "net", "slots", "gates", "surprise", "now", "mine", "note", "sign", "kin", "scene", "child", "gain", "writer.op", "writer.slot", "writer.reg", "writer.arg", "writer.round")
    par = [p for k, p in agent.named_parameters() if k.startswith(use)]
    o = torch.optim.AdamW(par, lr=lr, betas=(0.9, 0.98), weight_decay=0.05, fused=True)
    F, test = Field(field, "practice"), {p: Field(field, p) for p in ("known", "new")}
    conf = json.loads(json.dumps(dict(name=name, seed=seed, field=field, model=agent.cfg, steps=steps, B=B, M=M, n=n, lr=lr, hear=hear, start=src, listwise=listw, problems=F.B, params=sum(p.numel() for p in par))))
    print(json.dumps(conf), flush=True)
    half, first, spent, log, hist, t0 = f"v3_{name}_half", 0, 0.0, [], [], time.time()
    if os.path.exists(f"{RD.RUNS}/{half}.pt"):
        d = RD.load(half)
        if d["conf"] != conf:
            raise SystemExit("the unfinished run had other settings")
        agent.load_state_dict(d["m"])
        o.load_state_dict(d["o"])
        first, spent, log = d["s"], d["spent"], d["log"]
        print("goes on at", first, flush=True)
    keep = lambda: RD.keep(half, dict(conf=conf, m=agent.state_dict(), o=o.state_dict(), s=s + 1, spent=spent + time.time() - t0, log=log))
    pools = (F.N - F.first) // kids
    for s in range(first, steps):
        r, gen = random.Random(f"scout {name} {seed} {s}"), torch.Generator("cuda").manual_seed(seed * 10 ** 7 + s)
        for g in o.param_groups:
            g["lr"] = lr * min(1, (s + 1) / 200) * (0.05 + 0.95 * (0.5 + 0.5 * math.cos(math.pi * s / steps)))
        rnd = lambda *z: torch.rand(*z, device="cuda", generator=gen)
        b, t = rnd(F.B).argsort()[:B], r.randint(1, pools)
        j = F.first + (t - 1) * kids + rnd(B, kids).argsort(1)[:, :M]
        seen = seen_at(F, B, t, kids) & (rnd(B, F.N) > rnd(B, 1) * 0.6)                      # some notes are lost; parents stay
        seen = seen.scatter(1, F.d["parent"][b[:, None], j].long(), True)
        rows = rnd(B, F.d["y"].shape[1]).argsort(1)[:, :n]
        k = F.d["k"][b]
        swap = (rnd(B, WS.C) + 2.0 * (torch.arange(WS.C, device="cuda")[None] >= k[:, None])).argsort(1).argsort(1)
        f = forecast(agent, F.batch(b, seen, j, rows, swap), hear, r.choice((1, 2, 2, 3)))
        hold = F.d["held"][b].masked_fill(~seen, -1e9)
        inc = F.d["loss"][b].gather(1, hold.argmax(1)[:, None])
        T = ((F.d["loss"][b[:, None], j] - inc) / WS.GAIN).clamp(-6, 1.5)
        c = lambda v: v - v.mean(1, keepdim=True)
        l = {"level": torch.nn.functional.smooth_l1_loss(f[..., 0], T, beta=0.3), "within": torch.nn.functional.smooth_l1_loss(c(f[..., 0]), c(T), beta=0.3),
             "list": -listw * (torch.softmax(-T / 0.3, 1) * torch.log_softmax(-f[..., 0] / 0.3, 1)).sum(1).mean() * 0.3,
             "spread": (0.5 * ((f[..., 0].detach() - T) ** 2 * torch.exp(-2 * f[..., 1].clamp(-4, 3))).clamp(max=50) + f[..., 1].clamp(-4, 3)).mean() * 0.05}
        o.zero_grad()
        sum(l.values()).backward()
        gn = torch.nn.utils.clip_grad_norm_(par, 1.0)
        if torch.isfinite(gn):
            o.step()
        hist.append({"norm": gn, "error": (f[..., 0].detach() - T).square().mean() / (T - T.mean()).square().mean(), f"within {t}": (c(f[..., 0].detach()) - c(T)).square().mean() / c(T).square().mean(), "list": l["list"].detach()})
        if s % 100 == 99 or s == first + 19:
            print(s + 1, {k: round(float(torch.stack([v[k] for v in hist if k in v]).mean()), 4) for k in sorted({x for v in hist for x in v})}, round(spent + time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
            hist = []
        if s % every == every - 1 or s == steps - 1:
            log.append(dict(step=s + 1, seconds=round(spent + time.time() - t0), **{p: table(judge(agent, x, hear, n, kids, (kids // 8, kids // 4)), (kids // 8, kids // 4)) for p, x in test.items()}))
            print(json.dumps(log[-1]), flush=True)
            keep()
    RD.save(f"v3_scout_{name}", dict(conf=conf, log=log, seconds=round(spent + time.time() - t0), complete=True))
    RD.keep(f"v3_scout_{name}", dict(m={k: v.cpu() for k, v in agent.state_dict().items()}, cfg=agent.cfg, hear=hear, n=n))
    os.remove(f"{RD.RUNS}/{half}.pt")
