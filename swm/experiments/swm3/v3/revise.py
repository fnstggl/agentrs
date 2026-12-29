"""A learned policy that revises what a donor taught (R000046/F93, R000047/F94). python revise.py NAME SEED [steps=3000 B=256 lr=3e-4 q=48 groups=12000 blind=0|1 every=500 warm=100 stream=NAME looks=256 from=READER d= ..]
World: relations.py. The learner is the recurrent core of all v3 rounds (workspace.py: width 384, four shared blocks, 64 slots). It is given the inputs of the first eight rows with their labels, of the lots on sale and of the
questions, and with every input the donor's forecast. An episode: read the eight rows; then buy lots, one after the other. BEFORE a lot is opened its labels are forecast; afterwards the rows enter with the learner's own error on them.
  answers   direct, from the state, at every stage
  worth     of stopping (minus the loss it expects) and of buying the next lot of either name (minus price and what is expected afterwards): learned from the stages of random purchases of practice episodes, never from questions of a test
blind=1: the trained twin. The same practice, purchases and inputs, but the labels of all rows after the first eight, and its errors on them, are never shown to it (its forecasts are trained all the same)."""
import json
import math
import os
import random
import sys
import time

import torch
from torch import nn

from swm2.v3gpu import contract, keyed as KE, records as RD, relations as RL, workspace as WS

F, L_, S_ = RL.FIRST, RL.LOT, RL.LOTS
USE = ("rows", "net", "slots", "gates", "answer", "now", "surprise")


class Reviser(nn.Module):
    def __init__(self, **cfg):
        super().__init__()
        self.core = WS.Investigator(**cfg)
        d = self.core.d
        self.stop, self.buy = (nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, 1)) for _ in range(2))
        for h in (self.stop, self.buy):
            nn.init.zeros_(h[2].weight), nn.init.zeros_(h[2].bias)

    def used(self):
        return [p for k, p in self.core.named_parameters() if k.startswith(USE)] + [*self.stop.parameters(), *self.buy.parameters()]


class Host:
    """Sells labels. [B, BOUGHT] labels of the rows on sale; nothing else in an episode holds a label that was not bought"""

    def __init__(self, y):
        self._y, self.sold = y, torch.zeros(len(y), 2, dtype=torch.long, device=y.device)

    def buy(self, name, go):
        """The next lot of ``name`` [B] where ``go`` -> places [B, LOT], labels [B, LOT] (C where nothing was sold)"""
        r = torch.arange(len(name), device=name.device)
        go = go & (self.sold[r, name] < S_)
        at = F + name[:, None] * L_ * S_ + self.sold[r, name].clamp(max=S_ - 1)[:, None] * L_ + torch.arange(L_, device=name.device)
        self.sold = self.sold + torch.nn.functional.one_hot(name, 2) * go[:, None]
        return at, torch.where(go[:, None], self._y.gather(1, at), RL.C), go


class Episodes:
    """B recipients. ``g`` prepared groups (a Bank of B), ``kind`` [B]. Columns and class names are shuffled by ``key`` (the same problem, told differently). ``y`` holds the labels that are known, C elsewhere; ``source`` [B]: the
    kind of the recipient whose replies the host sells (feedback crossed)"""

    def __init__(self, g, kind, ask=None, key=None, source=None):
        self.B, self.dev, self.kind, self.k = len(g), g.k.device, kind, g.k
        B, dev = self.B, self.dev
        at = RL.asked(g, kind)
        if ask is not None:
            at = at.gather(1, KE.uniform(key, "ask", at.shape[1]).argsort(1)[:, :ask])
        self.at, r = at, torch.arange(B, device=dev)
        X, said, keep = g.X, g.said, g.keep
        y = g.y[r, kind].long()
        sold = y[:, :RL.BOUGHT] if source is None else torch.cat([y[:, :F], g.y[r, source].long()[:, F:RL.BOUGHT]], 1)
        if key is not None:
            c = KE.uniform(key, "columns", RL.D).argsort(1)
            X, keep = X.gather(2, c[:, None].expand(-1, X.shape[1], -1)), keep.gather(1, c)
            n = KE.uniform(key, "names", RL.C).masked_fill(torch.arange(RL.C, device=dev)[None] >= g.k[:, None], 9.0).argsort(1)      # new name of every old one: n
            said = torch.empty_like(said).scatter_(2, n[:, None].expand(-1, said.shape[1], -1), said)
            y, sold = n.gather(1, y), n.gather(1, sold)
        self.classes = torch.arange(RL.C, device=dev)[None] < g.k[:, None]
        there = torch.where(self.classes[:, None], (said.clamp(min=-7) + torch.log(g.k.float())[:, None, None]) / 2, 0.0)
        m = X.shape[1]
        i = torch.arange(m, device=dev)
        lot = torch.stack([(i >= F) & (i < F + L_ * S_), (i >= F + L_ * S_) & (i < RL.BOUGHT)], 1).float()[None].expand(B, -1, -1)
        flat = torch.cat([X, lot, there, keep[:, None].expand(-1, m, -1), lot * 0, (g.own[:, None, None] + torch.log(g.k.float())[:, None, None]).expand(-1, m, -1), (g.k.float() / 4)[:, None, None].expand(-1, m, -1),
                          torch.zeros(B, m, 2, device=dev)], 2)
        self.X = flat.view(B, m, 8, 4)                                                       # 10 + 2 + 4 + 10 + 2 + 1 + 1 + 2 = 32 numbers
        self.host = Host(sold)
        self.y = torch.cat([sold[:, :F], torch.full((B, RL.BOUGHT - F), RL.C, device=dev)], 1)
        self.asked, self.truth = self.X.gather(1, at[..., None, None].expand(-1, -1, 8, 4)), y.gather(1, at)

    @property
    def bought(self):
        return self.host.sold

    def on(self):
        """[B, BOUGHT] rows that are there"""
        i = torch.arange(L_ * S_, device=self.dev)[None, None]
        return torch.cat([torch.ones(self.B, F, dtype=torch.bool, device=self.dev), (i < self.bought[..., None] * L_).flatten(1)], 1)

    def next(self):
        """[B, 2, LOT] places of the next lot of either name, and whether there is one"""
        s = self.bought.clamp(max=S_ - 1)[..., None] * L_ + torch.arange(L_, device=self.dev) + F + torch.tensor([0, L_ * S_], device=self.dev)[None, :, None]
        return s, self.bought < S_


def begin(a, ep, st=None):
    """An empty state. With ``st``: that state is emptied, but its stages, the rows and the errors noted on them are kept; everything is read anew"""
    return dict(Z=a.core.slots[None].expand(ep.B, -1, -1), E=None, on=torch.zeros(ep.B, RL.BOUGHT, dtype=torch.bool, device=ep.dev),
                miss=torch.full((ep.B, RL.BOUGHT), torch.nan, device=ep.dev) if st is None else st["miss"], round=0 if st is None else st["round"])


def stage(a, ep, st, blind):
    """One stage of thought about all rows that are there. ``st``: state (None at the start) -> state and what can be read off it"""
    c, on, dev, B = a.core, ep.on(), ep.dev, ep.B
    if st is None:
        st = begin(a, ep)
    fresh = on & ~st["on"]
    y, miss = ep.y, st["miss"]
    if blind:
        late = torch.arange(RL.BOUGHT, device=dev)[None] >= F
        y, miss = torch.where(late, RL.C, y), torch.where(late, torch.nan, miss)
    nxt, can = ep.next()
    q = torch.cat([ep.asked, ep.X.gather(1, nxt.flatten(1)[..., None, None].expand(-1, -1, 8, 4))], 1)
    n = on.sum(1).float()
    info = torch.stack([torch.log(n + 1) / 5, ep.k / 4, ep.bought[:, 0] / S_, ep.bought[:, 1] / S_, torch.full_like(n, st["round"] / 8), n / 56], 1)
    with torch.autocast("cuda", torch.bfloat16):
        e = c.label(ep.X[:, :RL.BOUGHT], y, miss)
        E = e if st["E"] is None else torch.where(fresh[..., None], e, st["E"].to(e.dtype))
        Z, E, t = c.think(st["Z"], E, on, info, c.rows(q))
        t = WS.norm(t)
        w = WS.norm(Z.mean(1))
        m = ep.asked.shape[1]
        lots = t[:, m:].unflatten(1, (2, L_)).mean(2)
        stop = a.stop(torch.cat([t[:, :m].mean(1), w], 1)).float()[:, 0]
        buy = a.buy(torch.cat([lots, w[:, None].expand(-1, 2, -1)], 2)).float()[..., 0]
    said = c.direct(t, ep.classes)
    ahead = said[:, m:].unflatten(1, (2, L_))                                                # forecasts of the next lots, before they are bought
    new = dict(Z=Z, E=E, on=on, miss=st["miss"], round=st["round"] + 1)
    return new, dict(answers=said[:, :m], ahead=ahead, stop=stop, buy=buy.masked_fill(~can, -1e3), next=nxt, can=can)


def purchase(ep, st, o, name, go=None):
    """Buy the next lot of ``name`` [B] (where ``go``); the learner's own error on it is written down. ``st`` may be missing before the first stage"""
    r = torch.arange(ep.B, device=ep.dev)
    at, y, go = ep.host.buy(name, torch.ones_like(name, dtype=torch.bool) if go is None else go)
    put = lambda old, new: old.scatter(1, at, torch.where(go[:, None], new, old.gather(1, at)))
    ep.y = put(ep.y, y)
    if o is None:                                                                            # opened unread: nothing was forecast
        return st
    err = -o["ahead"][r, name].detach().float().gather(2, y.clamp(max=RL.C - 1)[..., None])[..., 0]
    return {**st, "miss": put(st["miss"], err)}


def score(o, ep):
    return -o["answers"].gather(2, ep.truth[..., None])[..., 0].mean(1)


def practise(a, bank, s, r, B, q, blind, stream, price=RL.PRICE):
    """Loss of one batch of practice episodes. Two thirds: 8 rows, a purchase of 0 to 6 lots opened together, then three stages with a lot each; one third: seven stages with a lot each. So that everything a policy is later examined in
    has been practised (an audit found gaps): some recipients lean to one name; now and then the first purchase is read together with the eight rows; a stage brings no lot; the state is emptied and everything read anew"""
    key = KE.keys(f"revise {stream} {s}", B)
    g = bank.pick((KE.uniform(key, "group") * len(bank)).long().flatten())
    ep = Episodes(g, (KE.uniform(key, "kind") * 4).long().flatten(), ask=q, key=key)
    lean = torch.tensor([0.5, 0.5, 0.9, 0.1], device=ep.dev)[KE.integers(key, "lean", 4)]
    draw = lambda *what: torch.where(KE.uniform(key, what).flatten() < lean, g.telling, 1 - g.telling)
    long = r.random() < 0.34
    early, together, void = 0 if long else r.choice((0, 1, 1, 2, 2, 3, 4, 6)), r.random() < 0.12, r.choice(range(7 if long else 3)) if r.random() < 0.15 else None
    if together:                                                                             # read with the first eight rows: nothing is forecast
        for j in range(early):
            purchase(ep, None, None, draw("early", j))
    st, o = stage(a, ep, None, blind)
    outs = [(o, score(o, ep), None)]
    if early and not together:
        for j in range(early):                                                               # opened together, forecast from the state at hand
            st = purchase(ep, st, None if j else o, draw("early", j))
        st, o = stage(a, ep, st, blind)
        outs.append((o, score(o, ep), None))
    for j in range(7 if long else 3):
        name, go = draw("then", j), torch.full((B,), r.random() >= 0.1, device=ep.dev)       # a stage without a lot: only thought
        before, could = o, o["can"][torch.arange(B, device=ep.dev), name] & go
        st = purchase(ep, st, o, name, go)
        if j == void:
            st = begin(a, ep, st)
        st, o = stage(a, ep, st, blind)
        outs.append((o, score(o, ep), (before, name, could)))
    answers = torch.stack([l for _, l, _ in outs]).mean()
    aim = lambda o: -o["ahead"].gather(3, ep.host._y.gather(1, o["next"].flatten(1)).view(B, 2, L_, 1))[..., 0]      # practice only: the labels of both lots teach the forecast
    ahead = torch.stack([(aim(o) * o["can"][..., None]).mean() for o, _, _ in outs]).mean()
    stop = torch.stack([torch.nn.functional.smooth_l1_loss(o["stop"], -l.detach(), beta=0.1) for o, l, _ in outs]).mean()
    worth = []
    for o, l, b in outs:
        if b is not None:
            before, name, could = b
            then = torch.maximum(o["stop"], o["buy"].amax(1)).detach() - price
            worth.append((torch.nn.functional.smooth_l1_loss(before["buy"][torch.arange(B, device=ep.dev), name], then, beta=0.1, reduction="none") * could).mean())
    return answers + 0.25 * ahead + stop + torch.stack(worth).mean(), dict(answers=answers, ahead=ahead, stop=stop, worth=torch.stack(worth).mean(), first=outs[0][1].mean(), last=outs[-1][1].mean())


@torch.no_grad()
def live(a, g, kind, blind, plan=None, source=None, most=7):
    """Episodes on whole groups with all questions. ``plan`` [B, stages] of names (-1: stop) or None: the policy's own choice. ``source`` [B]: whose replies it hears (feedback crossed). -> answers [B, ASKED, C], lots [B, 2],
    loss [B], trace of choices"""
    ep = Episodes(g, kind, source=source)
    a_, *rest = play(a, ep, blind, plan, most)
    return a_, rest[0], -a_.gather(2, ep.truth[..., None])[..., 0].clamp(min=math.log(1e-4)).mean(1), rest[1]


@torch.no_grad()
def play(a, ep, blind, plan=None, most=7):
    """One episode of every recipient: forecast, buy, hear, think, until it stops -> answers, lots, trace of choices"""
    st, o = stage(a, ep, None, blind)
    ans, over, trace = o["answers"], torch.zeros(ep.B, dtype=torch.bool, device=ep.dev), []
    for t in range(most if plan is None else plan.shape[1]):
        if plan is None:
            v, name = o["buy"].max(1)
            go = (v > o["stop"]) & ~over
        else:
            name, go = plan[:, t].clamp(min=0), (plan[:, t] >= 0) & ~over
        over = over | ~go
        trace.append(torch.where(go, name, -1))
        if not go.any():
            break
        old = st
        st = purchase(ep, st, o, name, go)
        new, o2 = stage(a, ep, st, blind)
        hold = lambda x, y_: torch.where(go.view(-1, *(1,) * (x.dim() - 1)), x, y_.to(x.dtype))
        st = dict(Z=hold(new["Z"], old["Z"]), E=hold(new["E"], old["E"]), on=ep.on(), miss=st["miss"], round=new["round"])
        o = {k: hold(o2[k], o[k]) for k in o2}
        ans = torch.where(go[:, None, None], o2["answers"], ans)
    return ans, ep.bought, torch.stack(trace, 1) if trace else torch.zeros(ep.B, 0, dtype=torch.long, device=ep.dev)


PLANS = {"none": [], **{f"telling {m}": [1] * m for m in (1, 2, 4, 6)}, "placebo 4": [0] * 4}


def look(a, bank, blind, chunk=128):
    """Loss of the policy by kind for fixed plans and its own choice, on whole groups. -> {plan: (loss [G, 4], lots [G, 4])}"""
    out, G = {}, len(bank)
    i = torch.arange(G, device=bank.k.device).repeat_interleave(4)
    kind = torch.arange(4, device=bank.k.device).repeat(G)
    for p, names in [*PLANS.items(), ("own", None)]:
        l, m = [], []
        for c in torch.arange(4 * G, device=i.device).split(chunk):
            g = bank.pick(i[c])
            plan = None if names is None else torch.stack([torch.where(torch.tensor(x == 1, device=i.device), g.telling, 1 - g.telling) for x in names], 1) if names else torch.zeros(len(c), 0, dtype=torch.long, device=i.device)
            _, b, s, _ = live(a, g, kind[c], blind, plan)
            l.append(s), m.append(b.sum(1).float())
        out[p] = (torch.cat(l).view(G, 4), torch.cat(m).view(G, 4))
    return out


def bank_of(name, seed, G, fams):
    """Prepared groups are kept on disk"""
    f = f"{RD.RUNS}/v3_relations_{name}_{seed}_{G}.pt"
    if os.path.exists(f):
        return RL.Bank(**{k: v.cuda() for k, v in torch.load(f, map_location="cpu").items()})
    t0 = time.time()
    b = RL.Bank.make(f"{name} {seed}", G, fams, say=lambda n: print("groups", n, round(time.time() - t0), "s", flush=True))
    torch.save({k: getattr(b, k).cpu() for k in RL.Bank.F}, f)
    return b


if __name__ == "__main__":
    contract.check()
    name, seed, kw = sys.argv[1], int(sys.argv[2]), dict(x.split("=", 1) for x in sys.argv[3:])
    num = lambda k, v: type(v)(float(kw.pop(k, v)))
    steps, B, lr, q, G, blind, every, warm, looks = num("steps", 3000), num("B", 256), num("lr", 3e-4), num("q", 48), num("groups", 12000), num("blind", 0), num("every", 500), num("warm", 100), num("looks", 192)
    stream, start, t0 = kw.pop("stream", name), kw.pop("from", None), time.time()
    print("card", RD.cap(num("gb", 5)), "GB", flush=True)
    bank, tests = bank_of("practice", 0, G, RL.PRACTICE), {"known laws": bank_of("look", 1, looks, RL.PRACTICE), "new laws": bank_of("look", 2, looks, RL.FRESH)}
    print("groups ready", round(time.time() - t0), "s", flush=True)
    torch.manual_seed(seed)
    a = Reviser(**{k: v if k == "kind" else int(v) for k, v in kw.items()}).cuda()
    if start:
        d = RD.load(start)
        a.core.load_state_dict({k: v for k, v in d["m"].items() if k.startswith(USE)}, strict=False)
    par = a.used()
    dec, rest = [p for p in par if p.dim() >= 2], [p for p in par if p.dim() < 2]
    o = torch.optim.AdamW([dict(params=dec, weight_decay=0.05), dict(params=rest, weight_decay=0.0)], lr=lr, betas=(0.9, 0.98), fused=True)
    cfg = dict(name=name, seed=seed, model=a.core.cfg, steps=steps, B=B, q=q, lr=lr, groups=G, blind=bool(blind), stream=stream, start=start, params=sum(p.numel() for p in par))
    print(json.dumps(cfg), flush=True)
    hist, log = [], []
    for s in range(steps):
        r = random.Random(f"revise {stream} {s}")
        for g in o.param_groups:
            g["lr"] = lr * min(1, (s + 1) / warm) * (0.05 + 0.95 * (0.5 + 0.5 * math.cos(math.pi * s / steps)))
        l, h = practise(a, bank, s, r, B, q, bool(blind), stream)
        o.zero_grad()
        l.backward()
        n = nn.utils.clip_grad_norm_(par, 1.0)
        if torch.isfinite(n):
            o.step()
        hist.append({k: v.detach() for k, v in h.items()} | {"norm": n})
        if s % 100 == 99 or s == 19:
            print(s + 1, {k: round(float(torch.stack([x[k] for x in hist[-100:]]).mean()), 4) for k in hist[-1]}, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
            hist = hist[-100:]
        if (s + 1) % every == 0 or s + 1 == steps:
            now = {}
            for w, b in tests.items():
                R = look(a, b, bool(blind))
                now[w] = {p: dict(loss=[round(float(x), 4) for x in v.mean(0)], priced=round(float((v + RL.PRICE * m).mean()), 4), lots=[round(float(x), 2) for x in m.mean(0)]) for p, (v, m) in R.items()}
                print("  ", s + 1, w, {p: (v["priced"], v["loss"], v["lots"] if p == "own" else "") for p, v in now[w].items()}, flush=True)
            log.append(dict(step=s + 1, **now))
            torch.save(dict(m=a.state_dict(), cfg=a.core.cfg, blind=bool(blind), step=s + 1), f"{RD.RUNS}/v3_revise_{name}_{s + 1}.pt")      # early and late practice are compared later
    RD.save(f"v3_revise_{name}", dict(config=cfg, log=log, hours=round((time.time() - t0) / 3600, 3), complete=True))
