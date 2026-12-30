"""Round 56, second part: the recurrent investigator that writes programs (reviser.py), trained on problems its language makes up, looked at on made-up problems of another seed and on the formulas of volume I (practice).
    revise.py train NAME [its=12000 B=64 lr=3e-4 minutes=600 failures=1 tied=1 turns=4 each=500 prior=plain]      goes on where it stopped
    revise.py hits NAME ...      how often do its first programs contain the hidden law, against ordinary changes of the programs it was shown"""
import json
import math
import os
import sys
import time

import torch

from swm2.v3gpu import contract, formulae as FM, records as RD, reviser as RE

KEYS = ("X", "y", "d", "held", "t", "lo", "hi", "lp", "on")
ROWS = (32, 64, 128, 256)
cast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)


def state_of(net, P, i, turns=None, blind=False):
    a = [P[k][i] for k in KEYS]
    if blind:
        a[-1] = torch.zeros_like(a[-1])
    return net(*a, turns=turns)


def prior_of(name):
    """``plain`` or a file with the counts of a habit"""
    if name == "plain":
        return lambda p, c: FM.price(p, c)
    h = FM.Habit(20.)
    h.counts = torch.load(name, weights_only=True)["counts"].cuda()
    h.fix()
    return h


def equal(p, P, i):
    """Is a program [B, S, L] the hidden law of its problem (the same place for every one of 256 fresh rows, either way round)"""
    B, S = p.shape[:2]
    g = torch.Generator("cuda").manual_seed(5)
    X = 1 + 4 * torch.rand(1, 256, FM.MOST, device="cuda", generator=g)
    z = torch.zeros(B * S, dtype=torch.long, device="cuda")
    v, f = FM.run(p.flatten(0, 1), X, z)
    h, _ = FM.run(P["p"][i], X, z[:B])
    a, b = FM.scores(v).view(B, S, -1), FM.scores(h)[:, None]
    return ((a * b).mean(2).abs() / (b * b).mean(2) > .999) & f.view(B, S)


@torch.no_grad()
def look(net, D, g, B=48, S=256, blind=False, exchanged=False, turns=None):
    """-> per number of rows: loss of a symbol, of a program, share of problems whose hidden law is among S written programs, among S ordinary changes of the shown programs"""
    net.eval()
    out = {}
    for n in ROWS:
        P = D[n]
        i = torch.arange(B, device="cuda")
        if exchanged:                                                                        # the rows and failings of another problem, its own programs and hidden law
            P = {k: (v.roll(1, 0) if k in ("X", "y", "t", "lo", "hi", "lp") else v) for k, v in P.items()}
        with cast():
            st = state_of(net, P, i, turns, blind)
            l, w = net.lesson(st, P["p"][i], P["d"][i])
            q, _ = net.sample(st, P["d"][i], S, g)
        mates = P["held"][i][:, torch.randint(RE.HELD, (S,), device="cuda", generator=g)].flatten(0, 1)
        base = P["held"][i][:, torch.arange(S, device="cuda") % RE.HELD].flatten(0, 1)
        c = FM.children(base, mates, P["d"][i].repeat_interleave(S), g).view(B, S, -1)
        out[n] = [round(float(v), 3) for v in ((l * w).sum() / w.sum(), (l * w).sum(1).mean(), equal(q, P, i).any(1).float().mean(), equal(c, P, i).any(1).float().mean())]
    return out


def train(name, kw, say):
    path = f"{RD.RUNS}/v3_revise_{name}.pt"
    its, B, lr, each, t0, limit = int(kw.get("its", 12000)), int(kw.get("B", 64)), float(kw.get("lr", 3e-4)), int(kw.get("each", 500)), time.time(), 60 * float(kw.get("minutes", 600))
    set_ = dict(turns=int(kw.get("turns", 4)), tied=kw.get("tied", "1") == "1", failures=kw.get("failures", "1") == "1")
    torch.manual_seed(int(kw.get("seed", 0)))
    net = RE.Reviser(**set_).cuda()
    slow = [p for p in net.parameters() if p.ndim > 1]
    opt = torch.optim.AdamW([dict(params=slow, weight_decay=.05), dict(params=[p for p in net.parameters() if p.ndim < 2], weight_decay=0.)], lr=lr, betas=(.9, .98), fused=True)
    ema, step, seconds = {k: v.detach().clone() for k, v in net.state_dict().items()}, 0, 0.
    if os.path.exists(path):
        z = torch.load(path, weights_only=False, map_location="cuda")
        assert z["set"] == set_, "another net under this name"
        net.load_state_dict(z["net"]), opt.load_state_dict(z["opt"])
        ema, step, seconds = z["ema"], z["step"], z["seconds"]
        say("goes on at", step)
    prior = prior_of(kw.get("prior", "plain"))
    gv = torch.Generator("cuda").manual_seed(910)
    V = RE.Dreams(prior, gv, many=2 ** 18)
    V = {n: V.problems(48, n, 2 + j) for j, n in enumerate(ROWS)}
    g, D = torch.Generator("cuda").manual_seed(1000 + step + 7919 * int(kw.get("seed", 0))), None
    turn = torch.Generator().manual_seed(step)
    log = []
    while step < its and time.time() - t0 < limit:
        if D is None or step % 1000 == 0:
            D = None
            D = RE.Dreams(prior, g, many=2 ** 20)
            say(f"  {len(D.p)} functions, {seconds + time.time() - t0:.0f} s")
        n, k = ROWS[int(torch.randint(4, (1,), generator=turn))], 2 + int(torch.randint(4, (1,), generator=turn))
        lots = 4 if n < 256 else 8
        P = D.problems(4 * B, n, k)                                                          # four steps' worth at a time
        for i in torch.arange(4 * B, device="cuda").split(4 * B // lots):
            net.train()
            with cast():
                st = state_of(net, P, i, 1 + int(torch.randint(set_["turns"], (1,), generator=turn)) if set_["tied"] else None)
                l, w = net.lesson(st, P["p"][i], P["d"][i])
            w = w * P["fine"][i][:, None]
            loss = (l * w).sum() / w.sum()
            (loss * (4 / lots)).backward()
            if n == 256 and (int(i[0]) // len(i)) % 2 == 0:
                continue                                                                     # two halves make a step
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            for q in opt.param_groups:
                q["lr"] = lr * min(1, (step + 1) / 500) * (.05 + .95 * .5 * (1 + math.cos(math.pi * min(1, step / its))))
            opt.step(), opt.zero_grad(set_to_none=True)
            step += 1
            with torch.no_grad():
                torch._foreach_lerp_([v for v in ema.values()], [v for v in net.state_dict().values()], 1 - min(.999, (1 + step) / (10 + step)))
            log.append(loss.detach())
            if step % each == 0:
                own = {k_: v.clone() for k_, v in net.state_dict().items()}
                net.load_state_dict(ema)
                say(f"{step} {seconds + time.time() - t0:.0f} s  training {float(torch.stack(log[-each:]).mean()):.3f}  rows: loss a symbol, a program, law among 256 written, among 256 changed", look(net, V, torch.Generator('cuda').manual_seed(4)))
                net.load_state_dict(own)
                torch.save(dict(net=own, ema=ema, opt=opt.state_dict(), step=step, seconds=seconds + time.time() - t0, set=set_, prior=kw.get("prior", "plain")), path)
    say("trained", step, round(seconds + time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")


def loaded(name):
    z = torch.load(f"{RD.RUNS}/v3_revise_{name}.pt", weights_only=False, map_location="cuda")
    net = RE.Reviser(**z["set"]).cuda()
    net.load_state_dict(z["ema"])
    return net.eval().requires_grad_(False), z["step"]


if __name__ == "__main__":
    contract.check()
    what, *a = sys.argv[1:]
    a, kw, say = [q for q in a if "=" not in q], dict(q.split("=", 1) for q in a if "=" in q), (lambda *q: print(*q, flush=True))
    say("card", RD.cap(float(kw.get("gb", 6))), "GB")
    if what == "train":
        train(a[0], kw, say)
    if what == "hits":
        D = RE.Dreams(prior_of(kw.get("prior", "plain")), torch.Generator("cuda").manual_seed(910), many=2 ** 18)
        V = {n: D.problems(int(kw.get("B", 96)), n, 2 + j) for j, n in enumerate(ROWS)}
        for name in a:
            net, step = loaded(name)
            for arm, z in (("as trained", {}), ("one turn", dict(turns=1)), ("eight turns", dict(turns=8)), ("no programs shown", dict(blind=True)), ("rows and failings of another problem", dict(exchanged=True))):
                say(name, step, f"{arm:38s}", json.dumps(look(net, V, torch.Generator("cuda").manual_seed(4), B=int(kw.get("B", 96)), S=int(kw.get("S", 256)), **z)))
