"""Round 56, second part: the recurrent investigator that writes programs (reviser.py), trained on problems its language makes up, looked at on made-up problems of another seed and on the formulas of volume I (practice).
    revise.py train NAME [its=12000 B=64 lr=3e-4 minutes=600 failures=1 tied=1 turns=4 each=500 prior=plain]      goes on where it stopped
    revise.py guide NAME OUT [labels=64,256 seconds=60 slices=6 part=12 key=3 formulas=all share=.5]      the formulas of volume I by search alone and by search that also takes what the investigator writes, equal seconds on their own clocks, turn by turn
    revise.py hits NAME ...      how often do its first programs contain the hidden law, against ordinary changes of the programs it was shown"""
import json
import math
import os
import sys
import time

import torch

from swm2.v3gpu import contract, formulae as FM, records as RD, reviser as RE

KEYS = ("X", "y", "d", "held", "t", "lo", "hi", "lp", "on")
ROWS = (16, 32, 64, 128, 256)
OFTEN = torch.tensor([.1, .25, .4, .2, .05])                                                   # from step 1,000 on: lessons where the fork of round 57 is locked are heard most; before, all alike
cast = lambda: torch.autocast("cuda", dtype=torch.bfloat16)


def state_of(net, P, i, turns=None, blind=False):
    a = [P[k][i] for k in KEYS]
    if blind:
        a[-1] = torch.zeros_like(a[-1])
    return net(*a, turns=turns)


def prior_of(name):
    """``plain`` or a file with the counts of a habit"""
    h = FM.Habit(20.)
    if name == "plain":
        return h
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
    V = {n: V.problems(48, n, 2 + j % 4, far_off=1.) for j, n in enumerate(ROWS)}                # looked at where only strangers are held: the hard half of the lessons
    g, D = torch.Generator("cuda").manual_seed(1000 + step + 7919 * int(kw.get("seed", 0))), None
    turn = torch.Generator().manual_seed(step)
    log = []
    while step < its and time.time() - t0 < limit:
        if D is None or step % 1000 == 0:
            D = None
            D = RE.Dreams(prior, g, many=2 ** 20, short=.2 if step < 3000 else .1 if step < 5000 else .05)      # the same order of difficulty for every net
            say(f"  {len(D.p)} functions, {seconds + time.time() - t0:.0f} s")
        n, k = ROWS[int(torch.multinomial(OFTEN, 1, generator=turn))], 2 + int(torch.randint(4, (1,), generator=turn))
        lots = 4 if n < 256 else 8
        half = False
        P = D.problems(4 * B, n, k)                                                          # four steps' worth at a time
        for i in [i for _ in range(2) for i in torch.randperm(4 * B, device="cuda", generator=g).split(4 * B // lots)]:      # every lesson is heard twice, with other depth: making one costs as much as hearing it
            net.train()
            with cast():
                st = state_of(net, P, i, 1 + int(torch.randint(set_["turns"], (1,), generator=turn)) if set_["tied"] else None)
                l, w = net.lesson(st, P["p"][i], P["d"][i])
            w = w * P["fine"][i][:, None]
            loss = (l * w).sum() / w.sum()
            (loss * (4 / lots)).backward()
            half = not half if n == 256 else False
            if half:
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
                say(f"{step} {seconds + time.time() - t0:.0f} s  training {float(torch.stack(log[-each:]).mean()):.3f}  rows: loss a symbol, a program, law among 256 written, among 256 changed", {q: look(net, V, torch.Generator('cuda').manual_seed(3), S=16, exchanged=True)[q][0] for q in (64, 256)}, "(another problem's rows),", look(net, V, torch.Generator('cuda').manual_seed(4)))
                net.load_state_dict(own)
                torch.save(dict(net=own, ema=ema, opt=opt.state_dict(), step=step, seconds=seconds + time.time() - t0, set=set_, prior=kw.get("prior", "plain")), path)
    say("trained", step, round(seconds + time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")


def loaded(name):
    z = torch.load(f"{RD.RUNS}/v3_revise_{name}.pt", weights_only=False, map_location="cuda")
    net = RE.Reviser(**z["set"]).cuda()
    net.load_state_dict(z["ema"])
    return net.eval().requires_grad_(False), z["step"]


@torch.no_grad()
def guide(name, names, key, labels, seconds, slices, share, say, part=12, arms=("search", "investigator", "exchanged failures", "no programs shown"), write=512, heat=1., islands=16, wide=1024):
    """share: part of the seconds the investigator's rounds may take in its arms; what is left goes to the same search"""
    import physics as PH
    net, step = loaded(name)
    P, out, by = [PH.problem(n, key) for n in names], {}, {}
    clock = lambda: (torch.cuda.synchronize(), time.time())[1]
    for p in P:
        by.setdefault(p["k"], []).append(p)
    for n in labels:
        for k, ps in sorted(by.items()):
            for i in range(0, len(ps), part):
                some = ps[i:i + part]
                if len(some) < 2:
                    some = ps[max(0, i - 1):i + part]                                        # exchanging needs two
                X, y, d, Z = torch.stack([p["X"][:n] for p in some]), torch.stack([p["y"][:n] for p in some]), torch.tensor([p["d"] for p in some], device="cuda"), torch.stack([p["Z"] for p in some])
                rest, A = torch.stack([p["X"][n:] for p in some]), {}
                for a in arms:
                    S = FM.Search(X, y, k, d, 7 * key + n, islands=islands, wide=wide, probe=rest[:, -64:])
                    A[a] = [S, None if a == "search" else RE.Guided(S, net, torch.Generator("cuda").manual_seed(5), dict(investigator="own").get(a, "exchanged" if a.startswith("exch") else "none"), write, heat), 0., 0.]
                true = [PH.truth_scores(p, n, 1.) for p in some]
                for r in range(slices):
                    for a in (arms if r % 2 == 0 else arms[::-1]):
                        S, G, spent, wrote = A[a]
                        while spent < seconds * len(some) / part * (r + 1) / slices:
                            t = clock()
                            if G is not None and wrote <= share * spent:
                                G.revise()
                                dt = clock() - t
                                wrote += dt
                            else:
                                S.go(5)
                                dt = clock() - t
                            spent += dt
                        A[a][2:] = spent, wrote
                        if r + 1 in (max(1, slices // 3), slices):
                            F, v, prog, l = S.answer(Z, others=rest)
                            for b, p in enumerate(some):
                                al = PH.alike(v[b], p["value"][PH.ROWS:])
                                out[p["name"], n, a, (r + 1) / slices] = dict(loss=float(PH.lost(F[b], p["yq"])), one=float(PH.lost(S.single[b], p["yq"])), told=PH.told(p, n), found=float((l[b].exp() * (al > .99)).sum()), alike=float(al[0]), missed=true[b][0] - float(S.found(1)[1][b, 0]), worked=S.worked,
                                                                          written=G.written if G else 0, program=FM.text(prog[b, 0].tolist()))
                say(f"  {n} labels k {k}", {a: (round(sum(out[p["name"], n, a, 1.]["loss"] for p in some) / len(some), 3), f"{A[a][0].worked / 1e6:.2f} M run", f"{A[a][1].written if A[a][1] else 0} written", round(A[a][1].taken / max(1, A[a][1].written // write), 2) if A[a][1] else "") for a in arms})
    return out, step


def told_apart(R, names, labels, say):
    import evidence
    arms, ends = sorted({k[2] for k in R}, key=lambda a: a != "search"), sorted({k[3] for k in R})
    for n in labels:
        for e in ends:
            for what, title in (("one", "ONE program"), ("loss", "average of 64")):
                v = {a: torch.tensor([R[z, n, a, e][what] for z in names]) for a in arms}
                say(f"{n} labels, {e:.2f} of the time, {title}:", {a: (round(float(v[a].mean()), 3), "missed", sum(R[z, n, a, e]["missed"] > .5 for z in names)) for a in arms}, "told", round(sum(R[z, n, "search", e]["told"] for z in names) / len(names), 3))
                for a in arms:
                    if a != "investigator" and "investigator" in arms:
                        say(f"     investigator better than {a}:", evidence.pair(v[a], v["investigator"], len(names)))


if __name__ == "__main__":
    contract.check()
    what, *a = sys.argv[1:]
    a, kw, say = [q for q in a if "=" not in q], dict(q.split("=", 1) for q in a if "=" in q), (lambda *q: print(*q, flush=True))
    say("card", RD.cap(float(kw.get("gb", 6))), "GB")
    if what == "train":
        train(a[0], kw, say)
    if what == "guide":
        import physics as PH
        names = PH.NAMES if kw.get("formulas", "all") == "all" else PH.NAMES[::int(kw["formulas"][5:])] if kw["formulas"].startswith("every") else kw["formulas"].split(",")
        labels = [int(q) for q in kw.get("labels", "256").split(",")]
        R, step = guide(a[0], names, int(kw.get("key", 3)), labels, float(kw.get("seconds", 60)), int(kw.get("slices", 6)), float(kw.get("share", .5)), say, part=int(kw.get("part", 12)), write=int(kw.get("write", 512)), heat=float(kw.get("heat", 1)))
        torch.save(dict(out=R, step=step, kw=kw), a[1])
        told_apart(R, names, labels, say)
    if what == "hits":
        D = RE.Dreams(prior_of(kw.get("prior", "plain")), torch.Generator("cuda").manual_seed(910), many=2 ** 18)
        V = {n: D.problems(int(kw.get("B", 96)), n, 2 + j % 4, far_off=float(kw.get("far", 1))) for j, n in enumerate(ROWS)}
        for name in a:
            net, step = loaded(name)
            for arm, z in (("as trained", {}), ("one turn", dict(turns=1)), ("eight turns", dict(turns=8)), ("no programs shown", dict(blind=True)), ("rows and failings of another problem", dict(exchanged=True))):
                say(name, step, f"{arm:38s}", json.dumps(look(net, V, torch.Generator("cuda").manual_seed(4), B=int(kw.get("B", 96)), S=int(kw.get("S", 256)), **z)))
