"""F130 (R000081): why does the ONE graph written after TRUE replies lose to the one written after the twin's, on parts never met, when both are fitted on the rows that chose them?   python blocks.py NAME seed=.. [streams=48 kinds=waves,named gb=7]
Two explanations. REUSE: the same 16 rows choose the graph and fit its readout, so the choice has eaten what the fit needs. SCARCITY: 24 labels are too few for a new readout whatever chose the graph.
Streams and twins of carried.py. Two disjoint blocks A and B of 16 rows beyond the border, drawn by chance (exchangeable). The replies to one block (true, or the twin's) choose one graph; its readout is then fitted on the eight prefix rows and block A,
and once more on the prefix and block B, never on the donor's rows. Both directions are averaged. D = loss after the twin's replies minus loss after true ones, "same" = chosen and fitted on one block, "disjoint" = on two.
REUSE says D(disjoint) > D(same) with D(disjoint) > 0 on never-met parts; SCARCITY says D(disjoint) stays where D(same) is. Beside it: keep (the donor's graph), scratch (no memory), blind (chosen before any reply), and
"simulated": among 8 candidates drawn from the belief the one with the lowest loss after a refit on SIMULATED labels of the rows it will be fitted on (4 label sets drawn from the belief itself, no true label is opened for it). Both blocks are charged to every number here: 32 labels.
Streams are the units, 16 blocks. No learned part, nothing here is credit for buying."""
import math
import sys
import time

import torch

from swm2.v3gpu import compose as CO, contract, episode as E, forge as FO, inventor as I, records as RD
import carried as CA
import evidence
import kept as KP
import ordinary as O


@torch.no_grad()
def simulated(p, shop, rows, many=8, draws=4):
    """The graph among ``many`` of the belief's candidates that does best after a refit on labels which the belief itself makes up; -> graph. ``rows``: the rows the refit will use"""
    r, g = torch.arange(p.B, device="cuda"), p.g
    b = r[:, None]
    G, grid = p.some(many), FO.grid()
    table = lambda v: CA.F.values(v[:, None], grid.expand(p.B, -1, -1)).view(-1, 65, 65)
    make = lambda i: CO.Composed(table(G[1][:, i]), table(G[2][:, i]), G[0][:, i], shop.tables, shop.slots)
    art, W, X = [make(i) for i in range(many)], p.some(draws), shop.open[b, rows]
    at = lambda q: p.D["open"].transpose(1, 2)[b, q].transpose(1, 2)
    loss = torch.zeros(p.B, many, device="cuda")
    for t in range(draws):
        one = tuple(v[:, t:t + 1] for v in W)
        lab = lambda P: torch.multinomial(P[:, 0].exp().flatten(0, 1), 1, generator=g).view(p.B, -1)
        made = lab(p.forecast(X, at(rows), one))
        q = p.forecast(shop.asked, p.D["asked"], one)[:, 0].exp()                            # what this imagined truth says about the questions
        fit = shop.fitted(X, made, donor_rows=512)
        for i, a in enumerate(art):
            loss[:, i] -= (q * E.deploy(a, fit, None, None, None, donor=False).clamp(min=math.log(1e-4))).sum(2).mean(1) / draws
    best = loss.argmin(1)
    pick = lambda n: torch.stack([getattr(a, n) for a in art], 1)[r, best]
    return CO.Composed(pick("inner"), pick("outer"), pick("place"), shop.tables, shop.slots)


@torch.no_grad()
def play(S, kind, seed, lib, steps, part=32):
    L, t0 = {}, time.time()
    ps, which, op = KP.world(S, 12, 2, kind, seed, give=True)
    W, H = CA.recipients(S, op, 2, kind, seed + 5)
    M, _ = KP.stream(ps, which, "kept", lib, m=16, lots=(4, 4, 8), give=True)[3:]
    print("    history", kind, round(time.time() - t0), "s", flush=True)
    mix = torch.stack([torch.randperm(W["open_"].shape[1], generator=torch.Generator().manual_seed(seed + i))[:32] for i in range(S)]).cuda()
    for i in torch.arange(2 * S, device="cuda").split(part):
        st, y = i // 2, H.y[i]
        fields, two = {k: v[i] for k, v in W.items()}, {"A": mix[st][:, :16], "B": mix[st][:, 16:]}
        view, b = CO.Shop(**fields).view(), torch.arange(len(i), device="cuda")[:, None]
        true = CO.Composed(*(getattr(H.true, k)[i] for k in ("inner", "outer", "place", "tables", "slots")))
        host = CO.Shop(**fields)
        fits = {q: host.fitted(host.open[b, two[q]], host._true[b, two[q]], donor_rows=512) for q in two}

        def put(name, chosen, art, only=None):
            for q in two:
                if only in (None, q):
                    L.setdefault((name, "same" if q == chosen else "disjoint"), []).append(-E.deploy(art, fits[q], None, None, None, donor=False).gather(2, y[..., None])[..., 0].clamp(min=math.log(1e-4)).mean(1))
        for name, memory, twin in (("memory", True, False), ("memory, crossed", True, True), ("scratch", False, False), ("scratch, crossed", False, True)):
            for q in two:
                s = CO.Shop(**fields, heard=W["labels"][i ^ 1] if twin else None)
                s._view = view
                run = lambda: E.research_episode(None, s, FO.Budget((16,)), torch.Generator("cuda").manual_seed(seed + int(i[0])), policy=CA.Material(lib, (M.V[st], M.n[st]) if memory else None, steps, two[q]))
                art, _, p = run()
                assert torch.equal(s.rows, two[q]), "other rows than the block"
                if int(i[0]) == 0 and name == "memory" and q == "A":
                    s = CO.Shop(**fields)
                    s._view = view
                    assert torch.equal(run()[0].inner, art.inner), "not restored"
                put(name, q, p.both["one"])
                for f in two:
                    put(name + ", simulated", q, simulated(p, s, two[f]), only=f)
        p = CA.Material(lib, (M.V[st], M.n[st]), steps)
        p.begin(host, torch.Generator("cuda").manual_seed(seed))
        p.artifact(host)
        put("blind", "A", p.both["one"]), put("true", "A", true), put("keep", "A", CO.Composed(true.inner, true.outer, true.place * 0 - 1, true.tables, true.slots))
        print("    new problems", int(i[-1]) + 1, "of", 2 * S, round(time.time() - t0), "s", {k: round(float(torch.cat(v).mean()), 3) for k, v in L.items() if "simul" not in k[0] and k[0][:7] != "scratch"}, flush=True)
    both = lambda v: torch.cat([torch.stack(v[a:a + n]).mean(0) for a in range(0, len(v), n)]) if (n := len(v) // math.ceil(2 * S / part)) else None      # the two directions of every part
    return {k: both(v) for k, v in L.items()}


if __name__ == "__main__":
    contract.check()
    name, kw, t0, res = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:]), time.time(), {}
    print("card", RD.cap(float(kw.get("gb", 7))), "GB", flush=True)
    lib, S, seed = O.Lib(CA.N, torch.Generator("cuda").manual_seed(4300)), int(kw.get("streams", 48)), int(kw["seed"])
    for j, kind in enumerate(kw.get("kinds", "waves,named").split(",")):
        L, over = play(S, kind, seed + 100 * (j + 1), lib, int(kw.get("steps", 200))), {}
        for at, twin in (("met", 0), ("never met", 1)):
            l = {k: v[twin::2] for k, v in L.items()}
            for w in ("memory", "scratch"):
                for how in ("", ", simulated"):
                    D = {q: l[f"{w}, crossed{how}", q] - l[w + how, q] for q in ("same", "disjoint")}
                    for q in D:
                        over[f"{at}: D {q}, {w}{how}"] = evidence.pair(D[q], 0 * D[q], 16)
                    over[f"{at}: D disjoint less D same, {w}{how}"] = evidence.pair(D["disjoint"], D["same"], 16)
                    over[f"{at}: disjoint over same, {w}{how}"] = evidence.pair(l[w + how, "same"], l[w + how, "disjoint"], 16)
                over[f"{at}: simulated over agreement, {w}, same"] = evidence.pair(l[w, "same"], l[w + ", simulated", "same"], 16)
            for q in ("same", "disjoint"):
                for how in ("", ", simulated"):
                    for rival in ("keep", "scratch" + how, "blind"):
                        over[f"{at}: memory{how} over {rival}, {q}"] = evidence.pair(l[rival, q], l["memory" + how, q], 16)
        res[kind] = dict(loss={f"{k[0]} / {k[1]}": [round(float(v[t::2].mean()), 4) for t in (0, 1)] for k, v in L.items()}, over=over, by_problem={f"{k[0]} / {k[1]}": [round(float(q), 5) for q in v] for k, v in L.items()})
        for k, v in res[kind]["loss"].items():
            print("   ", kind, k.ljust(40), v, flush=True)
        for k, v in over.items():
            print("       ", kind, k.ljust(64), v, flush=True)
    RD.save(f"v3_blocks_{name}", dict(what="same rows or other rows for choice and fit (F130)", seed=seed, streams=S, results=res, seconds=round(time.time() - t0), complete=True))
    print("done", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB")
