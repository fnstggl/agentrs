"""R000048/F95, first question, before any network is trained for it: does an exchanged input wiring help if it is simply handed over? python wires.py NAME [groups=192 seed=31 gb=4]
Recipients whose law, outside, reads another column in the place of one it needs; the first eight rows (inside) are those of the donor. Rows bought: 2, 4 or 6 lots outside. Answers for the questions outside, all without practice:
  fresh weights   the few-row learner on the rows outside: with all columns; with the donor's columns (old wiring); with the right columns (handed over); with every single exchange of the donor's columns weighed by leave-one-out scores
  kept function   the donor's own learner asked at exchanged inputs: the right exchange handed over; every single exchange weighed by its forecasts of the rows (prior: none 1/4, all exchanges 1/2, unrelated law 1/4)
  outputs only    all k^k maps of the donor's classes, and the renamings (relations.controls)
The same on recipients for whom the law holds: what the wider set of hypotheses costs there. t over 12 blocks of groups; fresh laws."""
import math
import sys
import time

import torch

from swm2.v3gpu import contract, keyed as KE, records as RD, relations as RL, solve as SO
from evidence import pair

if __name__ == "__main__":
    contract.check()
    name, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    G, seed, t0 = int(kw.get("groups", 192)), int(kw.get("seed", 31)), time.time()
    print("card", RD.cap(float(kw.get("gb", 4))), "GB", flush=True)
    L, had, step = {}, 0, 0
    with torch.no_grad():
        while had < G:
            raw = RL.groups(KE.keys(f"wires {seed} {step}", 32), RL.FRESH, exchanged=True)
            step += 1
            i = raw["ok"].nonzero()[:8, 0]
            raw = {f: v[i] for f, v in raw.items()}
            B, r = len(i), torch.arange(len(i), device="cuda")
            g = RL.prepared(raw)
            g = RL.Bank(**{f: g[f] for f in RL.Bank.F})
            classes = torch.arange(RL.C, device="cuda")[None] < g.k[:, None]
            out_q = torch.arange(RL.BOUGHT + RL.ASKED, RL.BOUGHT + 2 * RL.ASKED, device="cuda")
            # every exchange of one column of the donor's with another one: [B, 1 + D * D] (first: none)
            a, b_ = torch.meshgrid(torch.arange(RL.D, device="cuda"), torch.arange(RL.D, device="cuda"), indexing="ij")
            a, b_ = a.flatten(), b_.flatten()
            there = torch.arange(RL.D, device="cuda")[None] < g.d[:, None]
            fits = (g.keep[:, a] == 1) & there[:, b_] & ((g.keep[:, b_] == 0) | (a < b_)[None]) & (a != b_)[None]
            perm = torch.arange(RL.D, device="cuda")[None].repeat(len(a), 1)
            perm[torch.arange(len(a)), a], perm[torch.arange(len(a)), b_] = b_, a
            rows = torch.cat([torch.arange(RL.BOUGHT, device="cuda"), out_q])
            X = g.X[:, rows]
            donor = torch.full((B, 1 + len(a), len(rows), RL.C), -30.0, device="cuda")
            on = torch.ones(1, RL.DONOR, dtype=torch.bool, device="cuda")
            for j in range(B):
                e = fits[j].nonzero()[:, 0]
                Q = torch.cat([X[j:j + 1], X[j][:, perm[e]].permute(1, 0, 2)])                # [1 + exchanges, rows, D]
                said = SO.solve(raw["donor_X"][j:j + 1] * g.keep[j], (Q * g.keep[j]).flatten(0, 1)[None], raw["donor_y"][j:j + 1], on, classes[j:j + 1])[1][0].view(1 + len(e), len(rows), RL.C)
                donor[j, 0], donor[j, 1 + e] = said[0], said[1:]
            i1, i2 = raw["swap"][:, 0], raw["swap"][:, 1]
            one, two = i1 * RL.D + i2, i2 * RL.D + i1                                        # an exchange is listed once, under either order; if the donor uses neither column it changes nothing
            found = fits[r, one] | fits[r, two]
            right = torch.where(fits[r, one], one + 1, torch.where(fits[r, two], two + 1, 0))
            for case, y in (("exchanged", raw["y_swapped"].long()), ("holds", g.y[:, 0].long())):
                ya, yq = y[:, :RL.BOUGHT], y[:, out_q][..., None]
                for lots in (2, 4, 6):
                    on_ = RL.bought(g, lots, 0)
                    on_[:, :RL.FIRST] = False                                                # outside rows only
                    put = lambda n, lp: L.setdefault((case, lots, n), []).append(-lp.gather(2, yq)[..., 0].clamp(min=-9.21).mean(1).cpu())
                    fit = lambda m: SO.solve(X[:, :RL.BOUGHT] * m[:, None], X[:, RL.BOUGHT:] * m[:, None], ya * on_, on_, classes)
                    new = g.keep.clone()
                    if case == "exchanged":
                        new[r, i1], new[r, i2] = g.keep[r, i2], g.keep[r, i1]
                    al, old, true = fit(there.float()), fit(g.keep), fit(new)
                    put("fresh weights, all columns", al[1]), put("fresh weights, donor's columns", old[1]), put("fresh weights, right columns handed over", true[1])
                    w = torch.log_softmax(SO.SURE * 4 * lots * torch.stack([al[2], old[2]], 1), 1)
                    few = torch.logsumexp(torch.stack([al[1], old[1]], 1) + w[..., None, None], 1)
                    few_own = torch.logsumexp(torch.stack([al[0], old[0]], 1) + w[..., None, None], 1)
                    put("fresh weights, usual few-row learner", few)
                    S, A = [], []
                    masks = torch.cat([torch.ones(B, 1, dtype=torch.bool, device="cuda"), fits], 1)
                    for c in torch.arange(1 + len(a), device="cuda").split(16):
                        m = torch.stack([g.keep if int(x) == 0 else g.keep.gather(1, perm[int(x) - 1][None].expand(B, -1)) for x in c], 1).flatten(0, 1)
                        n_ = len(c)
                        up = lambda v: v.repeat_interleave(n_, 0)
                        s = SO.solve(up(X[:, :RL.BOUGHT]) * m[:, None], up(X[:, RL.BOUGHT:]) * m[:, None], up(ya * on_), up(on_), up(classes))
                        S.append(s[2].view(B, n_)), A.append(s[1].view(B, n_, -1, RL.C))
                    S, A = torch.cat(S, 1), torch.cat(A, 1)
                    w = torch.log_softmax((SO.SURE * 4 * lots * S).masked_fill(~masks, -1e9), 1)
                    put("fresh weights, all exchanges weighed", torch.logsumexp(A + w[..., None, None], 1))
                    put("kept function, no exchange", donor[:, 0, RL.BOUGHT:])
                    put("kept function, right exchange handed over", donor[r, right if case == "exchanged" else right * 0, RL.BOUGHT:])
                    lik = (donor[:, :, :RL.BOUGHT].gather(3, ya[:, None, :, None].expand(-1, donor.shape[1], -1, -1))[..., 0] * on_[:, None]).sum(2)
                    prior = torch.cat([torch.full((B, 1), 0.25, device="cuda"), fits.float() * 0.5 / fits.sum(1, keepdim=True).clamp(min=1)], 1)
                    lf = (few_own.gather(2, ya[..., None])[..., 0] * on_).sum(1, keepdim=True)
                    w = torch.log_softmax(torch.cat([torch.log(prior + 1e-30) + lik, math.log(0.25) + lf], 1), 1)
                    put("kept function, all exchanges weighed", torch.logsumexp(torch.cat([donor[:, :, RL.BOUGHT:], few[:, None]], 1) + w[..., None, None], 1))
                    h = g.pick(r)
                    h.y = y[:, None].expand(-1, 4, -1)
                    c = RL.controls(h, r * 0, RL.bought(g, lots, 0), out_q[None].expand(B, -1))
                    put("outputs only, all maps", c["maps"]), put("outputs only, renamings", c["mixture, outside rows"])
                    L.setdefault((case, lots, "the donor's selection contains one of the two"), []).append(found.float().cpu())
            had += B
        print(had, "groups", round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    A = {k: torch.cat(v)[:G] for k, v in L.items()}
    res = {f"{c}, {m} lots": {n: round(float(A[c, m, n].mean()), 4) for (c_, m_, n) in A if (c_, m_) == (c, m)} for c in ("exchanged", "holds") for m in (2, 4, 6)}
    d = {}
    for m in (2, 4, 6):
        x = lambda n: A["exchanged", m, n]
        best = min(("outputs only, all maps", "outputs only, renamings", "fresh weights, usual few-row learner", "fresh weights, all columns"), key=lambda n: float(x(n).mean()))
        d[f"{m} lots"] = {"strongest without exchanges": best, "wiring handed over, fresh weights, over all columns": pair(x("fresh weights, all columns"), x("fresh weights, right columns handed over"), 12),
                          "wiring handed over, fresh weights, over the strongest": pair(x(best), x("fresh weights, right columns handed over"), 12), "exchanges weighed, fresh weights, over the strongest": pair(x(best), x("fresh weights, all exchanges weighed"), 12),
                          "exchange handed over, kept function, over the strongest": pair(x(best), x("kept function, right exchange handed over"), 12), "exchanges weighed, kept function, over the strongest": pair(x(best), x("kept function, all exchanges weighed"), 12)}
    for k, v in (res | d).items():
        print(k, v, flush=True)
    RD.save(f"v3_wires_{name}", dict(groups=G, seed=seed, laws="fresh", loss=res, differences=d, complete=True))
