"""Round 55. find.py train NAME SOURCES [its=6000 B=64 w=256 minutes=60 recurrent=1 blind=0]     find.py look NAME PREFIX [each=2 totals=16,32,64,256]"""
import math
import os
import sys
import time

import numpy as np
import torch

import nested as NS
import screen as SC
import twins as TW
from swm2.v3gpu import compose as CO, contract, finder as FI, inventor as I, records as RD

where = lambda name: f"{RD.RUNS}/v3_find_{name}.pt"


def loaded(name):
    d = torch.load(where(name), weights_only=False)
    m = FI.Finder(**d["cfg"]).cuda().eval()
    m.load_state_dict(d["m"])
    return m, d


@torch.no_grad()
def proposed(m, s, j, y, kind, turns=None, part=8):
    """A shop with the rows j bought -> [([P, 4] places, log belief)], as screen.screened"""
    D, r, out = s.view()["open"], torch.arange(s.B, device="cuda")[:, None], []
    X, cu = s.open[r, j], D.transpose(1, 2)[r, j]                                            # [B, n, 2, C, BINS]
    x = X.gather(2, s.columns[:, None].expand(-1, X.shape[1], -1))
    on = torch.arange(s.columns.shape[1], device="cuda")[None] < s.count[:, None]
    says = torch.stack([FI.says_of(cu[:, :, q], s.k, y) for q in (0, 1)], 2)
    L = torch.cat([m(x[i], says[i], on[i], kind[i], turns)[-1] for i in torch.arange(s.B, device="cuda").split(part)])
    for b in range(s.B):
        P = SC.every_place(list(range(int(s.count[b]))))
        l = torch.logaddexp(L[b, P[:, 0], P[:, 1], P[:, 2], P[:, 3]], L[b, P[:, 0], P[:, 2], P[:, 1], P[:, 3]])
        out.append((torch.cat([P[:, :1], s.columns[b][P[:, 1:]]], 1), torch.log_softmax(l, 0), torch.zeros(1)))
    return out


def train(name, sources, kw, say):
    its, B, t0, lr = int(kw.get("its", 6000)), int(kw.get("B", 64)), time.time(), float(kw.get("lr", 3e-4))
    torch.manual_seed(int(kw.get("seed", 0)))
    g, shelf = torch.Generator("cuda").manual_seed(55000 + int(kw.get("seed", 0))), I.readouts(int(kw.get("shelf", 2048)), 55100)
    H = len([k for k in torch.load(sources, weights_only=False) if k != "mixed"])
    makers = TW.sources_of(kw["past"], H, kw, say, sources)["maker own"]
    m = FI.Finder(w=int(kw.get("w", 256)), recurrent=bool(int(kw.get("recurrent", 1)))).cuda()
    o = torch.optim.AdamW(m.parameters(), lr, weight_decay=.01, betas=(.9, .98))
    say("parameters", sum(p.numel() for p in m.parameters()), "histories", H, round(time.time() - t0), "s before the first step")
    sizes, run, t1, start = [24, 56, 56, 120, 248], {}, time.time(), 0
    if os.path.exists(where(name)):
        d = torch.load(where(name), weights_only=False)
        m.load_state_dict(d["m"]), o.load_state_dict(d["o"]), g.set_state(d["g"])
        start, t1 = d["it"], time.time() - d["seconds"]
        say("goes on at", start)
    for it in range(start, its):
        n = sizes[it % 5]
        now = min(1., (it + 1) / 300) * .5 * (1 + math.cos(math.pi * it / its))
        for q in o.param_groups:
            q["lr"] = lr * max(now, .02)
        b = max(8, B * 56 // max(n, 56))
        D, place = FI.problems(b, n, g, shelf, makers)
        if int(kw.get("blind", 0)):                                                          # the control: replies of other problems
            D["says"] = D["says"].roll(1, 0)
        T = int(torch.randint(2, m.cfg["turns"] + 1, ()))
        with torch.autocast("cuda", torch.bfloat16):
            out = m(D["x"], D["says"], D["on"], D["kind"], T)
        l = [FI.loss(L, place).mean() for L in out]
        total = sum(w * v for w, v in zip([.5 ** (T - 1 - t) for t in range(T)], l))
        o.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
        o.step()
        run.setdefault(n, []).append(float(l[-1]))
        if (it + 1) % 250 == 0 or it + 1 == its:
            say(it + 1, round(time.time() - t1), "s", {k: round(float(np.mean(v[-50:])), 3) for k, v in sorted(run.items())}, flush=True)
            torch.save(dict(cfg=m.cfg, m=m.state_dict(), o=o.state_dict(), g=g.get_state(), it=it + 1, seconds=time.time() - t1, book=run), where(name) + ".tmp")
            os.replace(where(name) + ".tmp", where(name))
        if (time.time() - t1) / 60 > float(kw.get("minutes", 1e9)):
            break


@torch.no_grad()
def look(name, prefix, kw, say):
    z, prv, y = (np.load(f"{prefix}_{q}.npz", allow_pickle=False) for q in ("public", "private", "replies"))
    y, H = y["replies"], len(z["banks"])
    some = np.nonzero(prv["strange"] == 0)[0]
    some = np.array([i for h in range(H) for i in some[z["history"][some] == h][:int(kw.get("each", 2))]])
    W, columns, count, memory, _ = NS.problems(z, y, some)
    s, B, place, (m, d) = CO.Shop(**W), 2 * len(some), SC.true_place(prv, some), loaded(name)
    s.columns, s.count, kind = columns, count, 1 + torch.as_tensor(z["history"][some]).cuda().repeat_interleave(2)
    for n in (int(q) for q in kw.get("totals", "16,32,64,256").split(",")):
        rows = torch.arange(n - 8, device="cuda").expand(B, -1)
        for who, k in (("its history told", kind), ("not told", kind * 0)):
            R = [SC.right(P, w, place[b]) for b, (P, w, _) in enumerate(proposed(m, s, rows, W["labels"][:, :n - 8], k))]
            v = lambda q: round(float(np.mean([r[q] for r in R])), 3)
            say(f"{n:4d} labels, {who:16s} place {v('place')} columns {v('columns')} quantity {v('quantity')} solved {np.mean([r['place'] > .5 for r in R]):.3f} rank median {np.median([r['rank'] for r in R]):.0f}, in the first ten {np.mean([r['rank'] < 10 for r in R]):.3f}")


if __name__ == "__main__":
    contract.check()
    what, name, path, *a = sys.argv[1:]
    kw, say = dict(q.split("=", 1) for q in a), (lambda *q, **k: print(*q, flush=True))
    say("card", RD.cap(float(kw.get("gb", 8))), "GB")
    train(name, path, kw, say) if what == "train" else look(name, path, kw, say)
