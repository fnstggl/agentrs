"""Is there room for a learner in the world of broken priors (relations.py)? python rooms.py [looks=192]: loss of ordinary answers by kind and by lots bought, on groups with practice laws and with fresh laws; and with the replies of
another recipient (feedback crossed: holds hears reversed, reversed hears other, other and no value hear holds)."""
import sys

import torch

from swm2.v3gpu import records as RD, relations as RL
from evidence import pair
from revise import bank_of

HEARS = torch.tensor([1, 2, 0, 0])


def priced(bank, telling, placebo, crossed=False, chunk=256):
    """{learner: [G, 4] loss + price}"""
    G, out = len(bank), {}
    i, kind = torch.arange(G, device="cuda").repeat_interleave(4), torch.arange(4, device="cuda").repeat(G)
    for c in torch.arange(4 * G, device="cuda").split(chunk):
        g, k = bank.pick(i[c]), kind[c]
        at, r = RL.asked(g, k), torch.arange(len(c), device="cuda")
        t = g.y[r, k].long().gather(1, at)
        if crossed:
            h = HEARS.cuda()[k]
            g.y = g.y.clone()
            keep = g.y[r, k].clone()
            keep[:, :RL.BOUGHT] = g.y[r, h][:, :RL.BOUGHT]
            g.y[r, k] = keep
        for n, a in RL.controls(g, k, RL.bought(g, telling, placebo), at).items():
            out.setdefault(n, []).append(-a.gather(2, t[..., None])[..., 0].clamp(min=-9.21).mean(1))
    return {n: torch.cat(v).view(G, 4).cpu() + RL.PRICE * (telling + placebo) for n, v in out.items()}


if __name__ == "__main__":
    print("card", RD.cap(4), "GB", flush=True)
    looks = int(dict(a.split("=") for a in sys.argv[1:]).get("looks", 192))
    for word, b in (("practice laws", bank_of("look", 1, looks, RL.PRACTICE)), ("fresh laws", bank_of("look", 2, looks, RL.FRESH))):
        R = {p: priced(b, *p) for p in ((0, 0), (1, 0), (2, 0), (4, 0), (6, 0), (0, 4))}
        for p, r in R.items():
            print(word, "lots", p, {n: (round(float(v.mean()), 3), [round(float(x), 3) for x in v.mean(0)]) for n, v in r.items()}, flush=True)
        best = min(((float(r[n].mean()), n, p) for p, r in R.items() for n in ("retain", "discard", "gate", "local")))
        mix = min((float(r["mixture"].mean()), p) for p, r in R.items())
        a, m = R[best[2]][best[1]].mean(1), R[mix[1]]["mixture"].mean(1)
        print(word, "best control", best, "mixture", mix, "gain", pair(a, m, 8), "relative", round(float(1 - m.mean() / a.mean()), 3), "crossed", pair(a, priced(b, *mix[1], crossed=True)["mixture"].mean(1), 8), flush=True)
