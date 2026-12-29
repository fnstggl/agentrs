"""Packet V8 of the CPU worker, answered by an ordinary reader written apart from theirs. No learned part. python fork8.py PACKET.npz OUT_PREFIX [banks=new,replay trust=1 gb=5 judge=1]
What changed beyond the border: nothing, one of the donor's two quantities is read from ANY other ordered pair of columns, or computed by ANOTHER WORD of the bank. All changes times 32 draws of the units are listed; a label weighs them through the donor's
law (his 1024 rows solved once, as a table over his two quantities). Two lots of four are bought one after the other through episode.research_episode; one change is committed at 16 labels as a bank.Grafted graph and refitted by episode.deploy on its own 16 and on
the common 32 rows. ``knowing``: the prior of somebody who knows how such problems are made (R000070/F118).
Units: every column is centred and scaled by the 256 questions' inputs (public, half inside and half beyond the border), the rest is a belief of 32 draws; the donor's by his 1024 rows.
OUT_PREFIX_BANK.npz: change, lots, change_crossed, lots_crossed, words (the donor's words as read here), logp, arms, bank. Keys are opened by the judge's part at the end only (practice packets)."""
import math
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from swm2.v3gpu import bank as BK, contract, episode as E, forge as FO, inventor as I, records as RD, tables as TB
import evidence
import twofold as T2

BANKS, DRAWS, KEPT = ("four", "new", "replay", "foreign"), 32, 512


def opened(f):
    z = dict(np.load(f, allow_pickle=False))
    bank = z["pool"].astype(np.float32)[z["place"]]
    return z, bank, z["donor_half"].astype(np.float32) * z["donor_scale"] + z["donor_zero"]


class Reader:
    """One group, one bank: the donor's law and everything that may have changed, for ``n`` recipients that hear different labels"""

    def __init__(self, z, bank, donor, g, seed=0):
        t = lambda v, dt=torch.float32: torch.as_tensor(np.asarray(v)).to("cuda", dt)
        self.d, self.k, d = int(z["d"][g]), int(z["k"][g]), int(z["d"][g])
        X, ask = t(donor[g][:, :d]), t(z["asked"][g][:, :d])
        m, s = ask.mean(0), ask.std(0)
        flag = lambda x, v: torch.cat([(x - m) / s, v[:, None]], 1)
        self.away = t(z["away"][g], torch.bool)
        self.X = torch.cat([(X - X.mean(0)) / X.std(0), -torch.ones(len(X), 1, device="cuda")], 1)
        self.first, self.lots, self.asked = flag(t(z["first"][g][:, :d]), -torch.ones(8, device="cuda")), flag(t(z["lots"][g][:, :d]), torch.ones(24, device="cuda")), flag(ask, torch.where(self.away, 1., -1.))
        self.y, self.first_y = t(z["donor_y"][g], torch.long), t(z["first_y"][g], torch.long)
        self.T, self.slots = BK.units(t(bank[g])), t(z["binding"][g].reshape(-1), torch.long)
        ok = torch.arange(I.C, device="cuda") < self.k
        b = SimpleNamespace(B=1, T=8, dev="cuda", donor_X=self.X[None], donor_y=self.y[None], tables=self.T[None], slots=self.slots[None], classes=ok[None])
        self.nodes = BK.donors(b)[0]
        q = torch.stack([self.value(self.X[None], i, *self.slots[2 * i:2 * i + 2].tolist(), int(self.nodes[i]))[0] for i in (0, 1)], 1)
        u = I.GRID.cuda()
        grid = torch.stack(torch.meshgrid(u, u, indexing="ij"), -1).flip(-1).reshape(1, -1, 2)
        self.law = TB.solved(q[None], grid, self.y[None], torch.ones(1, len(q), dtype=torch.bool, device="cuda"), ok[None]).transpose(1, 2).view(1, I.C, I.BINS, I.BINS).clamp(min=-12)
        B = [tuple(self.slots[2 * i:2 * i + 2].tolist()) for i in (0, 1)]
        self.changes = [(0, 0, 0, 0)] + [(1, i, a, c) for i in (0, 1) for a in range(d) for c in range(d) if a != c and (a, c) != B[i]] + [(2, i, j, o) for i in (0, 1) for j in range(8) for o in (0, 1) if 2 * j + o != int(self.nodes[i])]
        c = torch.tensor(self.changes, device="cuda")
        self.prior = {"open": -math.log(3) - torch.stack([(c[:, 0] == v).sum().float().log() for v in range(3)])[c[:, 0]]}
        used, w = set(sum(B, ())), self.prior["open"].exp()                                  # the rule of R000070: nine tenths on the donor's other word and on pairs without a column of his
        for v, good in ((1, [e[0] == 1 and not used & set(e[2:]) for e in self.changes]), (2, [e[0] == 2 and e[2] == int(self.nodes[1 - e[1]]) // 2 for e in self.changes])):
            good, on = torch.tensor(good, device="cuda"), c[:, 0] == v
            if bool(good.any()) and (v == 1 or int(self.nodes[0]) // 2 != int(self.nodes[1]) // 2):
                w = torch.where(on, w[on].sum() * (.1 / on.sum() + .9 * good / good.sum()), w)
        self.prior["knowing"] = w.log()
        g_ = torch.Generator("cuda").manual_seed(seed * 7919 + g)
        n = len(ask)
        self.shift, self.scale = torch.randn(DRAWS, 1, d, device="cuda", generator=g_) / math.sqrt(n), torch.exp(torch.randn(DRAWS, 1, d, device="cuda", generator=g_) / math.sqrt(2 * n))
        at = lambda i: self.slots[2 * i:2 * i + 2].tolist()                                  # every change as numbers: quantity (-1: none), two columns, word
        self.table = torch.tensor([(-1, 0, 1, 0) if e[0] == 0 else (e[1], e[2], e[3], int(self.nodes[e[1]])) if e[0] == 1 else (e[1], *at(e[1]), 2 * e[2] + e[3]) for e in self.changes], device="cuda")
        self.rows = torch.cat([self.quantities(self.lots, h) for h in torch.arange(len(self.changes) * DRAWS, device="cuda").split(8192)])
        self.old_first, self.old_asked = self.unchanged(self.first), self.unchanged(self.asked)

    def drawn(self, X):
        """Rows under every draw of the units: [draws, n, d + 1]"""
        return torch.cat([(X[None, :, :-1] - self.shift) / self.scale, X[None, :, -1:].expand(DRAWS, -1, -1)], 2)

    def read(self, x, y, node):
        """Words node [N] (place * 2 + order) at values x, y [N, n] -> [N, n], linear between the points of the table"""
        x, y = torch.where(node[:, None] % 2 == 1, y, x), torch.where(node[:, None] % 2 == 1, x, y)
        u, v = (((q.clamp(-4, 4) + 4) * 8) for q in (x, y))
        i, j = u.long().clamp(max=63), v.long().clamp(max=63)
        p, q, w, T = u - i, v - j, (node // 2)[:, None], self.T.flatten(1)
        return ((1 - p) * (1 - q) * T[w, i * 65 + j] + p * (1 - q) * T[w, (i + 1) * 65 + j] + (1 - p) * q * T[w, i * 65 + j + 1] + p * q * T[w, (i + 1) * 65 + j + 1]).clamp(-4, 4)

    def value(self, X, i, a, b, node):
        """[draws, n]"""
        return self.read(X[..., a], X[..., b], torch.full((len(X),), node, device="cuda"))

    def unchanged(self, X):
        Z = self.drawn(X)
        return torch.stack([self.value(Z, i, *self.slots[2 * i:2 * i + 2].tolist(), int(self.nodes[i])) for i in (0, 1)], 2)

    def quantities(self, X, h):
        """Hypotheses h [N] (change * DRAWS + draw) at rows X: [N, n, 2], as if all rows lay beyond the border"""
        j, s, Z, old = h // DRAWS, h % DRAWS, self.drawn(X), self.unchanged(X)
        q, e, r = old[s].clone(), self.table[j], torch.arange(len(X), device="cuda")[None]
        new = self.read(Z[s[:, None], r, e[:, 1:2]], Z[s[:, None], r, e[:, 2:3]], e[:, 3])
        for i in (0, 1):
            q[..., i] = torch.where((e[:, 0] == i)[:, None], new, q[..., i])
        return q

    def says(self, q):
        """q [N, n, 2] -> log probabilities [N, n, C]"""
        return T2.decode(q[None, ..., 0], q[None, ..., 1], self.law, torch.tensor([self.k], device="cuda"))[0]


class Listed:
    """Policy for forge.episode, all recipients of a group at once (the group is given n times side by side)"""

    def __init__(self, reader, prior="open", trust=1., given=None):
        self.R, self.prior, self.trust, self.given = reader, prior, trust, given

    def begin(self, shop, rng):
        R, self.B, self.g, self.free, self.bought = self.R, shop.B, rng, ~shop.taken, torch.zeros(shop.B, 0, dtype=torch.long, device="cuda")
        self.P = R.says(R.rows).view(len(R.changes), DRAWS, 24, I.C)
        first = R.says(R.old_first)[:, torch.arange(8), R.first_y].sum(1)                    # the first rows say something about the units only
        self.w = (R.prior[self.prior][:, None] + self.trust * first[None])[None].expand(self.B, -1, -1).clone()

    def ask(self, lot):
        w = self.w.flatten(1)
        key = (w - torch.log(-torch.log(torch.rand(w.shape, device="cuda", generator=self.g).clamp(1e-20, 1 - 1e-7)))).topk(KEPT + 1, 1)
        h, v = key.indices[:, :KEPT], w.gather(1, key.indices[:, :KEPT])
        v = v - torch.log(-torch.expm1(-torch.exp(v - key.values[:, KEPT:])))                # an unbiased draw by weight
        P = self.P.flatten(0, 1)[h]                                                          # [B, KEPT, 24, C]
        if self.given is None:
            A = torch.stack([self.R.says(self.asked(q)) for q in h])
            j = I.worth(P, v, A, self.free, lot, self.g)
        else:
            j = self.given[:, self.bought.shape[1]:self.bought.shape[1] + lot]
        r = torch.arange(self.B, device="cuda")[:, None]
        self.free = self.free.scatter(1, j, False)
        self.bought = torch.cat([self.bought, j], 1)
        return j, torch.logsumexp(P[r, :, j] + torch.log_softmax(v, 1)[:, None, :, None], 2)

    def asked(self, h):
        """Values at the questions of hypotheses h [N]: [N, 256, 2]"""
        R = self.R
        return torch.where(R.away[None, :, None], R.quantities(R.asked, h), R.old_asked[h % DRAWS])

    def listen(self, j, y):
        for b in range(self.B):
            self.w[b] += self.trust * self.P[:, :, j[b], y[b]].sum(2)

    def belief(self):
        return torch.softmax(torch.logsumexp(self.w, 2), 1)

    def forecast(self):
        """The mixture of all changes: log probabilities [B, 256, 4]"""
        out = []
        for b in range(self.B):
            p = torch.softmax(self.w[b].flatten(), 0)
            h = torch.multinomial(p, 2048, replacement=True, generator=torch.Generator("cuda").manual_seed(b))
            out.append(torch.logsumexp(self.R.says(self.asked(h)), 0) - math.log(2048))
        return torch.stack(out)

    def artifact(self, shop):
        return self.graph([self.R.changes[int(j)] for j in self.belief().argmax(1)])

    def graph(self, changes):
        R, code, far = self.R, [], []
        for e in changes:
            s = R.slots.clone()
            if e[0] == 1:
                s[2 * e[1]], s[2 * e[1] + 1] = e[2], e[3]
            word = int(R.nodes[e[1]]) if e[0] == 1 else 2 * e[2] + e[3]
            code.append(0 if e[0] == 0 else BK.named(8, e[1], word // 2, word % 2, 0)), far.append(s)
        n = len(changes)
        return BK.Grafted(R.T.expand(n, -1, -1, -1), R.slots.expand(n, -1), R.nodes.expand(n, -1), torch.tensor(code, device="cuda"), torch.stack(far))


def shop(R, true, heard):
    n = len(true)
    many = lambda v: v[None].expand(n, *v.shape)
    return FO.Shop(first=many(R.first), first_y=many(R.first_y), open_=many(R.lots), asked=many(R.asked), donor_X=many(R.X), donor_y=many(R.y), k=torch.full((n,), R.k, device="cuda"), slots=many(R.slots), tables=many(R.T),
                   missing=torch.zeros(n, dtype=torch.long, device="cuda"), labels=true, heard=heard)


def law_kept(R, changes, y, trust=1.):
    """The other export: the donor's law stays as it is under the committed change, and only the belief about the units moves, by the 8 first and all 24 further labels -> log probabilities [3, 256, 4]"""
    j = torch.tensor([R.changes.index(tuple(e)) for e in changes], device="cuda")
    h = j[:, None] * DRAWS + torch.arange(DRAWS, device="cuda")
    first = R.says(R.old_first)[:, torch.arange(8), R.first_y].sum(1)
    P = R.says(R.rows[h].flatten(0, 1)).view(3, DRAWS, 24, I.C)
    w = torch.log_softmax(trust * (first[None] + P.gather(3, y[:, None, :, None].expand(-1, DRAWS, -1, 1))[..., 0].sum(2)), 1)
    q = torch.stack([torch.where(R.away[None, :, None], R.quantities(R.asked, k), R.old_asked[k % DRAWS]) for k in h])
    return torch.logsumexp(R.says(q.flatten(0, 1)).view(3, DRAWS, -1, I.C) + w[..., None, None], 1)


@torch.no_grad()
def answer(z, bank, donor, g, trust, seed=0):
    """-> what goes back for one group, and the refits of my own deployment"""
    R, y = Reader(z, bank, donor, g, seed), torch.as_tensor(z["replies"][g].astype(int), device="cuda")
    out, logp = {}, {}
    common = lambda s: s.fitted(R.lots[None].expand(3, -1, -1), y)

    def run(prior, heard=None, given=None):
        s = shop(R, y, heard)
        art, trace, p = E.research_episode(None, s, FO.Budget((4, 4)), torch.Generator("cuda").manual_seed(seed * 101 + g), policy=Listed(R, prior, trust, given))
        return s, art, p, [R.changes[int(j)] for j in p.belief().argmax(1)]

    def put(name, art, s):
        for fit, q in (("own 16", s), ("own 32", common(s))):
            logp[f"{name}: {fit}"] = E.deploy(art, q, None, None, None, donor=False)
            logp[f"{name}: {fit}, donor's rows too"] = E.deploy(art, q, None, None, None, donor=True)
    for prior in ("open", "knowing"):
        s, art, p, e = run(prior)
        put(prior, art, s), put(f"keep, rows of {prior}", p.graph([(0, 0, 0, 0)] * 3), s)      # KEEP on the very rows it is compared on (R000075/F123)
        logp[f"{prior}: its 16"] = p.forecast()
        logp[f"{prior}: law and 32"] = law_kept(R, e, y)
        _, _, c, x = run(prior, heard=y.roll(-1, 0))                                         # the next recipient's replies, the same draws
        put(f"{prior}, crossed", c.graph(x), s)                                              # decided by foreign replies, fitted on the rows and labels of the own purchase
        s2, art2, p2, e2 = run(prior)
        assert e2 == e and torch.equal(s2.rows, s.rows), "not restored"
        out[prior] = dict(change=e, lots=s.rows.view(3, 2, 4).tolist(), change_crossed=x, lots_crossed=c.bought.view(3, 2, 4).tolist(), share=p.belief().max(1).values.tolist())
    for prior, name in (("knowing", "first eight, knowing"), ("open", "first eight")):       # the first eight offers, the same for all banks (F116), with either prior
        s, _, p, e = run(prior, given=torch.arange(8, device="cuda").expand(3, -1))
        _, _, c, x = run(prior, given=torch.arange(8, device="cuda").expand(3, -1), heard=y.roll(-1, 0))
        out[name] = dict(change=e, change_crossed=x)
    put("first eight", p.graph(e), s), put("first eight, crossed", c.graph(x), s), put("keep, first eight", p.graph([(0, 0, 0, 0)] * 3), s)
    return out, {k: v.cpu() for k, v in logp.items()}, R.nodes.tolist()


if __name__ == "__main__":
    contract.check()
    packet, prefix, kw, t0 = sys.argv[1], sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 5))), "GB", flush=True)
    z, banks, donor = opened(packet)
    G, trust, rec, all_ = int(kw.get("groups", len(z["k"]))), float(kw.get("trust", 1)), {}, {}
    for b in kw.get("banks", "new,replay").split(","):
        rows, L, words = [], {}, []
        for g in range(G):
            o, l, w = answer(z, banks[:, BANKS.index(b)], donor, g, trust)
            rows.append(o), words.append(w)
            for k, v in l.items():
                L.setdefault(k, []).append(v)
            if g % 16 == 15:
                print(b, g + 1, round(time.time() - t0), "s", flush=True)
        L = {k: torch.stack(v) for k, v in L.items()}                                        # [groups, 3, 256, 4]
        f = lambda who, k: np.array([r[who][k] for r in rows])
        send = [f"{who}: {what}" for who in ("open", "knowing") for what in ("its 16", "own 16", "own 32", "law and 32")]      # forecasts beside the changes: forecast credit only
        for who, tail in (("open", ""), ("knowing", "_knowing")):
            np.savez_compressed(f"{prefix}_{b}{tail}.npz", change=f(who, "change"), lots=f(who, "lots"), change_crossed=f(who, "change_crossed"), lots_crossed=f(who, "lots_crossed"), bank=np.array(b), words=np.array(words),
                                change_first_eight=f("first eight" + ", knowing" * (who == "knowing"), "change"), change_first_eight_crossed=f("first eight" + ", knowing" * (who == "knowing"), "change_crossed"), arms=np.array([a for a in send if a.startswith(who)]), logp=torch.stack([L[a] for a in send if a.startswith(who)]).half().numpy())
        if kw.get("judge") == "1":                                                           # practice only: the packet holds its keys
            yq, kind, hist = torch.as_tensor(z["key_yq"][:G].astype(int)), torch.as_tensor(z["key_kind"][:G]), torch.as_tensor(z["history"][:G])
            loss = {k: -v.gather(3, yq[..., None])[..., 0].clamp(min=math.log(1e-4)).mean(2).gather(1, kind.argsort(1)) for k, v in L.items()}      # [groups, (stable, rebound, swapped)]
            by = lambda v: torch.stack([v[hist == h].mean(0) for h in hist.unique()])        # histories are the units
            for k, v in loss.items():
                print("   ", b, k.ljust(44), [round(float(x), 4) for x in v.mean(0)], round(float(v.mean()), 4), flush=True)
            n = len(hist.unique())
            over = {f"{x} over {y_}, {fit}, {part}": evidence.pair(by(loss[f"{y_}: {fit}"])[:, at].mean(1), by(loss[f"{x}: {fit}"])[:, at].mean(1), min(n, 16)) for part, at in (("changed", [1, 2]), ("stable", [0])) for fit in ("own 16", "own 32") for x, y_ in
                    (("open", "keep, rows of open"), ("open", "open, crossed"), ("knowing", "keep, rows of knowing"), ("knowing", "open"), ("first eight", "keep, first eight"), ("first eight", "first eight, crossed"))}
            for k, v in over.items():
                print("       ", b, k.ljust(52), v, flush=True)
            right = lambda r, g, i: (r[0] == 0 if z["key_kind"][g, i] == 0 else r[0] == 1 and r[1] == z["key_node"][g] and set(r[2:]) == set(z["key_other"][g][z["key_node"][g]].tolist()) if z["key_kind"][g, i] == 1 else
                                     r[0] == 2 and r[1] == z["key_node"][g] and z["key_like"][g, BANKS.index(b), r[2], 2] > .5)
            hit = {who: [round(float(np.mean([right(rows[g][who]["change"][i], g, i) for g in range(G) for i in range(3) if z["key_kind"][g, i] == q])), 3) for q in range(3)] for who in ("open", "knowing", "first eight")}
            print("   ", b, "right changes (stable, rebound, swapped)", hit, flush=True)
            all_[b] = loss
            rec[b] = dict(loss={k: [round(float(x), 4) for x in v.mean(0)] for k, v in loss.items()}, over=over, right=hit, by_group={k: [[round(float(x), 4) for x in r] for r in v] for k, v in loss.items()})
    print("done", round(time.time() - t0), "s", flush=True)
    if "new" in rec and "replay" in rec:                                                     # more kinds of experience: the bank in the graph as it is, and what the decision adds to it
        for part, at in (("changed", [1, 2]), ("stable", [0])):
            for k in ("open: own 16", "open: own 32", "first eight: own 16", "first eight: own 32"):
                who = k.split(":")[0]
                a = {b: by(all_[b][k])[:, at].mean(1) for b in all_}
                q = {b: by(all_[b][k.replace("open:", "keep, rows of open:").replace("first eight:", "keep, first eight:")])[:, at].mean(1) for b in all_}
                c = {b: by(all_[b][k.replace(who, who + ", crossed")])[:, at].mean(1) for b in all_}
                rec.setdefault("new over replay", {})[f"{k}, {part}"] = v = dict(whole=evidence.pair(a["replay"], a["new"], min(n, 16)), kept_graph=evidence.pair(q["replay"], q["new"], min(n, 16)),
                    gain_of_the_change=evidence.pair(q["new"] - a["new"], q["replay"] - a["replay"], min(n, 16)), harm_of_crossing=evidence.pair(c["new"] - a["new"], c["replay"] - a["replay"], min(n, 16)))
                print("    new over replay", k.ljust(22), part.ljust(8), v, flush=True)
    if rec:
        RD.save("v3_fork8_" + prefix.split("/")[-1], dict(packet=packet.split("/")[-1], groups=G, trust=trust, results=rec, complete=True))
