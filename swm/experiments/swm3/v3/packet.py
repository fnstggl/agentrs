"""The CPU worker's packet V1 (R000046/F93, R000047/F94) played by the trained reviser. python packet.py NAME DECISIONS [dir=...]
DECISIONS: name of the record of revised.py: the policies, the cheap control and the ordinary inference with their ways of buying, and all weights are the ones locked there on practice groups; nothing is chosen here. Labels come only through ``Seller``, one lot at a time;
the packet's answer key is not here and the judge is the CPU worker. Writes answers_NAME.npz (logp [arms, 96, 4, 256, 4], lots [arms, 96, 4, 2], arms) and its sha256."""
import hashlib
import json
import math
import sys
import time

import numpy as np
import torch

from swm2.v3gpu import contract, records as RD, relations as RL, solve as SO
from revise import Episodes, F, L_, S_, play
from revised import SAME, follow, policy


class Seller:
    """The packet's replies [recipients, 2, 24] behind a counter: a label leaves this object only as part of a lot that was bought"""

    def __init__(self, replies):
        self._replies, self.sold = np.asarray(replies), torch.zeros(len(replies), 2, dtype=torch.long, device="cuda")

    def buy(self, name, go):
        r = torch.arange(len(name), device="cuda")
        go = go & (self.sold[r, name] < S_)
        n = self.sold[r, name].clamp(max=S_ - 1)
        at = F + name[:, None] * L_ * S_ + n[:, None] * L_ + torch.arange(L_, device="cuda")
        y = np.full((len(name), L_), RL.C, dtype=np.int64)
        for i in go.nonzero()[:, 0].tolist():
            a = int(n[i]) * L_
            y[i] = self._replies[i, int(name[i]), a:a + L_]
        self.sold = self.sold + torch.nn.functional.one_hot(name, 2) * go[:, None]
        return at, torch.as_tensor(y, device="cuda"), go


@torch.no_grad()
def seat(first, first_y, lots, asked, donor_X, donor_y, k, d):
    """Recipients as a Bank without a single unknown label: X = first rows, lots of name 0, lots of name 1, questions (the place of the second set of questions stays empty). All tensors [recipients, ...], inputs padded to ten columns.
    ``telling``, ``column`` and ``side`` are read off the inputs: the one column whose sign separates the lots of one name from the first rows and from the lots of the other"""
    R = len(k)
    X = torch.cat([first, lots.flatten(1, 2), asked, torch.zeros_like(asked)], 1)
    y = torch.zeros(R, 1, X.shape[1], dtype=torch.uint8, device=X.device)
    y[:, 0, :F] = first_y.to(torch.uint8)
    s = torch.sign(torch.cat([first, lots.flatten(1, 2)], 1))
    score = []
    for name in (0, 1):                                                                      # rows of this name on one side of the column, everything else on the other
        i = torch.arange(s.shape[1], device=X.device)
        there = (i >= F + name * L_ * S_) & (i < F + (name + 1) * L_ * S_)
        score.append((s * torch.where(there, 1.0, -1.0)[None, :, None]).sum(1))
    score = torch.stack(score, 1).masked_fill((torch.arange(RL.D, device=X.device)[None] >= d[:, None])[:, None], 0)      # [R, 2, D]
    v, j = score.abs().flatten(1).max(1)
    telling, column = j // RL.D, j % RL.D
    side = torch.sign(score.flatten(1).gather(1, j[:, None])[:, 0])
    assert (v == s.shape[1]).all(), "no column separates the lots"
    g = dict(X=X, y=y.expand(-1, 4, -1), k=k, d=d, telling=telling, column=column, side=side, fam=torch.zeros_like(k), donor_X=donor_X, donor_y=donor_y)
    out = [RL.prepared({f: x[a:a + 48] for f, x in g.items()}) for a in range(0, R, 48)]
    return RL.Bank(**{f: torch.cat([b[f] for b in out]) for f in RL.Bank.F})


@torch.no_grad()
def run(a, blind, b, replies, plan=None, chunk=96):
    """The policy on every recipient -> answers, lots, what was heard as (labels, rows that are there)"""
    A, N, Y, O = [], [], [], []
    for c in torch.arange(len(b), device="cuda").split(chunk):
        ep = Episodes(b.pick(c), torch.full((len(c),), 3, device="cuda"))                    # kind 3 only means "the first set of questions"; no episode knows what a recipient is
        ep.host = Seller(replies[c.cpu().numpy()])
        ans, lots, _ = play(a, ep, blind, None if plan is None else plan[c])
        A.append(ans.float()), N.append(lots), Y.append(ep.y), O.append(ep.on())
    return tuple(torch.cat(x) for x in (A, N, Y, O))


def plan_of(b, telling, placebo):
    names = [True] * telling + [False] * placebo
    return torch.stack([torch.where(torch.tensor(x, device="cuda"), b.telling, 1 - b.telling) for x in names], 1) if names else torch.zeros(len(b), 0, dtype=torch.long, device="cuda")


@torch.no_grad()
def ordinary(b, replies, plan, chunk=96):
    """Controls without practice on rows bought by a fixed plan -> {name: answers}, lots"""
    out, lots = {}, []
    for c in torch.arange(len(b), device="cuda").split(chunk):
        g, s, p = b.pick(c), Seller(replies[c.cpu().numpy()]), plan[c]
        y = g.y[:, 0].long().clone()
        on = torch.zeros(len(c), RL.BOUGHT, dtype=torch.bool, device="cuda")
        on[:, :F] = True
        for t in range(p.shape[1]):
            at, l, _ = s.buy(p[:, t], torch.ones(len(c), dtype=torch.bool, device="cuda"))
            y, on = y.scatter(1, at, l), on.scatter(1, at, True)
        g.y = y[:, None].expand(-1, 4, -1)
        for n, v in RL.controls(g, torch.full((len(c),), 3, device="cuda"), on).items():
            if n != "told":                                                                  # needs what only the judge has
                out.setdefault(n, []).append(v)
        lots.append(s.sold)
    return {n: torch.cat(v) for n, v in out.items()}, torch.cat(lots)


@torch.no_grad()
def ruled(rule, b, replies, chunk=96):
    """A locked ordinary rule (learner and way of buying) on every recipient -> answers, lots"""
    A, N = [], []
    for c in torch.arange(len(b), device="cuda").split(chunk):
        g, kind = b.pick(c), torch.full((len(c),), 3, device="cuda")
        a, n = follow(rule, g, kind, Seller(replies[c.cpu().numpy()]), RL.asked(g, kind))
        A.append(a), N.append(n)
    return torch.cat(A), torch.cat(N)


def tidy(lp, k):
    """Log probabilities over the classes that exist"""
    return torch.log_softmax(lp.float().masked_fill(torch.arange(RL.C, device=lp.device)[None, None] >= k[:, None, None], -torch.inf), 2)


def mixed(p, m, w):
    return m if w == 0 else p if w == 1 else torch.logaddexp(p + math.log(w), m + math.log(1 - w))


def opened(folder):
    """The packet's open part as recipients in the order group, recipient"""
    p = np.load(f"{folder}/REVISE_V1_public.npz", allow_pickle=False)
    p = {q: p[q] for q in p.files}
    G, D = len(p["k"]), RL.D
    rows, pad = [], lambda x: np.pad(x, ((0, 0), (0, D - x.shape[1])))
    for g in range(G):
        rows.append(pad(np.random.default_rng(int(p["seed"][g])).normal(0, 1, (3072, int(p["d"][g]))).astype(np.float32)))
    X, r = np.stack(rows), np.repeat(np.arange(G), 4)
    t = lambda x: torch.as_tensor(np.asarray(x), device="cuda")
    pick = lambda i: t(np.stack([X[g][i[g]] for g in range(G)]))
    first, lots = pick(p["first"]), t(np.stack([X[g][p["lots"][g].reshape(-1)] for g in range(G)])).view(G, 2, L_ * S_, D)
    asked = t(np.stack([X[g][p["asked"][g, j]] for g in range(G) for j in range(4)]))
    i = t(r)
    return seat(first[i], t(p["first_y"].astype(np.int64))[i], lots[i], asked, t(X[:, :RL.DONOR])[i], t(p["donor_y"].astype(np.int64))[i], t(p["k"].astype(np.int64))[i], t(p["d"].astype(np.int64))[i])


if __name__ == "__main__":
    contract.check()
    name, dec, kw = *sys.argv[1:3], dict(x.split("=", 1) for x in sys.argv[3:])
    folder, t0 = kw.get("dir", f"{RD.RUNS}/packet_v1"), time.time()
    print("card", RD.cap(float(kw.get("gb", 4))), "GB", flush=True)
    D = RD.facts(f"v3_revised_{dec}")
    locked, partner = D["locked"], D["locked"]["inference"]["learner"]
    b = opened(folder)
    z = np.load(f"{folder}/REVISE_V1_replies.npz", allow_pickle=False)
    replies, crossed = (z[q].reshape(len(b), 2, L_ * S_) for q in ("replies", "crossed"))
    hit = b.said[:, :F].argmax(2) == b.y[:, 0, :F]
    print("groups", len(b) // 4, "the donor's forecast is right on", round(float(hit.float().mean()), 3), "of the first rows", round(time.time() - t0), "s", flush=True)
    arms, lots = {}, {}
    for word, q in (("cheap, mine", "cheap"), ("inference, mine", "inference"), ("output maps, mine", "maps")):
        arms[word], lots[word] = ruled(locked[q], b, replies)
    for word, learner in (("always retain", "retain"), ("discard after six", "discard")):
        o, n = ordinary(b, replies, plan_of(b, *((0, 0) if learner == "retain" else (6, 0))))
        arms[word], lots[word] = o[learner], n
    X = {s: ordinary(b, replies, plan_of(b, *p))[0][partner] for s, p in SAME.items()}
    e = D["early"]
    for w, m, who, mark in (("full", "early", e[0], int(e[2])), ("blind", "early", e[1], int(e[2])), ("full", "late", D["full"], D["steps"]), ("blind", "late", D["blind"], D["steps"])):
        a, bl = policy(who, mark)
        tag = f"{'deaf' if bl else 'full'} {m}"
        arms[tag], lots[tag] = run(a, bl, b, replies)[:2]
        arms[f"{tag} crossed"], lots[f"{tag} crossed"] = run(a, bl, b, crossed)[:2]
        for s, p in SAME.items():
            x, n, _, _ = run(a, bl, b, replies, plan_of(b, *p))
            arms[f"{tag}, {s}"], lots[f"{tag}, {s}"] = x, n
            arms[f"{tag}, {s}, with inference"], lots[f"{tag}, {s}, with inference"] = mixed(tidy(x, b.k), tidy(X[s], b.k), locked["weights"][f"{w} {m} {s}"]), n
        print(tag, "lots", round(float(lots[tag].float().sum(1).mean()), 2), "crossed", round(float(lots[f"{tag} crossed"].float().sum(1).mean()), 2), round(time.time() - t0), "s", flush=True)
    G = len(b) // 4
    lp = torch.stack([tidy(v, b.k) for v in arms.values()]).view(len(arms), G, 4, RL.ASKED, RL.C).cpu().numpy().astype(np.float32)
    n = torch.stack(list(lots.values())).view(len(arms), G, 4, 2).cpu().numpy().astype(np.int8)
    assert np.isfinite(lp).any(-1).all() and np.abs(np.exp(lp.astype(float)).sum(-1) - 1).max() < 1e-3 and n.min() >= 0 and n.max() <= S_
    out = f"{RD.RUNS}/answers_{name}.npz"
    np.savez_compressed(out, logp=lp, lots=n, arms=np.array(list(arms)))
    sha = hashlib.sha256(open(out, "rb").read()).hexdigest()
    print(out, sha, flush=True)
    RD.save(f"v3_packet_{name}", dict(decisions=dec, locked=locked, arms=list(arms), sha256=sha, lots={a: round(float(v.float().sum(1).mean()), 3) for a, v in lots.items()}, complete=True))
