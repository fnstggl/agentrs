"""One learner over a life of problems from one origin. Every new problem is begun by up to four populations of the sequential learner (relations.py), which compete by their own forecasts only:

  fresh       the first expectations, as if nothing had ever been learned
  inputs      first expectations written by the record of every input (memory.Ledger): evidence about the given axes
  directions  first expectations in coordinates of its own (factors.py): the shared map found at rest from the raw rows of earlier problems, its directions ordered by how much they matter
  programs    first expectations over quantities of its own (programs.py): small programs, written, tested and kept at rest

Over the life every kind of proposal has a track record: the evidence by which it forecast better or worse than the fresh population in earlier problems (rows were forecast before their labels). The record moves
its share in the next problem, so a memory that does not apply loses its voice, whatever it says about itself.

What is given: the kinds of proposal. What the learner does itself: finds the inputs, directions or quantities, decides by evidence which proposal to believe, goes on revising all of them, and rewrites its memories."""
import math

import numpy as np
import torch
import torch.nn as nn

from . import factors as FA
from . import memory as ME
from . import programs as PG
from . import relations as RE

ARMS = ("memory", "none", "inputs", "directions", "programs", "unwritten", "untracked", "fixed", "shuffled", "misleading", "sir", "rehearsed", "told")


class Origins(nn.Module):
    def __init__(self, ledger, K=6, M=3):
        super().__init__()
        self.ledger, self.turns = ledger, FA.Factors(K, M)
        self.shift = nn.Parameter(torch.zeros(()))                                           # trust in the record of inputs beside a third proposal; the weight of the first rows stays as trained with the record
        self.worth = nn.Parameter(torch.zeros(3))                                            # share of the quantities: constant, number of problems, what they gained at rest
        self.temper, self.keep = nn.Parameter(torch.tensor(-1.5)), nn.Parameter(torch.tensor(2.0))      # how much a unit of evidence from an earlier problem counts, how much of the record outlives a problem


def inverse_regression(ep):
    """The classical way to find the directions of one problem (sliced inverse regression, ridge 0.1): scatter of the class means of whitened inputs, in raw units"""
    B, n, D = ep["X"].shape
    Y = torch.nn.functional.one_hot(ep["y"], RE.C).float()
    Z = ep["X"] - ep["X"].mean(1, keepdim=True)
    live = (ep["sd"] > 0).float()
    l, V = torch.linalg.eigh(Z.transpose(1, 2) @ Z / n + 0.1 * torch.eye(D))
    W = V @ torch.diag_embed(l.clamp(min=1e-3) ** -0.5) @ V.transpose(1, 2) * live[:, :, None] * live[:, None]
    many = Y.sum(1)
    c = torch.einsum("bnc,bnd->bcd", Y, Z @ W) / many.clamp(min=1)[..., None]
    return raw(W @ torch.einsum("bc,bcd,bce->bde", many / n, c, c) @ W, ep["sd"])


def raw(G, sd):
    inv = torch.where(sd > 0, 1 / sd.clamp(min=1e-9), 0.0)
    G = G * inv[:, :, None] * inv[:, None]
    return G / G.diagonal(dim1=1, dim2=2).sum(1).clamp(min=1e-12)[:, None, None]


def scaled(G, sd):
    return G * sd[:, :, None] * sd[:, None]


def exchanged(f, live):
    """Kept forms with the inputs in another order"""
    ix = torch.stack([torch.cat([torch.randperm(int(l.sum()), generator=torch.Generator().manual_seed(b)), torch.arange(int(l.sum()), len(l))]) for b, l in enumerate(live)])
    return {q: (v.gather(3, ix[:, None, None].expand(-1, v.shape[1], v.shape[2], -1)) if q in "as" else v.gather(2, ix[:, None].expand(-1, v.shape[1], -1)) if q == "l"
                else v.gather(3, ix[:, None, None, :, None].expand(-1, v.shape[1], v.shape[2], -1, v.shape[4])) if q == "h" else v) for q, v in f.items()}, ix


def live_through(m, o, probs, cuts=(8, 16, 32), graph=False, arm="memory", truth=None, rest=None, maps=None, written=None, hazard=0.0):
    """``arm``: "none" (fresh population alone), "inputs", "directions" and "programs" (one memory only), "unwritten" (all but the programs), "memory" (all), "fixed" (as they were after the first problem), "shuffled" (all of another life), "misleading"
    (inputs in another order), "sir" (directions by classical inverse regression, averaged over problems), "rehearsed" (instead of the inputs' record: forms refitted on all raw rows), "told" (privileged: the
    true directions), "untracked" (all memories, without the track record). ``rest``: settings of the shared map; ``maps``: its results, if they are known already (they depend on the rows and the first
    expectations only, not on the arm); ``written``: the same for the libraries (programs.written). ``hazard``: share of the first expectation kept for "the origin has changed", whatever the track record says. -> losses [T][cuts] [B], shares of (inputs, directions) [T][cuts], metrics of every rest"""
    K, w0 = m.K, torch.log_softmax(m.w0, 0)[None]
    B, D = probs[0]["sd"].shape
    kept, rec, u, G, L, shares, found, past = None, None, None, truth if arm == "told" else None, [], [], [], []
    shared, track = FA.Shared(B, D, **(rest or {})), {n: torch.zeros(B, 1) for n in ("inputs", "directions", "programs")}
    if written is None and arm not in ("none", "inputs", "directions", "unwritten", "sir", "rehearsed", "told"):
        written = PG.written(m, probs, D, others=arm in ("shuffled", "misleading"))
    say = lambda n: 0.0 if arm == "untracked" else o.temper.exp() * track[n]
    for t, ep in enumerate(probs):
        live, use, g = (ep["sd"] > 0).float(), kept, G
        if arm == "shuffled" and t:
            use, g = None if kept is None else {q: v.roll(1, 0) for q, v in kept.items()}, raw(scaled(G, ep["sd"]).roll(1, 0), ep["sd"])
        if arm == "misleading" and t:
            use, ix = exchanged(kept, live)
            s = scaled(G, ep["sd"])
            g = raw(torch.stack([s[b][ix[b]][:, ix[b]] for b in range(B)]), ep["sd"])
        pops = [("fresh", ep, m.start(B), w0.expand(B, -1))]
        if use is not None and arm not in ("directions", "programs", "sir", "told"):
            p = o.ledger.share(rec).squeeze(-1) + o.shift if arm != "rehearsed" else torch.zeros(B, K)
            pops.append(("inputs", ep, use, w0 + p + say("inputs")))
        if g is not None and arm not in ("inputs", "programs", "rehearsed"):
            V, l = o.turns.coordinates(g, ep["sd"], t)
            f, few = o.turns.expect(m, l, live.sum(1), t if arm != "told" else 8)
            pops.append(("directions", FA.turned(ep, V), f, w0 + (o.turns.prior[0] + o.turns.prior[1] * math.log(1 + t) + o.turns.prior[2] * few.log())[:, None] + say("directions")))
        if t and arm not in ("inputs", "directions", "unwritten", "sir", "rehearsed", "told", "none"):
            w = written[1 if arm == "fixed" else t]
            z = w[{"shuffled": "shuffled", "misleading": "misleading"}.get(arm, "own")] if arm != "fixed" else first_written(w, ep, D)
            n = ep["X"].shape[1]
            pops.append(("programs", dict(ep, X=z[:, :n], Xq=z[:, n:]), m.start(B), w0 + (o.worth[0] + o.worth[1] * math.log(1 + t) + o.worth[2] * w["gain"])[:, None] + say("programs")))
        ran = []
        for name, e, f, _ in pops:
            with torch.set_grad_enabled(graph and name == "directions"):
                ran.append(FA.course(m, f, e, cuts, m.tau.exp(), o.ledger.sharp.exp(), graph and name == "directions"))
        first = torch.log_softmax(torch.cat([w for *_, w in pops], 1), 1)
        if hazard and len(pops) > 1:
            new = torch.cat([w0.expand(B, -1), torch.full((B, K * (len(pops) - 1)), -1e9)], 1)
            first = torch.logaddexp(first + math.log(1 - hazard), new + math.log(hazard))
        row, sh = [], []
        for i in range(len(cuts)):
            lw = torch.log_softmax(first + torch.cat([r[0][i][1] for r in ran], 1), 1)
            row.append(-RE.right(torch.logsumexp(torch.cat([r[0][i][0] for r in ran], 1) + lw[:, :, None, None], 1), ep["yq"]).mean(1))
            part = lw.exp().view(B, len(pops), K).sum(2)
            sh.append({n: part[:, j] for j, (n, *_) in enumerate(pops)})
        L.append(row)
        seen = [torch.logsumexp(w0 + r[0][-1][1], 1, keepdim=True).detach() for r in ran]    # evidence of every population in this problem, by itself
        track = {n: torch.sigmoid(o.keep) * track[n] + sum((e - seen[0] for (k, *_), e in zip(pops, seen) if k == n), torch.zeros(B, 1)) for n in track}
        shares.append(sh)
        if arm in ("none", "told") or (arm == "fixed" and t) or t == len(probs) - 1:
            continue
        with torch.no_grad():
            if arm == "sir":
                x = inverse_regression(ep)
                G = x if G is None else (G * t + x) / (t + 1)
            elif arm not in ("inputs", "programs", "rehearsed"):
                G = shared.rest(m, ep) if maps is None else maps[t]
            if arm not in ("directions", "programs", "sir"):
                R = ran[0][2]
                f = {q: v.detach() for q, v in ran[0][1].items()}
                if len(pops) > 1 and pops[1][0] == "inputs":                                 # of the two populations in the given axes the more believed descendants go on
                    a, b = ran[1][1], f
                    c = torch.sigmoid(lw[:, K:2 * K] - lw[:, :K])
                    blend = lambda x, y: x * c.view(c.shape + (1,) * (x.dim() - 2)) + y * (1 - c).view(c.shape + (1,) * (x.dim() - 2))
                    f = {q: blend(a[q], b[q]) for q in RE.FORM + ("h",)}
                gain = ME.score(m, f, R) - ME.score(m, m.start(B), R)
                w = torch.log_softmax(gain * R["y"].shape[1], 1)
                rec = torch.stack([gain, w.clamp(min=-9) / 9, torch.full_like(gain, math.log(1 + t + 1) / 2), torch.full_like(gain, 1.0)], -1)
                if arm == "rehearsed":
                    past.append(R)
                    kept = ME.rehearsed(m, past)
                else:
                    kept, u = o.ledger.write(m, f, R["live"], rec, u)
        if G is not None:
            found.append(G)
    return L, shares, found


def first_written(w, ep, D):
    """The programs written after the first problem, in the frame of the first problem, on later rows"""
    return torch.as_tensor(np.stack([l.quantities(np.concatenate([ep["raw"][b], ep["rawq"][b]]), D, k) for b, (l, k) in enumerate(zip(w["frames"], w["kept"]))]))


def rests(m, probs, rest=None):
    """The shared map after every problem but the last [T - 1] of [B, D, D]"""
    s = FA.Shared(*probs[0]["sd"].shape, **(rest or {}))
    with torch.no_grad():
        return [s.rest(m, ep) for ep in probs[:-1]]
