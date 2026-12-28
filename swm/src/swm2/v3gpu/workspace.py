"""The recurrent scientific workspace and the heads that act from it.

State: typed slots (hypotheses, evidence, uncertainty, candidate computations, history of the investigation, retrieved abstractions) and one token for every labelled row, carried from stage to stage.
A stage runs the same four blocks ``depth`` times over the whole state and writes through a gate. ``kind``: "shared" recurrent; "untied" the same amount of computation with weights of its own in every
pass; "flat" one pass over as many different blocks. Heads: next action and its value, belief in every hypothesis, forecasts of outcomes that have not been paid for yet, direct answers (a baseline and a teacher of the
trunk, never deployed), and the writer of graphs, starting weights and learning rules (``Writer``)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import graph as G
from . import keyed as KE
from . import learn as LE
from .worlds import CH

TYPES = dict(hypotheses=8, evidence=16, uncertainty=8, candidates=16, history=8, retrieved=8)
C = 4


def norm(x):
    return F.rms_norm(x, (x.shape[-1],), eps=1e-6)


class Block(nn.Module):
    """Gated attention and SwiGLU as in the recurrent transformer of v2 (core.Block). ``kv``: read from there instead of from the state itself."""

    def __init__(self, d, heads):
        super().__init__()
        self.h, m = heads, int(math.ceil(4 * d * 2 / 3 / 64) * 64)
        self.gq, self.kv, self.o = nn.Linear(d, 2 * d, bias=False), nn.Linear(d, 2 * d, bias=False), nn.Linear(d, d, bias=False)
        self.up, self.down = nn.Linear(d, 2 * m, bias=False), nn.Linear(m, d, bias=False)
        for l in (self.gq, self.kv, self.o, self.up, self.down):
            nn.init.trunc_normal_(l.weight, std=1 / math.sqrt(l.in_features), a=-3, b=3)
        with torch.no_grad():
            self.o.weight.mul_(0.3)
            self.down.weight.mul_(0.3)

    def forward(self, x, kv=None, mask=None):
        a = norm(x)
        c = a if kv is None else norm(kv)
        B, n, d = x.shape
        sp = lambda t: t.reshape(B, -1, self.h, d // self.h).transpose(1, 2)
        g, q = self.gq(a).chunk(2, -1)
        k, v = self.kv(c).chunk(2, -1)
        r = F.scaled_dot_product_attention(sp(q), sp(k), sp(v), None if mask is None else mask[:, None, None]).transpose(1, 2).reshape(B, n, d)
        x = x + self.o(torch.sigmoid(g) * r)
        g, u = self.up(norm(x)).chunk(2, -1)
        return x + self.down(F.silu(g) * u)


class Gate(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.g = nn.Linear(2 * d, d)
        nn.init.zeros_(self.g.weight)
        nn.init.constant_(self.g.bias, 1.0)

    def forward(self, s, new):
        c = new - s
        return s + torch.sigmoid(self.g(torch.cat([norm(s), norm(c)], -1))) * c


class Rows(nn.Module):
    """One example -> one token. The positions of an example see each other first, together with its answer."""

    def __init__(self, d, dr=128, layers=2):
        super().__init__()
        self.x, self.pos, self.y = nn.Linear(CH, dr), nn.Parameter(torch.randn(G.L, dr) * 0.5), nn.Embedding(C + 1, dr)
        self.net, self.out = nn.ModuleList(Block(dr, 4) for _ in range(layers)), nn.Linear(G.L * dr, d)

    def forward(self, X, y=None):
        """X [B, n, L, >= CH], y [B, n] or None for rows without an answer"""
        return checkpoint(self.encode, X, y, use_reentrant=False) if torch.is_grad_enabled() else self.encode(X, y)

    def encode(self, X, y):
        B, n = X.shape[:2]
        lab = self.y(torch.full((B, n), C, device=X.device) if y is None else y)
        t = (self.x(X[..., :CH]) + self.pos + lab[:, :, None]).flatten(0, 1)
        for b in self.net:
            t = b(t)
        return self.out(norm(t).flatten(1)).view(B, n, -1)


ACTIONS = ("deploy", "think", "observe", "probe", "revise", "retrieve")
FEED = 1 + C + 1                                                                             # of one row for one hypothesis: loss when it was held back, truth minus forecast for every class, known or not


class Investigator(nn.Module):
    """phi. Persistent state: typed slots and a token for every labelled row."""

    def __init__(self, d=384, blocks=4, depth=2, kind="shared", types=None, K=8, heads=None, dr=128, cards=False, notes=False, edit=False, e=256, ask=None):
        super().__init__()
        types = {**TYPES, "hypotheses": K, **(types or {})}
        self.cfg = dict(d=d, blocks=blocks, depth=depth, kind=kind, types=types, K=K, heads=heads or d // 64, dr=dr, **(dict(cards=True) if cards else {}), **(dict(notes=True) if notes else {}), **(dict(edit=True) if edit else {}), **(dict(e=e) if e != 256 else {}), **(dict(ask=ask) if ask else {}))
        self.d, self.depth, self.kind, self.K, self.types, self.ask_ = d, depth, kind, K, types, ask or blocks      # ``ask``: how many of the last blocks answer questions
        at, self.where = 0, {}
        for k, n in types.items():
            self.where[k] = slice(at, at + n)
            at += n
        self.S, self.blocks = at, blocks
        self.slots, self.rows = nn.Parameter(torch.randn(at, d)), Rows(d, dr)
        self.net = nn.ModuleList(Block(d, heads or d // 64) for _ in range(blocks if kind == "shared" else blocks * depth))
        self.gates = nn.ModuleList(Gate(d) for _ in range(depth if kind == "untied" else 1))
        self.surprise, self.now = nn.Linear(2, d), nn.Linear(6, d)
        # every hypothesis reads the rows through its own mistakes
        self.mine, self.fed = nn.Linear(d, dr), nn.Linear(FEED, dr)
        self.ask, self.own = nn.Linear(d, dr), nn.MultiheadAttention(dr, 4, batch_first=True)
        self.told, self.tried = nn.Linear(dr, d), nn.Linear(TRIED, d)
        self.event = nn.Sequential(nn.Linear(len(ACTIONS) + 6, d), nn.SiLU(), nn.Linear(d, d))
        self.answer, self.belief = nn.Linear(d, C), nn.Linear(d, 1)
        self.expect = nn.Linear(d, 4)                                                        # of a trial: mean and log spread of the loss on held-back rows; and how it will change with the next rows
        self.expect_rows, self.act, self.value = nn.Linear(d, 2), nn.Linear(2 * d, len(ACTIONS)), nn.Linear(2 * d, len(ACTIONS))
        for l in (self.surprise, self.belief, self.act, self.value, self.told, self.tried, self.expect, self.expect_rows):
            nn.init.zeros_(l.weight)
            nn.init.zeros_(l.bias)
        self.writer = Writer(d, K, e)
        if cards:                                                                            # what a graph that nobody has paid for would lose on this problem: a question like an unlabelled row
            self.card, self.rate = nn.Linear(self.writer.e, d), nn.Linear(d, 2)
            nn.init.zeros_(self.rate.weight)
            nn.init.zeros_(self.rate.bias)

        if notes:                                                                            # graphs that were trained on this problem, and children that were not (lab.py)
            e = self.writer.e
            self.note, self.sign, self.kin, self.scene = nn.Linear(e + NOTE + dr, d), nn.Linear(2 * FEED, dr, bias=False), nn.Linear(e + KIN, d), nn.Linear(4, d)
            self.child, self.gain = nn.Linear(e, d), nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 2))
            for l in (self.kin, self.scene, self.gain[2]):
                nn.init.zeros_(l.weight)
                nn.init.zeros_(l.bias)

        if edit:
            self.editor = Editor(d, self.writer.e)

    def study(self, X, y, k, notes, kids=None, depth=None, rows=True, heard=True, errors=True):
        """What would unpaid children of trained graphs lose on this problem?
        X [B, n, ..], y [B, n]: labelled rows that were held back from all trainings; k [B] classes. ``notes``: whole [B, G, e], held [B, G], said [B, G, n, C] (log probabilities of the trained graphs on these rows), parent [B, G] (-1: none),
        flops [B, G], on [B, G]. ``kids``: whole [B, m, e], parent [B, m], cut [B, m], flops [B, m]. -> [B, m, 2]: forecast of (loss - loss of the graph that is best by held rows) / GAIN, log spread.
        Without ``kids``: the slots and the tokens of the notes after thinking, from which children are written (``Editor``).
        ``rows``, ``heard``, ``errors`` False: the rows, everything about the outcomes, or only the errors row by row are not shown."""
        B, G_, n = *notes.held.shape, y.shape[1]
        E = self.label(X, y, torch.full(y.shape, torch.nan, device=y.device))
        on, big = notes.on, torch.finfo(torch.float32).max
        h = notes.held.float()
        best = h.masked_fill(~on, -big).max(1, keepdim=True).values
        mean = (h * on).sum(1, keepdim=True) / on.sum(1, keepdim=True)
        dev = (((h - mean) * on) ** 2).sum(1, keepdim=True).div(on.sum(1, keepdim=True)).sqrt().clamp(min=1e-3)
        up = lambda v, j: v.gather(1, j.clamp(min=0)) * (j >= 0)                                # of the parent; 0 if there is none
        rank = (h[:, :, None] < h.masked_fill(~on, -big)[:, None]).float().sum(2) / on.sum(1, keepdim=True)
        lf = torch.log10(notes.flops.float().clamp(min=1)) - 3
        st = torch.stack([(h - best).clamp(min=-1.5), h + torch.log(k.float())[:, None], ((h - mean) / dev).clamp(-4, 4), rank, ((h - up(h, notes.parent)) * (notes.parent >= 0)).clamp(-1, 1), (notes.parent >= 0).float(), lf], -1)
        a = notes.said.float()
        t = y[:, None].expand(B, G_, n)
        l = -a.gather(3, t[..., None])[..., 0].clamp(max=7)
        f = torch.cat([l[..., None], torch.nn.functional.one_hot(t, C).float() - a.exp(), torch.ones_like(l)[..., None]], -1)
        m = (f * on[..., None, None]).sum(1, keepdim=True) / on.sum(1)[:, None, None, None]
        sig = torch.einsum("bnr,bgnr->bgr", self.mine(norm(E)).float(), self.sign(torch.cat([f, f - m], -1)).float()) / n      # which rows a graph gets wrong, and wrong in its own way
        if not errors:
            sig = sig * 0
        N = self.note(torch.cat([notes.whole, st.to(notes.whole.dtype), norm(sig).to(notes.whole.dtype)], -1))
        q = None
        info = torch.zeros(B, 6, device=y.device)
        scene = torch.stack([torch.log(k.float()), torch.full_like(h[:, 0], n).log() / 5, on.sum(1).float().log() / 5 * heard, (best[:, 0] + torch.log(k.float())) * heard], 1)
        Z = self.slots[None].expand(B, -1, -1) + self.scene(scene)[:, None]
        see = torch.cat([torch.ones(B, n, dtype=torch.bool, device=y.device) & rows, on & heard], 1)
        if kids is None:
            Z, E, _ = self.think(Z, torch.cat([E, N], 1), see, info, None, depth)
            return Z, E[:, n:]
        j = kids.parent.clamp(min=0)
        has = (kids.parent >= 0).float()
        kst = torch.stack([up(st[..., i], kids.parent) for i in (0, 1, 2, 3)] + [has, kids.cut.float() / G.N, torch.log10(kids.flops.float().clamp(min=1)) - 3, torch.log10(kids.flops.float().clamp(min=1)) - 3 - up(lf, kids.parent)], -1)
        if not heard:
            kst = kst * torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], device=kst.device)
        q = self.child(kids.whole) + self.kin(torch.cat([notes.whole.gather(1, j[..., None].expand(-1, -1, notes.whole.shape[2])) * has[..., None], kst.to(notes.whole.dtype)], -1))
        if heard:
            q = q + N.gather(1, j[..., None].expand(-1, -1, self.d)) * has[..., None]
        _, _, q = self.think(Z, torch.cat([E, N], 1), see, info, q, depth)
        return self.gain(norm(q)).float()

    def study_flops(self, n, notes, kids, depth=None):
        """Of ``study``: the state is thought through once, every child is one question to it; embeddings of the graphs and of the errors included."""
        T, m = self.S + n + notes, sum(p.numel() for p in self.net[0].parameters())
        enc = 2 * G.N * (sum(p.numel() for p in self.writer.arg.parameters()) + self.writer.e * 4)
        dr = self.mine.out_features
        return ((T * 2 * m + 4 * T * T * self.d) * self.blocks * (depth or self.depth) + kids * (2 * m + 4 * T * self.d) * self.ask_ + n * 2 * G.L * sum(p.numel() for p in self.rows.net.parameters())
                + (notes + kids) * (enc + 2 * self.note.weight.numel()) + notes * n * 2 * dr * (2 * FEED + 1))

    def label(self, X, y, before):
        """Tokens of new labelled rows; ``before`` [B, n]: what the investigator itself had lost on them when it answered them unlabelled (nan: was not asked)."""
        return self.rows(X, y) + self.surprise(torch.stack([torch.nan_to_num(before).clamp(max=5), torch.isnan(before).float()], -1))

    def think(self, Z, E, on, info, q=None, depth=None, tamper=None):
        """Slots [B, S, d] and rows [B, n, d] (``on``: which are there) -> the same after ``depth`` passes, and tokens ``q`` of unlabelled rows that have read them."""
        depth, S = depth or self.depth, self.S
        m = torch.cat([torch.ones(len(Z), S, dtype=torch.bool, device=Z.device), on], 1)
        Z = torch.cat([Z + self.now(info)[:, None], E], 1)
        if self.kind == "flat":
            passes = [list(range(len(self.net)))]
        else:
            passes = [[(p * self.blocks + b) % len(self.net) for b in range(self.blocks)] for p in range(depth)]
        for p, bs in enumerate(passes):
            def once(Z, q, p=p, bs=bs):
                X, last = Z, p == len(passes) - 1
                for j, b in enumerate(bs):
                    if q is not None and last and j >= len(bs) - self.ask_:                   # the last blocks also carry the questions
                        q = self.net[b](q, X, m)
                    X = self.net[b](X, None, m)
                return self.gates[p % len(self.gates)](Z, X), q
            Z, q = checkpoint(once, Z, q, use_reentrant=False) if torch.is_grad_enabled() else once(Z, q)      # recomputed in the backward pass instead of kept
            if tamper is not None:
                Z = tamper(p, Z)
        return Z[:, :S], Z[:, S:], q

    def hear(self, Z, E, on, feed, tried):
        """The outcome of trials: ``feed`` [B, K, n, FEED] by row and ``tried`` [B, K, TRIED] of the whole trial. Every hypothesis attends to the rows with its own mistakes written on them."""
        B, K, n, _ = feed.shape
        h = Z[:, self.where["hypotheses"]]
        kv = (self.mine(norm(E))[:, None] + self.fed(feed)).flatten(0, 1)
        r = self.own(self.ask(norm(h)).flatten(0, 1)[:, None], kv, kv, key_padding_mask=~(on[:, None] & (feed[..., -1] > 0)).flatten(0, 1).index_fill(1, torch.zeros(1, dtype=torch.long, device=Z.device), True), need_weights=False)[0]
        w = self.where["hypotheses"]
        return torch.cat([Z[:, :w.start], h + self.told(r.view(B, K, -1)) + self.tried(tried), Z[:, w.stop:]], 1)

    def direct(self, q, classes):
        return torch.log_softmax(self.answer(norm(q)).float().masked_fill(~classes[:, None], -1e9), -1)

    def rated(self, q):
        """[B, m, 2]: expected loss of a graph above even odds, log spread."""
        return self.rate(norm(q)).float()

    def flops(self, n):
        """Of one stage of thinking with n [B] labelled rows, questions left out (forward)."""
        T, m = self.S + n.float(), sum(p.numel() for p in self.net[0].parameters())
        return (T * 2 * m + 4 * T * T * self.d) * self.blocks * self.depth + n.float() * 2 * G.L * sum(p.numel() for p in self.rows.net.parameters())


TRIED = 10
NOTE, KIN, GAIN = 7, 8, 0.1                                                                  # numbers about a trained graph, about an unpaid child; the unit in which its loss is forecast


# ---------------------------------------------------------------- writing graphs, weights and rules
def _soft(lo, hi, log=False):
    lo, hi = (math.log(lo), math.log(hi)) if log else (lo, hi)
    f = lambda x: lo + (hi - lo) * torch.sigmoid(x)
    return (lambda x: f(x).exp()) if log else f


BOX = dict(lr=_soft(1e-3, 0.3, True), wd=_soft(1e-3, 10.0, True), b1=_soft(0.0, 0.98), b2=_soft(0.8, 0.9999), power=_soft(0.0, 0.5), cool=_soft(0.0, 1.0), scale=_soft(0.05, 3.0, True))
BASE = dict(lr=0.02, wd=2.0, b1=0.9, b2=0.99, power=0.45, cool=0.1, scale=1.0)


def _bias():
    out = []
    for f in LE.FIELDS:
        lo, hi = -12.0, 12.0
        for _ in range(60):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if float(BOX[f](torch.tensor(m))) < BASE[f] else (lo, m)
        out.append(lo)
    return torch.tensor(out)


class Writer(nn.Module):
    """From the state of a hypothesis: whose work it continues, from where on it is written anew, the new nodes one by one, then starting weights and a learning rule for every parameter tensor."""

    def __init__(self, d, K, e=256):
        super().__init__()
        self.e, self.K = e, K
        self.op, self.slot, self.reg = nn.Embedding(len(G.NAMES), e), nn.Embedding(8, e), nn.Parameter(torch.randn(G.REG, e))
        self.arg = nn.ModuleList(nn.Linear(e, e, bias=False) for _ in range(3))
        self.round = nn.Embedding(len(G.ROUNDS), e)
        self.start, self.cell = nn.Linear(d, e), nn.GRUCell(2 * e, e)
        self.look, self.seen, self.saw = nn.Linear(e, e, bias=False), nn.Linear(d, 2 * e, bias=False), nn.Linear(e, e, bias=False)
        self.to_op, self.to_slot, self.to_round = nn.Linear(e, len(G.NAMES)), nn.Linear(e, 8), nn.Linear(e, len(G.ROUNDS))
        self.q = nn.ModuleList(nn.Linear(2 * e, e, bias=False) for _ in range(5))
        self.key = nn.Linear(e, e, bias=False)
        self.parent, self.cut, self.kid = nn.Linear(d, e), nn.Linear(2 * e, 1), nn.Linear(e + TRIED, e)
        self.back = nn.Linear(e, d)                                                          # what a hypothesis' graph looks like, for the workspace
        self.ctx = nn.Linear(2 * e, e)
        r = 8
        self.rank = r
        self.w = nn.ModuleDict(dict(W=nn.Linear(e, G.H * G.H + G.H), F=nn.Linear(e, (G.L * G.H + G.H) * r + G.H), P=nn.Linear(e, G.L * G.H), C=nn.Linear(e, G.H), O=nn.Linear(e, G.H * C + C)))
        self.r = nn.Linear(e, len(LE.FIELDS))
        nn.init.zeros_(self.r.weight)
        with torch.no_grad():
            self.r.bias.copy_(_bias())
            for m in self.w.values():
                m.weight.mul_(0.1)
                m.bias.zero_()
            self.cut.weight.zero_()

    def flops(self):
        """Of writing K graphs with weights and rules (forward, counted from the matrices used)."""
        each = sum(m.weight.numel() for m in (self.to_op, self.to_slot, *self.arg, *self.q[:3])) + sum(p.numel() for p in self.cell.parameters()) + 3 * G.N * self.e + 2 * self.e ** 2
        return 2.0 * self.K * (G.N * each * 2 + sum(p.numel() for p in self.w.parameters()) * 3)

    def node(self, op, args, slot, regs):
        """Embedding of a node from the embeddings of what it reads."""
        ar = G.fixed("arity", op.device)[op]
        z = self.op(op) + self.slot(slot) * (G.fixed("kinds", op.device)[op] >= 0)[:, None]
        for i, a in enumerate(args):
            z = z + self.arg[i](regs.gather(1, a[:, None, None].expand(-1, 1, self.e))[:, 0]) * (ar > i)[:, None]
        return norm(z)

    def encode(self, g):
        """Embeddings of the nodes of given graphs [G, REG + N, e] and one of the whole."""
        M = len(g)
        regs = torch.cat([self.reg[None].expand(M, -1, -1), torch.zeros(M, G.N, self.e, device=g.op.device)], 1)
        out = []
        for t in range(G.N):
            z = self.node(g.op[:, t], (g.a[:, t], g.b[:, t], g.c[:, t]), g.slot[:, t], regs) * (g.op[:, t] > 0)[:, None]
            regs = torch.cat([regs[:, :G.REG + t], z[:, None], regs[:, G.REG + t + 1:]], 1)
            out.append(z)
        live = (g.op > 0).float()[..., None]
        r = torch.searchsorted(G.fixed("rounds", g.op.device), g.rounds)
        return regs, norm((torch.stack(out, 1) * live).sum(1) / live.sum(1).clamp(min=1) + regs.gather(1, g.out()[:, None, None].expand(-1, 1, self.e))[:, 0] + self.round(r))

    def forward(self, h, Z, key, name, old=None, stats=None, forced=None, heat=1.0):
        """h [B, K, d] states of the hypotheses, Z [B, S, d] slots to look at; ``old``: graphs of the K hypotheses of before (B * K) with ``stats`` [B * K, TRIED]. ``key`` [B * K], ``name``: of the random draws. ``forced``: a former result to be
        said again (to score it). Returns dict(graphs, parent, cut, logp, entropy, states for weights)."""
        B, K, _ = h.shape
        M, dev = B * K, h.device
        hh = h.reshape(M, -1)
        zk, zv = (t.reshape(B, -1, 4, self.e // 4).transpose(1, 2) for t in self.seen(norm(Z)).chunk(2, -1))      # what there is to look at: projected once
        s = torch.tanh(self.start(hh))
        logp, ent, turn = torch.zeros(M, device=dev), torch.zeros(M, device=dev), iter(range(10 ** 6))

        def choose(logits, mask, was, active=None):
            nonlocal logp, ent
            l = torch.log_softmax((logits.float() / heat).masked_fill(~mask, -1e9), -1)
            x = KE.choose(l.detach().exp(), key, ("write", name, next(turn))) if was is None else was
            on = 1.0 if active is None else active.float()
            logp = logp + l.gather(1, x[:, None])[:, 0].clamp(min=-50) * on
            ent = ent - (l.exp() * l.clamp(min=-50)).sum(1) * on
            return x
        parent, cut, base = torch.arange(M, device=dev), torch.zeros(M, dtype=torch.long, device=dev), None
        if old is not None:
            _, whole = self.encode(old)
            e = norm(self.kid(torch.cat([whole, stats], 1))).view(B, K, -1)
            l = torch.einsum("bke,bje->bkj", self.parent(h), e) / self.e ** 0.5 + 2.0 * torch.eye(K, device=dev)
            j = choose(l.reshape(M, K), torch.ones(M, K, dtype=torch.bool, device=dev), None if forced is None else forced["parent"] % K)
            parent = torch.arange(B, device=dev).repeat_interleave(K) * K + j
            base = old.pick(parent)
            s = s + e.reshape(M, -1)[parent]
            regs, x, c, st = self.encode(base)[0], s, [], []
            for t in range(G.N + 1):
                c.append(self.cut(torch.cat([x, s], 1))[:, 0])
                st.append(x)
                if t < G.N:
                    x = torch.where((base.op[:, t] > 0)[:, None], self.cell(torch.cat([regs[:, G.REG + t], x * 0 + self.start(hh)], 1), x), x)
            n = (base.op > 0).sum(1)
            cut = choose(torch.stack(c, 1), torch.arange(G.N + 1, device=dev)[None] <= n[:, None], None if forced is None else forced["cut"])
            keep = cut == n
            s = torch.stack(st, 1)[torch.arange(M, device=dev), cut]
        else:
            keep = torch.zeros(M, dtype=torch.bool, device=dev)
        fg = None if forced is None else forced["graphs"]
        fresh = cut == 0
        r = choose(self.to_round(s), torch.ones(M, len(G.ROUNDS), dtype=torch.bool, device=dev), None if fg is None else torch.searchsorted(G.fixed("rounds", dev), fg.rounds), fresh)
        rounds = G.fixed("rounds", dev)[r]
        if base is not None:
            rounds = torch.where(fresh, rounds, base.rounds)
        w = G.Grammar(M, dev, rounds)
        s = s + self.round(torch.searchsorted(G.fixed("rounds", dev), rounds))
        regs = [self.reg[None, i].expand(M, -1) for i in range(G.REG)]
        nodes, sh = [], self.start(hh)
        for t in range(G.N):
            new = ~w.done & (t >= cut) & ~keep
            hold = (t < cut) if base is not None else torch.zeros(M, dtype=torch.bool, device=dev)
            c = s + self.saw(F.scaled_dot_product_attention(self.look(s).view(B, K, 4, -1).transpose(1, 2), zk, zv).transpose(1, 2).reshape(M, -1))
            force = lambda f, i: None if fg is None else getattr(fg, f)[:, t]

            def pick(f, logits, mask):
                """The new nodes are chosen, the kept ones copied."""
                was = force(f, t)
                m2 = mask
                if base is not None:                                                         # kept nodes: their own choice, without a decision being counted
                    b_ = getattr(base, f)[:, t]
                    x = choose(logits, m2, was, new)
                    return torch.where(hold, b_, torch.where(keep, torch.zeros_like(x), x))
                return choose(logits, m2, was, new)
            op = pick("op", self.to_op(c), w.ops())
            q = torch.cat([c, self.op(op)], 1)
            R = torch.stack(regs + [torch.zeros_like(regs[0])] * (G.REG + G.N - len(regs)), 1)
            ks, ch = self.key(R), []
            for i, f in enumerate("abc"):
                m = w.inputs(op, ch)
                ch.append(pick(f, torch.einsum("me,mre->mr", self.q[i](q), ks) / self.e ** 0.5, m))
                q = q + torch.cat([torch.zeros_like(c), self.arg[i](R.gather(1, ch[-1][:, None, None].expand(-1, 1, self.e))[:, 0])], 1)
            sl = pick("slot", self.to_slot(q[:, :self.e] + q[:, self.e:])[:, :max(G.SLOTS.values())], w.slots(op))
            w.put(op, *ch, sl)
            z = self.node(op, ch, sl, torch.stack(regs, 1)) * (op > 0)[:, None]
            s = torch.where((op > 0)[:, None], self.cell(torch.cat([z, sh], 1), s), s)
            regs.append(z)
            nodes.append(s)
        g, R = w.g, self.key(torch.stack(regs, 1))
        q = torch.cat([s, sh], 1)
        for i, (f, k) in enumerate((("nv", G.V), ("ns", G.S))):
            m = w.carried(k)
            x = choose(torch.einsum("me,mre->mr", self.q[3 + i](q), R) / self.e ** 0.5, m, None if fg is None else getattr(fg, f), (g.rounds > 1) & ~keep)
            setattr(g, f, x if base is None else torch.where(keep, getattr(base, f), x))
        return dict(graphs=g, parent=parent, cut=cut, keep=keep & (old is not None), logp=logp, entropy=ent, nodes=torch.stack(nodes, 1), last=s, h=sh)

    def weights(self, w):
        """{kind: starting weights [M, slots, ..]} that are written, and {kind: rule [M, slots, fields]}; for each slot from the states of the nodes that use it."""
        g, M = w["graphs"], len(w["graphs"])
        kinds, dev = G.fixed("kinds", g.op.device)[g.op], g.op.device
        P, r = {}, {}
        for i, (k, n) in enumerate(G.SLOTS.items()):
            c = torch.zeros(M, n, self.e, device=dev, dtype=w["nodes"].dtype)
            on = (kinds == i).float()[..., None]
            c = c.scatter_add(1, torch.where(kinds == i, g.slot, 0)[..., None].expand(-1, -1, self.e), w["nodes"] * on)
            c = torch.tanh(self.ctx(torch.cat([norm(c), w["h"][:, None].expand(-1, n, -1)], -1)))
            x = self.w[k](c).float()
            r[k] = self.rules(c)
            if k == "W":
                P["W"], P["Wb"], r["Wb"] = x[..., :G.H ** 2].reshape(M, n, G.H, G.H), x[..., G.H ** 2:], r[k]
            elif k == "F":
                a, b, o = x.split([G.L * G.H * self.rank, G.H * self.rank, G.H], -1)
                P["F"], P["Fb"], r["Fb"] = a.reshape(M, n, G.L * G.H, self.rank) @ (b.reshape(M, n, self.rank, G.H) + torch.eye(self.rank, G.H, device=dev)), o, r[k]
            else:
                P[k] = x.reshape(M, n, *((G.L, G.H) if k == "P" else (G.H,)))
        c = torch.tanh(self.ctx(torch.cat([norm(w["last"]), w["h"]], -1)))[:, None]
        x = self.w["O"](c).float()
        P["O"], P["Ob"] = x[..., :G.H * C].reshape(M, 1, G.H, C), x[..., G.H * C:]
        r["O"] = r["Ob"] = self.rules(c)
        return G.Params({k: P[k] for k in G.shapes(C)}), {k: r[k] for k in G.shapes(C)}

    def rules(self, c):
        x = self.r(c).float()
        return torch.stack([BOX[f](x[..., i]) for i, f in enumerate(LE.FIELDS)], -1)


# ---------------------------------------------------------------- changing a trained graph
class Editor(nn.Module):
    """Decides which trained graph is changed and how, word by word, where ``graph.mutate`` would let chance decide. All its last layers start at zero: then it IS chance. What it learns is a tilt of chance that depends on the
    state of the investigation, so what it can say is always what chance could have said, and its distance to chance is known exactly (``kl``, in nats)."""

    def __init__(self, d, e=256):
        super().__init__()
        self.e = e
        self.line, self.world, self.which = nn.Linear(d, e), nn.Linear(d, e), nn.Linear(d, 1)
        self.kinds, self.steps = nn.Embedding(len(G.EDITS), e), nn.Embedding(G.N, e)
        self.see = nn.Sequential(nn.Linear(4 * e, 2 * e), nn.SiLU(), nn.Linear(2 * e, e))
        self.kind, self.what, self.rounds, self.op, self.slot = nn.Linear(e, len(G.EDITS)), nn.Linear(2 * e, 5), nn.Linear(e, len(G.ROUNDS)), nn.Linear(e, len(G.NAMES)), nn.Linear(2 * e, max(G.SLOTS.values()))
        self.at, self.key, self.q = nn.Linear(e, e, bias=False), nn.Linear(e, e, bias=False), nn.ModuleDict({f: nn.Linear(2 * e, e, bias=False) for f in ("a", "b", "c", "nv", "ns")})
        for l in (self.which, self.kind, self.what, self.rounds, self.op, self.slot, self.at, *self.q.values()):
            nn.init.zeros_(l.weight)
            if l.bias is not None:
                nn.init.zeros_(l.bias)

    def flops(self):
        """Of writing one child"""
        n = lambda *ls: sum(p.numel() for l in ls for p in l.parameters())
        return 2.0 * (G.N * (n(self.see, self.op, self.slot, self.key) + 3 * self.q["a"].weight.numel() + 3 * self.e ** 2) + n(self.line, self.world, self.kind, self.what, self.rounds))


class Change:
    """One use of an ``Editor``: the state ``h`` [M, d] of the graph to be changed and ``z`` [M, d] of the investigation, ``base`` the M graphs. Handed to ``graph.mutate`` as ``by``. ``logp``, ``kl``: of everything it decided."""

    def __init__(self, ed, writer, h, z, base, heat=1.0):
        self.ed, self.wr, self.heat, self.base, M, dev = ed, writer, heat, base, len(h), h.device
        with torch.no_grad():
            self.old = writer.encode(base)[0].float()                                         # [M, REG + N, e] what the nodes of the parent are
        self.s = ed.line(norm(h)) + ed.world(norm(z))
        self.logp, self.kl = torch.zeros(M, device=dev), torch.zeros(M, device=dev)
        self.regs, self.t = [writer.reg[None, i].detach().expand(M, -1).float() for i in range(G.REG)], 0
        self.keys, self.seen, self.plan = [ed.key(x) for x in self.regs], (-1, None), (-1, None)
        self.place = torch.zeros(M, ed.e, device=dev)
        self.every = torch.arange(M, device=dev)

    def here(self):
        """What the next word depends on: the plan so far, the node that stands here in the parent, the node at the place of the change, what has been written."""
        t = min(self.t, G.N - 1)
        n = torch.stack(self.regs[G.REG:], 1).mean(1) if self.t else torch.zeros_like(self.place)
        return self.ed.see(torch.cat([self.s + self.ed.steps.weight[t], self.old[:, G.REG + t], self.place, n], 1))

    def table(self):
        """[M, REG + N, e] keys of everything that can be read now; made once a node, not once a word"""
        if self.seen[0] != self.t:
            self.seen = (self.t, torch.stack(self.keys + [torch.zeros_like(self.keys[0])] * (G.REG + G.N - len(self.keys)), 1))
        return self.seen[1]

    def tilt(self, f, p, w, op, ch):
        ed, s = self.ed, self.s
        if f == "kind":
            return ed.kind(s)
        if f == "place":
            return torch.einsum("me,mne->mn", ed.at(s), self.old[:, G.REG:]) / ed.e ** 0.5
        if f == "what":
            return ed.what(torch.cat([s, self.place], 1))
        if f == "rounds":
            was = torch.searchsorted(G.fixed("rounds", p.device), self.base.rounds)
            return ed.rounds(s).gather(1, (was[:, None] + 1 + torch.arange(p.shape[1], device=p.device)) % len(G.ROUNDS))
        if self.plan[0] != self.t:                                                           # once a node
            self.plan = (self.t, self.here())
        c = self.plan[1]
        if f == "op":
            return ed.op(c)
        if f in ("nv", "ns"):
            return torch.einsum("me,mre->mr", ed.q[f](torch.cat([c, c], 1)), self.table()) / ed.e ** 0.5
        with torch.no_grad():
            o, R = self.wr.op(op).float(), torch.stack(self.regs, 1)
            for x in ch:
                o = o + R[self.every, x.clamp(max=R.shape[1] - 1)]
        return ed.slot(torch.cat([c, o], 1)) if f == "slot" else torch.einsum("me,mre->mr", ed.q[f](torch.cat([c, o], 1)), self.table()) / ed.e ** 0.5

    def __call__(self, p, key, tag, on=None, w=None, op=None, ch=()):
        f, l0 = tag[-1], torch.log(p / p.sum(1, keepdim=True).clamp(min=1e-30))              # impossible words stay impossible
        no = p <= 0
        l = torch.log_softmax(l0.masked_fill(no, -1e9) + (self.tilt(f, p, w, op, ch).float() / self.heat).clamp(-8, 8), 1)
        x = KE.choose(l.detach().exp().masked_fill(no, 0), key, tag)
        on = 1.0 if on is None else on.float()
        self.logp = self.logp + l.gather(1, x[:, None])[:, 0].clamp(min=-50) * on
        self.kl = self.kl + (l.exp() * (l - l0).masked_fill(no, 0)).sum(1) * on
        if f == "kind":
            self.s = self.s + self.ed.kinds(x)
        elif f == "place":
            self.place = self.old[self.every, G.REG + x]
        return x

    def put(self, w):
        t = self.t
        with torch.no_grad():
            g = w.g
            regs = torch.stack(self.regs + [torch.zeros_like(self.regs[0])] * (G.REG + G.N - len(self.regs)), 1).to(self.wr.reg.dtype)
            z = self.wr.node(g.op[:, t], (g.a[:, t], g.b[:, t], g.c[:, t]), g.slot[:, t], regs) * (g.op[:, t] > 0)[:, None]
        self.regs.append(z.float())
        self.keys.append(self.ed.key(self.regs[-1]))
        self.t += 1


def propose(agent, Z, N, graphs, notes, key, m, name="edit", best=24, power=2.0, heat=1.0):
    """m children a problem, written from the state ``study`` left (slots Z [B, S, d], tokens N [B, G, d] of the notes). ``graphs`` [B * G]: the trained graphs. Which one is changed is a tilted choice too: chance prefers the best
    ``best`` by held rows as evolution does. -> graphs [B * m], parent [B, m] among the notes, place [B, m], log probability and distance to chance [B, m]"""
    B, G_, ed = *notes.held.shape, agent.editor
    k = KE.sub(key, m)
    h = notes.held.float().masked_fill(~notes.on, -1e9)
    rank = h.argsort(1, descending=True).argsort(1).float()
    n = notes.on.sum(1, keepdim=True).clamp(max=best).float()
    p = (((rank + 1) / n).clamp(max=1) ** (1 / power) - (rank / n).clamp(max=1) ** (1 / power)) * notes.on
    l0 = torch.log(p / p.sum(1, keepdim=True)).masked_fill(p <= 0, -1e9)
    l = torch.log_softmax(l0 + (ed.which(norm(N))[..., 0].float() / heat).clamp(-8, 8), 1)
    up = lambda v: v[:, None].expand(-1, m, -1).flatten(0, 1)
    j = KE.choose(up(l.detach().exp() * (p > 0)), k, (name, "parent"))
    mate = KE.choose(up(p), k, (name, "mate"))
    at = torch.arange(B, device=Z.device).repeat_interleave(m)
    lp = l[at, j]
    kl = (l.exp() * (l - l0).masked_fill(p <= 0, 0)).sum(1)[at]
    base = graphs.pick(at * G_ + j)
    c = Change(ed, agent.writer, N[at, j].float(), Z[:, agent.where["hypotheses"]].mean(1)[at].float(), base, heat)
    g, kind, place = G.mutate(k, base, graphs.pick(at * G_ + mate), name, by=c)
    return SimpleNamespace(graphs=g, parent=j.view(B, m), cut=place.view(B, m), kind=kind.view(B, m), logp=(lp + c.logp).view(B, m), kl=(kl + c.kl).view(B, m))
