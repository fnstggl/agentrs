"""Packet S1 of the CPU worker (R000041/F88 to R000045/F92): bodies given as tables, put into the slot of one small graph language and searched for a place. python bodies.py own | bodies.py PUBLIC.npz OUT.npz

Not the trained investigator: a fixed procedure without any learned part, the same in every arm. Only the table that the slot reads differs; keys, rows, their order, draws and work are paired.
  graph     one to three nodes, each the BODY on an ordered pair of columns (one number) or a RAW pair (two numbers); the exact solver (solve.py: ridge, half linear, half radial, leave-one-out) on what they give
  state     every graph tried, with its leave-one-out evidence against even odds at the rows of its trial; from it the belief about every node = mean evidence, over the mean of all tried, of the graphs that have it
  round     16 graphs: half from the beliefs (a quarter of the draws ignore them), half from a graph drawn by its evidence: one change, or, where it was scored at fewer rows than there are now, every second time itself
            again. Evidence is tempered for drawing (spread at most 2). A round costs the same in every arm and state
  deployed  all graphs of the state that were scored at the rows that are there, mixed by half their leave-one-out evidence
States: 8 = six rounds at 8 rows. new = its state goes on, six rounds at 32 rows. replay = its state goes on, six rounds with its own rows again (a row seen before counts once). reset = as new, state emptied.
restart = twelve rounds at 32 rows. all = twelve rounds at the first 512 rows, the best eight graphs solved on all 2048. Arm without a table: the body node is a raw pair.
"decision": number of the first graph tried after the fork (place of nodes), -1 for 8."""
import hashlib
import json
import sys
import time

import numpy as np
import torch

from swm2.v3gpu import contract, keyed as KE, solve as SO

D, M, ROUND, TURNS, HALF, NODES = 12, 3, 16, 6, 4.0, 2 * 12 * 12 + 1                         # node 0 = none; 1 + 144 kind + 12 a + b, kind 0 = body, 1 = raw
SO.C = 5                                                                                     # the packet has up to five classes
STATES = ("8", "new", "replay", "reset", "restart", "all")


def inputs(seed, d, n=2048 + 256):
    return np.random.default_rng(int(seed)).normal(0, 1, (n, int(d))).astype(np.float32)


def read(t, u, v):
    """t [B, G, G]; u, v [B, ...] -> bilinear interpolation, inputs moved to the edge"""
    g = t.shape[1]
    u, v = (((x.clamp(-HALF, HALF) + HALF) * (g - 1) / (2 * HALF)) for x in (u, v))
    i, j = u.long().clamp(max=g - 2), v.long().clamp(max=g - 2)
    p, q = u - i, v - j
    f = t.flatten(1)
    at = lambda a, b: f.gather(1, (a * g + b).flatten(1)).view(u.shape)
    return (1 - p) * (1 - q) * at(i, j) + p * (1 - q) * at(i + 1, j) + (1 - p) * q * at(i, j + 1) + p * q * at(i + 1, j + 1)


class Slot:
    """Problems side by side. X [B, n + q, D] (columns that are not there: zero), y [B, n], d, k [B], table [B, G, G], has [B]: whether there is a table; key [B]: equal for all arms of a recipient"""

    def __init__(self, X, y, d, k, table, has, key):
        self.X, self.y, self.d, self.table, self.has, self.key, self.B, self.dev = X, y, d, table, has, key, len(X), X.device
        self.classes = torch.arange(SO.C, device=X.device)[None] < k[:, None]
        c = torch.arange(D, device=X.device)
        a, b = c[:, None].expand(D, D).flatten(), c[None].expand(D, D).flatten()
        ok = (a[None] < d[:, None]) & (b[None] < d[:, None]) & (a != b)[None]
        self.open = torch.cat([torch.zeros(self.B, 1, dtype=torch.bool, device=X.device), ok, ok & (a < b)[None]], 1)
        self.prior = torch.where(self.open, -torch.log(torch.cat([torch.ones_like(ok[:, :1]).float(), ok.sum(1, keepdim=True).float().expand(-1, 144), (ok & (a < b)[None]).sum(1, keepdim=True).float().expand(-1, 144)], 1)), -torch.inf)

    def features(self, g, X):
        """g [B, R, M] nodes, X [B, m, D] -> [B * R, m, 2 M]"""
        B, R, _ = g.shape
        c = (g - 1).clamp(min=0)
        kind, a, b = c // 144, c % 144 // D, c % D
        take = lambda i: X.transpose(1, 2).gather(1, i.flatten(1)[..., None].expand(-1, -1, X.shape[1]))    # [B, R M, m]
        u, v = take(a), take(b)
        raw = (kind == 1) | ~self.has[:, None, None]
        raw, there = raw.flatten(1)[..., None], (g > 0).flatten(1)[..., None]
        f = torch.stack([torch.where(raw, u, read(self.table, u, v)) * there, v * (raw & there)], 2)          # [B, R M, 2, m]
        return f.view(B * R, 2 * M, -1).transpose(1, 2)

    def fit(self, g, n, ask, chunk=2048):
        """-> leave-one-out evidence [B, R] (sum over the rows), answers [B, R, q, C]"""
        B, R, _ = g.shape
        F = self.features(g, torch.cat([self.X[:, :n], self.X[:, ask]], 1))
        p, chunk = torch.arange(B, device=self.dev).repeat_interleave(R), min(chunk, max(8, int(1.5e8 / (n * (n + 256)))))
        on = torch.ones(B * R, n, dtype=torch.bool, device=self.dev)
        out = [SO.solve(F[i:i + chunk, :n], F[i:i + chunk, n:], self.y[p[i:i + chunk], :n], on[i:i + chunk], self.classes[p[i:i + chunk]])[1:] for i in range(0, B * R, chunk)]
        return torch.cat([o[1] for o in out]).view(B, R) * n, torch.cat([o[0] for o in out]).view(B, R, -1, SO.C)

    def belief(self, st):
        """[B, NODES] log chance of every node, by the evidence of the graphs that have it"""
        if st is None:
            return self.prior
        adv = self.warm(st) * (st["e"] - st["e"].mean(1, keepdim=True))
        g = st["g"].flatten(1)
        a = torch.zeros(self.B, NODES, device=self.dev).scatter_add_(1, g, adv.repeat_interleave(M, 1))
        c = torch.zeros(self.B, NODES, device=self.dev).scatter_add_(1, g, torch.ones_like(g, dtype=torch.float32))
        return torch.logaddexp(torch.log_softmax(self.prior + a / (c + 1), 1) + np.log(0.75), torch.log_softmax(self.prior, 1) + np.log(0.25))

    @staticmethod
    def warm(st):
        return (2 / st["e"].std(1, keepdim=True).clamp(min=1e-3)).clamp(max=SO.SURE)

    def propose(self, st, name, n):
        u = lambda what, *s: KE.uniform(self.key, (name, what), *s).clamp(1e-9, 1 - 1e-7)
        gum = lambda x: -torch.log(-torch.log(x))
        lb = self.belief(st)
        new = torch.stack([(lb + gum(u(f"node {m}", ROUND * NODES)).view(self.B, ROUND, NODES).transpose(0, 1)).argmax(2).T for m in range(M)], 2)    # [B, ROUND, M]
        many = (u("many", ROUND) * M).long() + 1
        new = torch.where(torch.arange(M, device=self.dev) < many[..., None], new, 0)
        if st is None:
            return self.order(new)
        h = ROUND // 2
        i = ((self.warm(st) * st["e"])[:, None] + gum(u("elite", h * st["e"].shape[1])).view(self.B, h, -1)).argmax(2)
        old = st["g"].gather(1, i[..., None].expand(-1, -1, M)).clone()
        what, m = u("what", h), (u("which", h) * M).long()[..., None]
        x = old.gather(2, m)[..., 0]
        c = (x - 1).clamp(min=0)
        turned = torch.where((x > 0) & (c < 144), 1 + c % D * D + c // D, x)
        a, b = torch.minimum(c % 144 // D, c % D), torch.maximum(c % 144 // D, c % D)
        other = torch.where(x > 0, torch.where(c < 144, 145 + a * D + b, 1 + c - 144), x)
        first = new[:, :h, 0]
        y = torch.where(what < 0.55, first, torch.where(what < 0.7, torch.where(x > 0, turned, first), torch.where(what < 0.85, torch.zeros_like(x), torch.where(x > 0, other, first))))
        y = torch.where((old > 0).sum(2) - (x > 0).long() + (y > 0).long() == 0, first, y)
        same = (st["n"].gather(1, i) < n) & (u("same", h) < 0.5)
        return self.order(torch.cat([torch.where(same[..., None], old, old.scatter(2, m, y[..., None])), new[:, h:]], 1))

    @staticmethod
    def order(g):
        g = g.sort(2, descending=True).values                                                # the same node twice says nothing more
        g = torch.where(torch.cat([torch.zeros_like(g[..., :1], dtype=torch.bool), g[..., 1:] == g[..., :-1]], 2), 0, g)
        return g.sort(2, descending=True).values

    @staticmethod
    def code(g):
        return (g[..., 0] * NODES + g[..., 1]) * NODES + g[..., 2]

    def go(self, st, n, name, turns, ask, keep=0):
        """``turns`` rounds at n rows. -> state, answers of the mixture [B, q, C], first graph tried"""
        first, even = None, n * torch.log(self.classes.sum(1, keepdim=True).float())
        for t in range(turns):
            g = self.propose(st, f"{name} {t}", n)
            first = self.code(g[:, 0]) if first is None else first
            e, a = self.fit(g, n, ask)
            now = dict(g=g, e=e + even, n=torch.full_like(g[..., 0], n), a=a[:, :, :0] if keep else a)
            st = now if st is None else {k: torch.cat([st[k], v], 1) for k, v in now.items()}
        c = self.code(st["g"]) * 4096 + st["n"]
        again = (c[:, :, None] == c[:, None]).tril(-1).any(2)                                # tried twice counts once
        w = (SO.SURE * st["e"]).masked_fill(again | (st["n"] != n), -torch.inf)
        if keep:
            top = w.topk(keep, 1)
            return st, (st["g"].gather(1, top.indices[..., None].expand(-1, -1, M)), top.values > -torch.inf), first
        return st, torch.logsumexp(torch.log_softmax(w, 1)[..., None, None] + st["a"], 1), first


def run(s, full=2048, part=512):
    """All six states -> log probabilities [B, 6, q, C], first graph tried after the fork [B, 6]"""
    ask = slice(full, full + 256)
    snap, a8, _ = s.go(None, 8, "before", TURNS, ask)
    out = [(a8, torch.full((s.B,), -1, device=s.dev))]
    for st, n in ((snap, 32), (snap, 8), (None, 32)):                                        # new, replay, reset: the same draws after the fork
        out.append(s.go(st, n, "after", TURNS, ask)[1:])
    out.append(s.go(None, 32, "whole", 2 * TURNS, ask)[1:])
    _, (g, real), first = s.go(None, part, "whole", 2 * TURNS, ask, keep=8)
    big = [s.fit(g[:, j:j + 1], full, ask, chunk=16) for j in range(8)]
    e, a = torch.cat([b[0] for b in big], 1), torch.cat([b[1] for b in big], 1)
    out.append((torch.logsumexp(torch.log_softmax((SO.SURE * e).masked_fill(~real, -torch.inf), 1)[..., None, None] + a, 1), first))
    lp = torch.stack([o[0] for o in out], 1)
    return torch.log_softmax(lp.masked_fill(~s.classes[:, None, None], -torch.inf), -1), torch.stack([o[1] for o in out], 1)


def group(pub, H, name):
    """Problems [histories H x recipients x arms, the last without a table] of a packet"""
    R, A = pub["y"].shape[1], pub["table"].shape[1] + 1
    X = np.zeros((len(H), R, 2304, D), np.float32)
    for i, h in enumerate(H):
        for r in range(R):
            X[i, r, :, :pub["d"][h, r]] = inputs(pub["seed"][h, r], pub["d"][h, r])
    up = lambda v: torch.as_tensor(v).cuda().flatten(0, 1).repeat_interleave(A, 0)
    t = torch.as_tensor(pub["table"][H]).float().cuda()
    t = torch.cat([t, torch.zeros_like(t[:, :1])], 1).repeat(1, R, 1, 1).flatten(0, 1)
    key = torch.cat([KE.keys(f"{name} {h}", R) for h in H]).repeat_interleave(A, 0)
    return Slot(up(X), up(pub["y"][H].astype(np.int64)), up(pub["d"][H]), up(pub["k"][H]), t, torch.arange(len(t), device="cuda") % A < A - 1, key), (len(H), R, A)


OPS = {"product": lambda a, b: a * b, "gate": lambda a, b: a * (b > 0), "wave": lambda a, b: np.sin(2 * a + b), "far": lambda a, b: np.abs(a - b), "bump": lambda a, b: a * np.exp(-b * b), "larger": np.maximum}


def own(seed, histories=12, recipients=4):
    """A packet of my own for building the procedure: operations and rules of mine. Tables: the operation of the history, another one, noise, the sum -> public parts, answers"""
    r, g = np.random.default_rng(seed), np.linspace(-HALF, HALF, 65)
    a, b = np.meshgrid(g, g, indexing="ij")
    P = dict(table=[], seed=r.integers(0, 2 ** 62, (histories, recipients)), d=r.integers(6, 13, (histories, recipients)), k=r.integers(2, 5, (histories, recipients)), y=np.zeros((histories, recipients, 2048), np.uint8))
    truth, names = np.zeros((histories, recipients, 256), np.int64), list(OPS)
    for h in range(histories):
        o = names[h % len(names)]
        P["table"].append(np.stack([OPS[o](a, b), OPS[names[(h + 1 + h // 6) % len(names)]](a, b), r.normal(0, 1, a.shape), a + b]).astype(np.float32))
        for c in range(recipients):
            X = inputs(P["seed"][h, c], P["d"][h, c]).astype(np.float64)
            z = [OPS[o](X[:, i], X[:, j]) for i, j in (r.permutation(P["d"][h, c])[:2] for _ in range(2))]
            z = [(v - v.mean()) / v.std() for v in z]
            s = [z[0] + r.normal() * z[1], z[0] * z[1] + z[0], np.maximum(z[0], z[1]), z[0] ** 2 - z[1]][int(r.integers(4))]
            s = s / s.std() + r.choice([0, 0.1, 0.3]) * r.normal(0, 1, len(s))
            y = r.permutation(P["k"][h, c])[np.searchsorted(np.quantile(s, np.linspace(0, 1, P["k"][h, c] + 1)[1:-1]), s)]
            P["y"][h, c], truth[h, c] = y[:2048], y[2048:]
    P["table"] = np.stack(P["table"])
    return P, truth


if __name__ == "__main__":
    contract.check()
    torch.cuda.set_per_process_memory_fraction(0.09)
    t0 = time.time()
    mine = sys.argv[1] == "own"
    pub, truth = own(int(sys.argv[2]) if len(sys.argv) > 2 else 1) if mine else ({k: v for k, v in np.load(sys.argv[1], allow_pickle=False).items()}, None)
    if not mine:
        t, w = torch.as_tensor(pub["table"]).double().flatten(0, 1), torch.as_tensor(pub["parity_in"]).flatten(0, 1)
        print("largest difference to the given places", float((read(t, w[..., 0], w[..., 1]) - torch.as_tensor(pub["parity_out"]).flatten(0, 1)).abs().max()), flush=True)
    LP, W = [], []
    with torch.no_grad():
        for h in range(0, len(pub["table"]), 2):
            s, shape = group(pub, np.arange(h, min(h + 2, len(pub["table"]))), "own" if mine else "S1")
            lp, w = run(s)
            LP.append(lp.view(*shape, *lp.shape[1:]).cpu()), W.append(w.view(*shape, -1).cpu())
            print("histories to", h + 2, round(time.time() - t0), "s", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
    LP, W = torch.cat(LP), torch.cat(W)
    if mine:
        loss = -LP.gather(5, torch.as_tensor(truth)[:, :, None, None, :, None].expand(-1, -1, *LP.shape[2:4], -1, 1))[..., 0].clamp(min=np.log(1e-4)).mean(4)
        for a, n in enumerate(("true", "other", "noise", "sum", "none")):
            print(n.ljust(8), {s: round(float(loss[:, :, a, i].mean()), 4) for i, s in enumerate(STATES)})
        for x, y in ((0, 4), (0, 1), (2, 4)):
            q = (loss[:, :, y] - loss[:, :, x]).mean(1)
            print(("true", "other", "noise", "sum", "none")[x], "over", ("true", "other", "noise", "sum", "none")[y], {s: (round(float(q[:, i].mean()), 4), round(float(q[:, i].std() / len(q) ** 0.5), 4)) for i, s in enumerate(STATES)})
        q = (loss[:, :, :, 3] - loss[:, :, :, 1]).mean(1)
        print("state (reset - new)", [(round(float(q[:, a].mean()), 4), round(float(q[:, a].std() / len(q) ** 0.5), 4)) for a in range(5)], "even odds", round(float(np.log(pub["k"]).mean()), 4))
    else:
        f = sys.argv[2]
        np.savez_compressed(f, logp=LP.numpy().astype(np.float16), decision=W.numpy())
        print(json.dumps({"file": f, "sha256": hashlib.sha256(open(f, "rb").read()).hexdigest(), "shape": list(LP.shape), "code_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}))
