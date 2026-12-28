"""How children learn: every parameter tensor of every child has an update rule of its own, described by ``FIELDS``. Rows, weights of rows and rules differ between problems and children."""
from __future__ import annotations

import torch

from . import graph as G
from . import keyed as KE

FIELDS = ("lr", "wd", "b1", "b2", "power", "cool", "scale")                                   # step, decay, two memories, how far steps are normalised, how much the step shrinks, size of the starting weights
LOW = dict(lr=1e-4, wd=1e-6, b1=0.0, b2=0.5, power=0.0, cool=0.0, scale=0.1)
HIGH = dict(lr=1.0, wd=3.0, b1=0.98, b2=0.9999, power=0.5, cool=1.0, scale=3.0)
SHARE = -2.9444                                                                              # logit of .05
SLOTTED = {k: s[0] for k, s in G.shapes(4).items()}


def rule(n, device="cuda", **v):
    """The same ordinary rule for every tensor of ``n`` children. Values may be numbers or [n] tensors."""
    v = {**dict(lr=0.02, wd=0.01, b1=0.9, b2=0.99, power=0.5, cool=1.0, scale=1.0), **v}
    one = torch.stack([torch.as_tensor(v[f], dtype=torch.float32, device=device).expand(n) for f in FIELDS], 1)
    return {k: one[:, None].expand(n, s, len(FIELDS)) for k, s in SLOTTED.items()}


class Child:
    """A batch of children: graphs, weights, memories of the update rule, steps done."""

    def __init__(self, plan, P, classes):
        self.plan, self.P, self.classes = plan, P, classes
        self.m, self.v, self.t = P.map(torch.zeros_like), P.map(torch.zeros_like), 0
        self.work = torch.zeros(plan.G, device=plan.prob.device)                              # floating point operations spent

    def learn(self, X, y, w, r, steps, until=None, fast=True, batch=None, key=None, _fill=None):
        """``steps`` full-batch updates from rows (X, y) with weights ``w`` under rule ``r``. Returns the loss before every update [steps, G]. ``until`` [G]: a child stops earlier and lays its
        schedule out for that many updates. ``batch``: every update sees that many rows, drawn without replacement from a new order of the rows that count (w > 0) after every pass; ``key`` [problems]: of the orders."""
        rows = (w > 0).sum(1).float()[self.plan.prob]
        if batch is not None and batch < int((w > 0).sum(1).min()):
            return self._batches(X, y, w, r, steps, batch, key, fast)
        c = {k: {f: r[k][..., i].reshape(*r[k].shape[:2], *(1,) * (self.P[k].dim() - 2)) for i, f in enumerate(FIELDS)} for k in self.P}
        out, at = torch.zeros(steps, self.plan.G, device=X.device), torch.zeros((), device=X.device)
        until = torch.full((self.plan.G,), float(steps), device=X.device) if until is None else until.float()
        s0 = torch.tensor(float(self.t), device=X.device)

        def one():
            loss, g = self.plan.grad(self.P, X, y, w, self.classes)
            n = sum(x.flatten(1).square().sum(1) for x in g.values()).sqrt()
            sc = torch.where(torch.isfinite(n), (5.0 / n.clamp(min=1e-9)).clamp(max=1.0), 0.0)
            s0.add_(1)
            go, fr = (at < until).float(), (at / until.clamp(min=1)).clamp(max=1)
            for k, p in self.P.items():
                to = lambda x: x.view(-1, *(1,) * (p.dim() - 1))
                q, a = c[k], (g[k] * sc.view(-1, *(1,) * (g[k].dim() - 1))).nan_to_num(0.0, 0.0, 0.0)
                self.m[k].mul_(q["b1"]).add_(a * (1 - q["b1"]))
                self.v[k].mul_(q["b2"]).add_(a * a * (1 - q["b2"]))
                mh, vh = self.m[k] / (1 - q["b1"] ** s0), self.v[k] / (1 - q["b2"] ** s0)
                d = mh / (vh + 1e-12) ** q["power"]
                p.sub_(to(go) * q["lr"] * (1 - q["cool"] * to(fr)) * (d + q["wd"] * p))
            return loss
        cg = None
        if fast and steps > 6 and X.is_cuda:
            out[0] = one()                                                                    # allocates; then the same step is recorded once and replayed
            cg = torch.cuda.CUDAGraph()
            at.fill_(1)
            keep = ([v.clone() for d in (self.P, self.m, self.v) for v in d.values()], s0.clone())
            with torch.cuda.graph(cg):
                ls = one()
            for v, u in zip([v for d in (self.P, self.m, self.v) for v in d.values()], keep[0]):
                v.copy_(u)
            s0.copy_(keep[1])
            for s in range(1, steps):
                at.fill_(s)
                if _fill:
                    _fill(s)
                cg.replay()
                out[s] = ls
        else:
            for s in range(steps):
                at.fill_(s)
                if _fill:
                    _fill(s)
                out[s] = one()
        self.t += steps
        self.work += 3 * self.plan.flops * rows * until.clamp(max=steps)                                       # forward once, backward twice
        return out

    def _batches(self, X, y, w, r, steps, b, key, fast):
        """The same updates on rows that change: a buffer of ``b`` rows a problem is refilled between them."""
        B, n = y.shape
        m = int((w > 0).sum(1).min()) // b                                                   # whole batches in one pass
        at = torch.arange(B, device=y.device)[:, None]
        order = lambda e: KE.uniform(key, ("order of rows", e), n).masked_fill(w <= 0, 2.0).argsort(1)
        o = order(0)
        i = o[:, :b]
        buf = [X[at, i].clone(), y[at, i].clone(), w[at, i].clone()]

        def fill(s):
            nonlocal o
            if s % m == 0 and s:
                o = order(s // m)
            i = o[:, s % m * b:(s % m + 1) * b]
            for t, v in zip(buf, (X, y, w)):
                t.copy_(v[at, i])
        return self.learn(*buf, r, steps, fast=fast, _fill=fill)

    def logp(self, X):
        """Log probabilities [G, n, classes]; a child whose numbers have left the finite says that all classes are equally likely."""
        z = self.plan.forward(self.P, X).masked_fill(~self.classes[self.plan.prob][:, None], -1e9)
        lp = torch.log_softmax(z, -1)
        cl = self.classes[self.plan.prob][:, None].float()
        if "E" in self.P:                                                                    # the share of random answers (graph.py: Plan.grad)
            e = torch.sigmoid(self.P["E"])[:, None]
            lp = torch.where(cl > 0, torch.log((1 - e) * lp.exp() + e / cl.sum(-1, keepdim=True)), lp)
        flat = torch.where(cl > 0, -cl.sum(-1, keepdim=True).log(), torch.full_like(lp, -1e9))
        lp = torch.where(torch.isfinite(z).all(-1, keepdim=True), lp, flat)
        self.work += self.plan.flops * X.shape[1]
        eps = 1e-3                                                                           # no child may be infinitely sure
        return torch.where(cl > 0, torch.log(lp.exp() * (1 - eps) + eps * flat.exp()), lp)

    def nll(self, X, y):
        """[G, n]"""
        return -self.logp(X).gather(2, y[self.plan.prob][..., None])[..., 0]


def start(g, prob, problems, classes, key, r, name="start", check=True, plan=None):
    """Fresh children for graphs ``g`` with ordinary random weights that depend on ``key`` [G] and ``name`` only; their size is set by the rule."""
    P = G.fresh(key, classes.shape[1], name)
    P = G.Params({k: v * (r[k][..., FIELDS.index("scale")].reshape(*v.shape[:2], *(1,) * (v.dim() - 2)) if k != "O" else 1) for k, v in P.items()})
    if "E" in r:                                                                             # a reader that may set aside a share of the answers as random; it starts at one in twenty
        P["E"] = torch.full((len(g), 1), SHARE, device=key.device)
    return Child(plan or G.Plan(g, prob, problems, check), P, classes)
