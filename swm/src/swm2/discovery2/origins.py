"""E16: where does the advantage of practice sit? Repair of E15, whose arm "plain" failed its own condition: ``Kernel(plain=True)`` was meant to have no learned functions, but its sparsity rule, which is trained, raised their prior variance
by a factor of about 500 again, so the functions were learned after all. The numbers that were meant to be tested hardly moved.

numbers        functions and sparsity rule stay as they are at the start (outputs zero); only lengths, sizes, noise and odds are trained. Checked: the functions' part of the prior is exactly zero after training
textbook       eight terms a person writes down without any data: value, square, cube, product with the receiver, saturation, fast and slow memory, product of receiver and slow memory; nothing is trained on any world
moved numbers  the unpractised learner with the trained numbers of the practised one
moved functions the unpractised learner with the trained functions and sparsity rule of the practised one
"""
from __future__ import annotations

import pickle

import numpy as np

from .rec import art

FUNCTIONS = ("phi.", "sparse.", "logv")
RULE = {"numbers": "numbers - practised, mean over 2 to 12 experiments: interval above 0 = practice is more than setting numbers; upper end below 0.1 = numbers are enough",
        "textbook": "textbook - practised: interval above 0 = practice gives more than a person writes down without data; upper end below 0.1 = practice only finds again what stands in the textbook"}


def load(tag):
    return pickle.load(open(art(f"P_{tag}.pkl"), "rb"))


def store(tag, state, seed=0):
    from .kernel import Kernel
    pickle.dump({"cfg": Kernel(plain=True).cfg, "state": state, "steps": 0, "seed": seed}, open(art(f"P_{tag}.pkl"), "wb"), 4)


def numbers(tag, seed, steps=800, bs=6, lr=3e-2):
    """Practice that can set numbers only. Rate 15 times that of the full learner: at 2e-3 a logarithm could move by 0.8 at most in the whole training. Job ``numbers_slow`` checks this choice on the development pack."""
    import torch
    from . import kernel
    from . import nets as N
    from .fields import rounding

    class Numbers(kernel.Kernel):
        def __init__(self, **k):
            super().__init__(plain=True)
            self.cfg = dict(self.cfg, kind="numbers")
            for n, p in self.named_parameters():
                if n.startswith("phi."):
                    p.data[:] = 0.0
                if n.startswith(FUNCTIONS):
                    p.requires_grad_(False)
    N.KIND["numbers"] = Numbers
    try:
        with rounding():
            out = N.fit(tag, cfg=dict(kind="numbers"), steps=steps, bs=bs, lr=lr, seed=seed)
    finally:
        N.KIND.pop("numbers")
    st = load(tag)["state"]
    assert all(float(v.abs().max()) == 0.0 for n, v in st.items() if n.startswith("phi.")), "the functions were trained"
    store(tag, st, seed)
    start = torch.manual_seed(0) and kernel.Kernel(plain=True).state_dict()
    return {**out, "largest change of a number": max(float((v - start[n]).abs().max()) for n, v in st.items() if not n.startswith(FUNCTIONS))}


def terms(z):
    import torch
    xi, xj, xy, f, s = (z[..., i] for i in range(5))
    return torch.stack([xj, xj ** 2 / 2, xj ** 3 / 6, xy, torch.tanh(2 * xj), f, s, xi * s], -1)


def textbook(tag, seed=0, steps=4000):
    """The eight terms, written into the function network by regression on made-up inputs (no world is involved), because the learner reads its functions from there. Everything else as in the unpractised learner."""
    import torch
    from .kernel import Kernel
    torch.manual_seed(seed)
    net = Kernel(plain=True)
    g, opt = torch.Generator().manual_seed(seed), torch.optim.Adam(net.phi.parameters(), 3e-3)

    def draw(n):
        x = torch.randn(n, 6, generator=g) * 1.2
        kind = torch.eye(3)[torch.randint(3, (n,), generator=g)]
        return torch.cat([x[:, :2], x[:, :1] * x[:, 1:2], x[:, 2:5], kind], 1)
    for i in range(steps):
        for q in opt.param_groups:
            q["lr"] = 3e-3 * (1 - i / steps) + 1e-5
        z = draw(512)
        opt.zero_grad()
        ((net.phi(z) - terms(z)) ** 2).mean().backward()
        opt.step()
    with torch.no_grad():
        z = draw(20000)
        y = terms(z)
        left = ((net.phi(z) - y) ** 2).mean(0) / y.var(0)
    st = net.state_dict()
    st["logv"] = torch.zeros_like(st["logv"])                                                # the size the practised learner starts from
    store(tag, st, seed)
    return {"unexplained share per term": left.tolist()}


def moved(tag, source, what):
    """The unpractised learner with one half of a practised one."""
    raw, t = load("E4.gp_raw")["state"], load(source)["state"]
    pick = (lambda n: n.startswith(FUNCTIONS)) if what == "functions" else (lambda n: not n.startswith(FUNCTIONS))
    store(tag, {n: (t[n] if pick(n) else v) for n, v in raw.items()})
    return {"moved": [n for n in raw if pick(n)]}


ARMS = ("numbers", "textbook", "moved_numbers", "moved_functions")


def table():
    from . import fields, rec as R, second
    X, f = fields.table()
    d = R.read_json(second.DRAWN)
    for a in ARMS:
        X[a] = []
        for k in d["kinds"]:
            v = R.result(f"E16.exam.{a}.{k}")["rows"]
            assert [q["world"] for q in v] == [q["world"] for q in R.result(f"E14.exam.random.{k}")["rows"]], "different worlds"
            X[a].append(np.array([[np.mean(q["x"][s]) for q in v] for s in v[0]["x"]]))
        X[a] = np.concatenate(X[a], 1)
    return X, f


def judge(X, f):
    from .claims import boot
    say = lambda v, yes, no: yes if v[1] > 0 else no if v[2] < 0.1 else "undecided"
    a, b = boot(X["numbers"] - X["full"], f), boot(X["textbook"] - X["full"], f)
    return {"numbers": [say(a, "more than numbers", "numbers are enough"), a], "textbook": [say(b, "more than the textbook", "the textbook is enough"), b], "gain over no practice": {k: boot(X["raw"] - v, f) for k, v in X.items() if k != "raw"},
            "random worlds against the textbook": boot(X["textbook"] - X["fields"], f), "by kind": {k: {a: round(float((X["raw"] - v)[:, f == k].mean()), 3) for a, v in X.items() if a != "raw"} for k in np.unique(f)}}
