"""Slow learning across worlds: the update rules (unrolled adaptation, disjoint future queries), the value of a probe (branches from matched states),
and the alternative route (population search over update programs). Training worlds only.
"""
from __future__ import annotations

import copy

import numpy as np

from . import dsl
from . import updaters as U
from . import worlds as W
from .core import Ledger, rng_of
from .evaluate import predict
from .learner import Agent, init_value
from .model import Space


# ---- histories (second moments are symmetric and stored packed) -----------------------------------------------------------------------------------------------------------------------
def pack(G):
    i, j = np.triu_indices(G.shape[-1])
    return G[..., i, j].astype(np.float32)


def unpack(v):
    p = int((np.sqrt(8 * v.shape[-1] + 1) - 1) / 2)
    i, j = np.triu_indices(p)
    G = np.zeros(v.shape[:-1] + (p, p))
    G[..., i, j] = v
    G[..., j, i] = v
    return G


def world_and_probes(key, n_probe=8, bank="meta"):
    w = W.World(*key)
    return w, W.Judge(w, n_probe, bank, menu=2)


def query_run(w, j, reg):
    """The evaluator probes of a TRAINING world as noise-free runs: the disjoint future queries of the unrolled loss."""
    tr = dict(j.canon)
    x, y = j.truth[reg]
    tr["y"], tr["x"] = y, x
    return tr


def history(key, feats_list, policy="random", seed=0, L=None, weights=None, keep_runs=False):
    """One training world: measured runs under a behaviour policy and, per feature set, their second moments."""
    led = Ledger()
    with led.time("world_gen"):
        w, j = world_and_probes(key)
        lab = W.Lab(w, led)
        r = rng_of("hist", seed, *key)
        if not all(np.isfinite(t[1]).all() for t in j.truth.values()):
            return None, led.dump()
    runs, acts, regs = [], [], []
    if policy == "random":
        while True:
            a = [a for a in lab.sample(r, 6) if a["price"] <= W.BUDGET - lab.spent()][:1]
            if not a:
                break
            regs.append(w.regime_at(lab.spent()))
            with led.time("experiment"):
                runs.append(lab.run(a[0]))
            acts.append(a[0])
    else:
        ag = Agent(L, weights, lab, r, ledger=led, select=policy)
        while True:
            q = w.regime_at(lab.spent())
            if not ag.step():
                break
            regs.append(q)
        runs, acts = ag.trials, ag.actions
    out = {"key": list(key), "family": w.family, "after": [w.regime_at(t["spent"]) for t in runs], "price": [a["price"] for a in acts], "sets": []}
    with led.time("moments"):
        for feats in feats_list:
            sp = Space(feats, lab.spec)
            g = [sp.gram(t) for t in runs]
            q = {reg: sp.gram(query_run(w, j, reg)) for reg in j.reg_seen}
            if len(j.reg_seen) == 1:
                q[1] = q[0]
            out["sets"].append({"G": pack(np.stack([x["G"] for x in g])), "b": np.stack([x["b"] for x in g]).astype(np.float32),
                                "yy": np.array([x["yy"] for x in g]), "n": np.array([x["n"] for x in g]), "group": sp.group,
                                "Gq": pack(np.stack([q[0]["G"], q[1]["G"]])), "bq": np.stack([q[0]["b"], q[1]["b"]]).astype(np.float32),
                                "yq": np.array([q[0]["yy"], q[1]["yy"]])})
    if keep_runs:
        out["runs"] = runs
    led.add("training_worlds")
    return out, led.dump()


# ---- torch twin of the update rule ----------------------------------------------------------------------------------------------------
def _batch(items, masks, ng):
    import torch
    K = max(len(i["yy"]) for i in items)
    P = max(len(i["group"]) for i in items)
    B = len(items)
    z = lambda *s: np.zeros(s, np.float64)
    G, b, yy, n, act = z(B, K, P, P), z(B, K, P), z(B, K), z(B, K), z(B, K)
    Gq, bq, yq, O = z(B, 2, P, P), z(B, 2, P), z(B, 2), z(B, P, ng)
    reg = np.zeros((B, K), int)
    for i, (it, m) in enumerate(zip(items, masks)):
        p, k = len(it["group"]), len(it["yy"])
        keep = m[it["group"]].astype(float)
        kk = keep[:, None] * keep[None]
        G[i, :k, :p, :p], b[i, :k, :p] = unpack(it["G"]) * kk, it["b"] * keep
        yy[i, :k], n[i, :k], act[i, :k] = it["yy"], it["n"], 1
        Gq[i, :, :p, :p], bq[i, :, :p], yq[i] = unpack(it["Gq"]) * kk, it["bq"] * keep, it["yq"]
        O[i, np.arange(p), it["group"]] = keep
        reg[i, :k] = it["after"]
    t = lambda a: torch.tensor(a)
    return {k: t(v) for k, v in dict(G=G, b=b, yy=yy, n=n, act=act, Gq=Gq, bq=bq, yq=yq, O=O, reg=reg).items()}


def unroll(th, bt, desc, kind="net", lam0=U.LAM0):
    """Same arithmetic as ``updaters.Rule`` for a batch of worlds; returns hidden-query error after every run [B, K]."""
    import torch
    G, b, yy, n, O = bt["G"], bt["b"], bt["yy"], bt["n"], bt["O"]
    B, K, P = b.shape
    ng = O.shape[2]
    cnt = O.sum(1).clamp(min=1)
    active = (O.sum(1) > 0).double()
    na = active.sum(1).clamp(min=1)
    H = U.H
    h = torch.zeros(B, ng, H, dtype=torch.float64)
    ll_prev = torch.full((B, ng), float(lam0 if kind != "plastic" else 1.0), dtype=torch.float64)
    w = torch.zeros(B, P, dtype=torch.float64)
    live = O.sum(2)
    eye = torch.eye(P, dtype=torch.float64)[None]
    grp = lambda v: torch.einsum("bpg,bp->bg", O, v)
    exp = lambda v: torch.einsum("bpg,bg->bp", O, v)
    Pn = live.sum(1)
    T1, errs = None, []
    dsc = torch.tensor(desc)[None].expand(B, -1, -1)
    ev = None
    for k in range(K):
        Gk, bk, yk, nk = G[:, k], b[:, k], yy[:, k].clamp(min=1e-9), n[:, k].clamp(min=1)
        e = ((yk - 2 * (bk * w).sum(1) + torch.einsum("bp,bpq,bq->b", w, Gk, w)) / yk)
        new = (Gk, bk, yy[:, k], n[:, k])
        if kind == "plastic":
            d2 = grp(torch.diagonal(Gk, dim1=1, dim2=2)) / cnt / nk[:, None]
            d2 = (torch.sqrt(d2.clamp(min=0)) + 1e-9)
            y2 = torch.sqrt(yk / nk) + 1e-9
            if ev is not None:
                d2, y2 = torch.sqrt(0.7 * ev[0] ** 2 + 0.3 * d2 ** 2), torch.sqrt(0.7 * ev[1] ** 2 + 0.3 * y2 ** 2)
            ev = (d2, y2)
            d, sy = exp(d2) + (1 - live), y2
            A = Gk / d[:, :, None] / d[:, None] / nk[:, None, None]
            bb = bk / d / sy[:, None] / nk[:, None]
            ws = w * d / sy[:, None]
            tok = _tokens(A * nk[:, None, None], bb * nk[:, None], nk, ws, torch.ones(B, ng, dtype=torch.float64), (A * nk[:, None, None], bb * nk[:, None], nk), O, cnt, live, eye, e,
                          exp, grp, Pn)
        else:
            cand = new if ev is None else tuple(a + c for a, c in zip(ev, new))
            d, sy = _scales(cand, grp, exp, cnt, live)
            A = cand[0] / d[:, :, None] / d[:, None]
            bb = cand[1] / d / sy[:, None]
            last = (Gk / d[:, :, None] / d[:, None], bk / d / sy[:, None], nk)
            tok = _tokens(A, bb, cand[3].clamp(min=1), w * d / sy[:, None], ll_prev, last, O, cnt, live, eye, e, exp, grp, Pn)
        tok = torch.cat([tok * th["use"], dsc], 2)
        pooled = (h * active[..., None]).sum(1) / na[:, None]
        z = torch.cat([tok, h, pooled[:, None].expand(-1, ng, -1)], 2) @ th["W1"] + th["b1"]
        c, g = torch.tanh(z[..., :H]), torch.sigmoid(z[..., H:])
        hn = g * h + (1 - g) * c
        pooled = (hn * active[..., None]).sum(1) / na[:, None]
        o = (torch.cat([hn, pooled[:, None].expand(-1, ng, -1)], 2) @ th["W2"] + th["b2"])[..., 0]
        o = 8 * torch.tanh(o / 8)
        f = pooled @ th["Wf"] + th["bf"]
        if kind == "plastic":
            v = torch.ones(B, P, dtype=torch.float64) * live
            for _ in range(8):
                v = torch.einsum("bpq,bq->bp", A, v)
                v = v / (v.norm(dim=1, keepdim=True) + 1e-12)
            lm = torch.einsum("bp,bpq,bq->b", v, A, v).detach() + 1e-9
            eta = exp(1.8 * torch.sigmoid(o)) / lm[:, None]
            for _ in range(U.INNER):
                ws = ws + eta * (bb - torch.einsum("bpq,bq->bp", A, ws))
            wn = ws * sy[:, None] / d
        else:
            if ev is not None:
                fg = torch.sigmoid(f)
                fg = torch.where(fg > 0.01, fg, torch.zeros_like(fg))
                cand = tuple(a * (1 - fg).view(-1, *([1] * (a.dim() - 1))) + c for a, c in zip(ev, new))
            ll = (lam0 + o).clamp(-6, 12)
            d, sy = _scales(cand, grp, exp, cnt, live)
            M = cand[0] / d[:, :, None] / d[:, None] + torch.diag_embed(exp(torch.exp(ll)) + (1 - live))
            ws = torch.linalg.solve(M, (cand[1] / d / sy[:, None])[..., None])[..., 0]
            wn = ws * sy[:, None] / d
        on = bt["act"][:, k].bool()
        w = torch.where(on[:, None], wn, w)
        h = torch.where(on[:, None, None], hn, h)
        if kind != "plastic":
            ll_prev = torch.where(on[:, None], ll, ll_prev)
            ev = cand if ev is None else tuple(torch.where(on.view(-1, *([1] * (a.dim() - 1))), a, c) for a, c in zip(cand, ev))
        r = bt["reg"][:, k]
        ix = torch.arange(B)
        gq, bq, yq = bt["Gq"][ix, r], bt["bq"][ix, r], bt["yq"][ix, r].clamp(min=1e-9)
        errs.append(((yq - 2 * (bq * w).sum(1) + torch.einsum("bp,bpq,bq->b", w, gq, w)) / yq).clamp(min=0))
    return torch.stack(errs, 1)


def _scales(ev, grp, exp, cnt, live):
    import torch
    n = ev[3].clamp(min=1e-9)
    d2 = grp(torch.diagonal(ev[0], dim1=1, dim2=2)) / cnt / n[:, None]
    return exp(torch.sqrt(d2.clamp(min=1e-18))) + 1e-9 + (1 - live), torch.sqrt(ev[2].clamp(min=1e-12) / n) + 1e-9


def _tokens(A, b, n, w_prev, ll_prev, last, O, cnt, live, eye, e, exp, grp, Pn):
    import torch
    rms = lambda v: torch.sqrt((grp(v * v) / cnt).clamp(min=1e-18))
    w = torch.linalg.solve(A + torch.diag_embed(exp(torch.exp(ll_prev)) + (1 - live)), b[..., None])[..., 0]
    res = b - torch.einsum("bpq,bq->bp", A, w)
    r2 = (1 - (2 * (b * w).sum(1) - torch.einsum("bp,bpq,bq->b", w, A, w)) / n).clamp(1e-4, 4.0)
    en = torch.sqrt((grp(w * (b - res)) / n[:, None]).clamp(min=1e-18))
    Gk, bk, nk = last
    q = torch.einsum("bpq,bq->bp", Gk, w_prev) - bk
    same = torch.einsum("bpg,bqg->bpq", O, O)
    quad = grp(w_prev * torch.einsum("bpq,bq->bp", Gk * same, w_prev))
    drop = (-2 * grp(w_prev * q) + quad) / nk[:, None]
    ng = O.shape[2]
    f = lambda v: v[:, None].expand(-1, ng)
    T = torch.stack([f(torch.log(n) / 8), rms(b) / n[:, None] * 3, rms(res) / n[:, None] / torch.sqrt(r2)[:, None] * 5, en, rms(w).clamp(max=3), f(torch.sqrt(r2)),
                     f(torch.sqrt(e.clamp(min=0) + 1e-12).clamp(max=3.0)), torch.asinh(10 * drop) / 3, f(torch.log(Pn / n + 1e-3) / 4)], 2)
    return T.clamp(-4, 4)


def loss_of(errs, act, credit):
    """Credit rule of the learner program: which part of the learning curve counts, and on which scale."""
    import torch
    k = errs.shape[1]
    wt = act * (1 + credit.get("late", 0.0) * torch.arange(k, dtype=torch.float64)[None] / k)
    v = torch.log(errs + 0.01) if credit.get("loss", "log") == "log" else errs.clamp(max=4)
    return (v * wt).sum(1) / wt.sum(1)


def train_updater(items, feats, hyps, theta0, kind="net", steps=600, batch=20, lr=4e-3, seed=0, credit=None, valid=None, optim=None, lam0=U.LAM0, log=None, order=None):
    """items: feature-set views with keys of ``history``. ``optim``: optional update expression used in place of Adam (mixed lineage)."""
    import torch
    torch.set_num_threads(1)
    credit = credit or {}
    r = np.random.default_rng([seed, 5])
    desc = U.descriptors(feats)
    ng = len(feats)
    ms = [np.array([f["id"] not in set(h["without"]) for f in feats]) for h in hyps]
    th = {k: torch.tensor(np.array(v, float), requires_grad=True) for k, v in theta0.items()}
    if "use" in th:
        th["use"].requires_grad_(False)
    names = [k for k in th if k != "use" and not (kind == "plastic" and k in ("Wf", "bf"))]
    ps = [th[k] for k in names]
    opt = None
    if optim is None:
        opt = torch.optim.Adam(ps, lr=lr)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps + 1, pct_start=0.1)
    st = {"m": [torch.zeros_like(p) for p in ps], "v": [torch.zeros_like(p) for p in ps], "step": 0}
    hist = []
    for s in range(steps):
        ix = r.integers(0, len(items), batch) if order is None else order[(s * batch) % len(order):][:batch]
        bt = _batch([items[i] for i in ix], [ms[int(r.integers(0, len(ms)))] for _ in ix], ng)
        e = unroll(th, bt, desc, kind, lam0)
        l = loss_of(e, bt["act"], credit).mean()
        g = torch.autograd.grad(l, ps)
        gn = torch.sqrt(sum((x ** 2).sum() for x in g))
        g = [x * min(1.0, 1.0 / (float(gn) + 1e-9)) for x in g]
        if not np.isfinite(float(gn)):
            continue
        if opt is not None:
            for p, x in zip(ps, g):
                p.grad = x
            opt.step()
            sch.step()
        else:
            with torch.no_grad():
                nw = optim([p.unsqueeze(0) for p in ps], [x.unsqueeze(0) for x in g], st, None)
                for p, q in zip(ps, nw):
                    p.copy_(q[0])
            st["step"] += 1
        hist.append(float(l))
    out = {k: v.detach().numpy().copy() for k, v in th.items()}
    return out, hist


def eval_updater(items, feats, hyps, theta, kind="net", lam0=U.LAM0, credit=None, hyp=-1):
    """Mean log query error of the learning curve on given histories, per world."""
    import torch
    torch.set_num_threads(1)
    m = np.array([f["id"] not in set(hyps[hyp]["without"]) for f in feats])
    out, cur = [], []
    th = {k: torch.tensor(np.array(v, float)) for k, v in theta.items()}
    with torch.no_grad():
        for i in range(0, len(items), 40):
            it = items[i:i + 40]
            bt = _batch(it, [m] * len(it), len(feats))
            e = unroll(th, bt, U.descriptors(feats), kind, lam0)
            out += loss_of(e, bt["act"], credit or {}).tolist()
            cur += e.numpy().tolist()
    return np.array(out), cur


def replay_rule(item, feats, mask, kind, theta=None, prog=None, lam=U.LAM0, forget=0.0):
    """Numpy replay of one stored history through any rule: log query error after every run (used for fixed rules and programs)."""
    r = U.Rule(kind, feats, item["group"], mask, theta, prog, lam, forget)
    s, out = r.sel, []
    Gs, Gqs = unpack(item["G"]), unpack(item["Gq"])
    for k in range(len(item["yy"])):
        r.update({"G": Gs[k], "b": item["b"][k].astype(float), "yy": float(item["yy"][k]), "n": float(item["n"][k])})
        q = item["after"][k]
        w = r.w
        e = (item["yq"][q] - 2 * item["bq"][q][s] @ w + w @ Gqs[q][np.ix_(s, s)] @ w) / max(item["yq"][q], 1e-9)
        out.append(max(float(e), 0.0))
    return out


def evolve_program(items, feats, hyps, gens=12, pop=16, seed=0, n_eval=24):
    """The alternative route to a learned update rule: population search over small programs of the evidence statistics."""
    r = np.random.default_rng([seed, 9])
    m = np.array([f["id"] not in set(hyps[-1]["without"]) for f in feats])
    fit = lambda p, ix: float(np.mean([np.mean(np.log(np.array(replay_rule(items[i], feats, m, "ridge", prog=p)) + 0.01)) for i in ix]))
    P = [0.0] + [U.scalar_random(r, U.N_TOK) for _ in range(pop - 1)]
    best, tr, n = None, [], 0
    for g in range(gens):
        ix = r.choice(len(items), min(n_eval, len(items)), replace=False)
        f = np.array([fit(p, ix) for p in P])
        n += len(P) * len(ix)
        o = np.argsort(f)
        best = P[int(o[0])]
        tr.append(float(f[o[0]] - f[P.index(0.0)]) if 0.0 in P else float(f[o[0]]))
        el = [P[int(i)] for i in o[:pop // 4]]
        P = [0.0] + el + [U.scalar_mutate(el[int(r.integers(0, len(el)))], r, U.N_TOK) for _ in range(pop - 1 - len(el))]
    return best, {"gain_by_generation": tr, "replays": n}


# ---- the value of a probe --------------------------------------------------------------------------------------------------------------
def branch_values(key, L, weights, seed=0, n_states=3, n_branch=7, horizon=1, library=()):
    """From matched states of a TRAINING world, try several probes, absorb each result, and measure the drop of the hidden error per cost.
    ``horizon`` > 1 continues every branch with the same follow-up probes before measuring, which credits evidence that pays later."""
    led = Ledger()
    with led.time("world_gen"):
        w, j = world_and_probes(key)
        if not all(np.isfinite(t[1]).all() for t in j.truth.values()):
            return [], led.dump()
    r = rng_of("branch", seed, *key)
    lab = W.Lab(w, led)
    ag = Agent(L, weights, lab, r, library, led)
    out = []

    def err(a, reg):
        x, y, _ = predict(a.freeze(), j.canon, w.T_long, lab.spec)
        return float(np.log(j.errors(x, y, reg).mean() + 0.02))
    stops = set(sorted(r.choice(np.arange(0, 9), n_states, replace=False).tolist()))
    k = 0
    while k <= max(stops):
        if k in stops:
            acts = [a for a in lab.sample(r, n_branch) if a["price"] <= W.BUDGET - lab.spent()]
            if len(acts) >= 3:
                O = ag.summaries(acts)
                follow = lab.sample(r, horizon - 1)
                reg = w.regime_at(lab.spent())
                e0 = err(ag, reg)
                gains, cost = [], [a["price"] + sum(f["price"] for f in follow) for a in acts]
                for q, a in enumerate(acts):
                    b = _clone(ag)
                    for f in [a] + follow:
                        T = {**f}
                        x, y = w.simulate([T], w.T, reg, rng=np.random.default_rng([seed, k, q]))
                        tr = _measured(w, T, x, y, np.random.default_rng([seed, k, q, 1]), lab.spent())
                        b.absorb(T, tr)
                        led.add("branch_experiments")
                    gains.append(e0 - err(b, reg))
                out.append({"O": O, "gain": gains, "price": [a["price"] for a in acts], "cost": cost, "k": k, "family": w.family})
        if not ag.step(None if r.random() < 0.5 else (lab.sample(r, 1) or [None])[0]) if lab.spent() < W.BUDGET - 1.7 else True:
            break
        k += 1
        if lab.spent() >= W.BUDGET - 1.7:
            break
    led.add("training_worlds")
    return out, led.dump()


def _clone(ag):
    b = copy.copy(ag)
    b.L = dict(ag.L, invent=dict(ag.L["invent"], on=False), update=dict(ag.L["update"], split=False))
    b.trials, b.grams, b.actions = list(ag.trials), list(ag.grams), list(ag.actions)
    b.score, b.rules = dict(ag.score), {k: copy.copy(v) for k, v in ag.rules.items()}
    for v in b.rules.values():
        v.preq = list(v.preq)
    b.trace, b.led = None, Ledger()
    return b


def _measured(w, a, x, y, r, spent):
    spec = w.spec()
    tr = W.canon(spec, [a], w.T)
    sg = np.full(w.N, w.sigma)
    if a.get("sensor"):
        sg[a["sensor"]] *= 0.2
    tr["y"] = y + r.normal(0, 1, y.shape) * sg[None, None, :, None]
    tr["x"] = None if x is None else x + r.normal(0, 1, x.shape) * 0.3 * sg[None, None, :, None]
    tr.update(price=a["price"], spent=spent + a["price"], sigma=sg)
    return tr


def train_value(branches, seed=0, steps=1500, lr=3e-3, theta0=None):
    """Regress the measured gain per cost, centred within each matched state (only the ranking of probes matters)."""
    import torch
    torch.set_num_threads(1)
    th = {k: torch.tensor(np.array(v, float), requires_grad=True) for k, v in (theta0 or init_value(seed)).items()}
    ps = list(th.values())
    opt = torch.optim.Adam(ps, lr=lr, weight_decay=1e-4)
    O = [torch.tensor(b["O"]) for b in branches]
    G = [torch.tensor(np.array(b["gain"]) / np.array(b["cost"])) for b in branches]
    r = np.random.default_rng([seed, 3])
    hist = []
    for s in range(steps):
        l = 0.0
        ix = r.integers(0, len(O), 24)
        X = torch.cat([O[i] for i in ix], 1)
        X, fix = X[:-1], X[-1]
        sid = torch.tensor(np.concatenate([[q] * O[i].shape[1] for q, i in enumerate(ix)]))
        y = torch.cat([G[i] for i in ix]).clamp(-2, 2)
        h = torch.tanh(th["A1"].T @ X + th["a1"][:, None])
        h = torch.tanh(th["A2"].T @ h + th["a2"][:, None])
        p = (th["A3"].T @ h + th["a3"][:, None])[0] + th["base"] * fix
        cn = torch.zeros(len(ix), dtype=torch.float64).index_add(0, sid, torch.ones(len(sid), dtype=torch.float64))
        ctr = lambda v: v - (torch.zeros(len(ix), dtype=torch.float64).index_add(0, sid, v) / cn)[sid]
        l = ((ctr(p) - ctr(y)) ** 2).mean() + 0.02 * (p.mean() - y.mean()) ** 2
        g = torch.autograd.grad(l, ps)
        for a, b in zip(ps, g):
            a.grad = b
        opt.step()
        hist.append(float(l))
    return {k: v.detach().numpy().copy() for k, v in th.items()}, hist


def rank_quality(branches, score):
    """Share of the possible gain per cost that a scoring rule realises: 1 = always the best probe of the state, 0 = a random one."""
    num, den = 0.0, 0.0
    for b in branches:
        g = np.array(b["gain"]) / np.array(b["cost"])
        i = int(np.argmax(score(b)))
        num += g[i] - g.mean()
        den += g.max() - g.mean()
    return num / max(den, 1e-9)
