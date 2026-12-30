"""The language learned from paid labels themselves (results/swm3/v3cpu/DESIGN_DIRECT.md). ``chains.learned`` needs finds: a net fitted to 1,024 labels of a problem, then described. Here every problem met brings its few labels only. In turns: which expressions
explain the labels of each problem under the present curves (search, exact chance); then the shared curves are moved uphill on the exact chance of all these labels together, every problem's own borders, names and blur summed out; then the choices are counted.
Nothing but labels enters: no net, no imagined answers, no formula"""
import numpy as np
import torch

from . import chains as CH, readers as RE


def chance(heard, v):
    """Log chance of the labels for one number v [n] in units, as ``Heard.evidence``, but between two places of the table in proportion: gradients reach v"""
    p = (torch.special.ndtr(v.double()) * RE.BINS - .5).clamp(0, RE.BINS - 1 - 1e-6)
    lo = p.detach().floor().long()
    up = (p - lo)[:, None] * heard.Y
    N = torch.zeros(RE.BINS, heard.k, dtype=torch.float64).index_add(0, lo, heard.Y - up).index_add(0, lo + 1, up)
    F = torch.einsum("bk,sbij->skij", N, RE.TABLE)
    m = F.detach().masked_fill(RE.LATER == 0, -1e300).amax((-1, -2))
    M = (F - m[..., None, None]).exp() * RE.LATER
    A = {0: torch.zeros(len(RE.SOFT), 1, RE.GRID + 1, dtype=torch.float64)}
    A[0][..., 0] = 1.
    full = (1 << heard.k) - 1
    for s in range(1, full + 1):
        A[s] = sum(A[s ^ (1 << a)] @ M[:, a] for a in range(heard.k) if s >> a & 1)
    return (A[full][:, 0, -1].clamp(min=1e-300).log() + m.sum(-1) + heard.blur + heard.ways).logsumexp(0)


def explained(P, L, seed=0, keep=12, **kw):
    """P: {name: (U [n, d], y, k)} -> {name: ([(share, expression)], log chance a label)}: what every problem's labels say it is, in the language L"""
    said, minds = {}, {}
    for i, (n, (U, y, k)) in enumerate(P.items()):
        M = CH.Chains(L, U, y, k, seed=seed + i, **kw)
        H = M.search()[:keep]
        w = np.exp([v - H[0][0] for v, _ in H])
        said[n], minds[n] = (list(zip((w / w.sum()).tolist(), (e for _, e in H))), float(np.logaddexp.reduce([v for v, _ in H]) / len(y))), M
    return said, minds


def climb(minds, said, scales, bends, steps=250, part=12, smooth=20., rate=.03, seed=0):
    """The shared curves uphill on the chance of all labels; an expression of a problem is drawn by its share at every step. ``smooth``: price of a bow in a curve, in the same units as the labels (log chance)"""
    g, r, names = torch.Generator().manual_seed(seed), np.random.default_rng(seed), list(minds)
    S, B = scales.clone().requires_grad_(True), bends.clone().requires_grad_(True)
    opt = torch.optim.Adam([S, B], lr=rate)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, rate, total_steps=steps)
    bow = lambda c: ((c[:, 2:] - 2 * c[:, 1:-1] + c[:, :-2]) ** 2).sum()
    L, log = CH.Grammar(S, B), []
    for _ in range(steps):
        opt.zero_grad()
        up = 0.
        for i in torch.randperm(len(names), generator=g)[:part].tolist():
            M, H = minds[names[i]], said[names[i]][0]
            e = H[r.choice(len(H), p=[s for s, _ in H])][1]
            here, M.lang = M.lang, L
            up = up + chance(M.heard, M.unit(M.value(e, M.terms(torch.cat([M.X, M.known]))))[:M.n])
            M.lang = here
        cost = -up * len(names) / min(part, len(names)) + smooth * (bow(S) + bow(B))
        (cost / len(names)).backward()
        opt.step()
        plan.step()
        log.append(float(up) / min(part, len(names)))
    return *CH.tidy(S.detach(), B.detach()), log


def learned(P, rounds=4, seed=0, begin=None, note=None, **kw):
    """-> language, what it says of the problems it learned from"""
    scales, bends = begin or CH.start(seed=seed)
    L = CH.Grammar(scales, bends)
    for r in range(rounds + 1):
        said, minds = explained(P, L, seed=100 * r)
        if note:
            note(r, L, said)
        if r == rounds:
            break
        scales, bends, _ = climb(minds, said, L.scales, L.bends, seed=r, **kw)
        L = CH.counted(said, scales, bends)
    return CH.counted(said, L.scales, L.bends), said
