"""Learning which experiment to do next from what it makes possible later.

Credit assignment (addendum 6, R000002/F6). At a history h that the current policy reached: copy the state once per feasible action, do each action,
let a FROZEN copy of the policy finish every branch, and take the final loss of each branch as its return. All branches of one history share the outside
randomness. The critic is fitted to the returns (Huber), the actor to softmax(advantage / temperature), advantage = return minus the mean over the
feasible actions of the same history. ``horizon`` = number of further decisions a branch may take before it is judged; 0 = judged at once (myopic).

The policy sees tokens of what it did and measured. Returns, branches and hidden variables stay in this module.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import core as CO
from . import supervision as SV


class Policy(nn.Module):
    """Recurrent core over history and candidates; one value and one preference per candidate; optionally an answer of its own."""

    def __init__(self, ftok, fact, d=96, blocks=2, depth=2, slots=8, answers=0, core="gated", bins=0, by="policy", span=(-7, 0.5), bind=False):
        super().__init__()
        self.cfg = dict(ftok=ftok, fact=fact, d=d, blocks=blocks, depth=depth, slots=slots, answers=answers, core=core, **({"bins": bins} if bins else {}), **({"by": by} if by != "policy" else {}), **({"bind": bind} if bind else {}), **({"span": tuple(span)} if tuple(span) != (-7, 0.5) else {}))
        self.span = span                                                                     # returns the bins cover
        self.bins, self.logits, self.by = bins, None, by                                      # by "critic": the action with the highest predicted return is taken; the policy head then only explores while learning
        self.tok, self.act = nn.Linear(ftok, d), nn.Linear(fact, d)
        self.S0 = nn.Parameter(torch.randn(slots, d))
        self.core = CO.Core(core, d, blocks, depth, 1, heads=max(1, d // 48))
        self.read = CO.Block(d, max(1, d // 48))
        self.q, self.pi = nn.Linear(d, bins or 1), nn.Linear(d, 1)
        self.ans = nn.Linear(d, answers) if answers else None
        self.how = bind                                                                      # "sum": control with the same number of weights
        self.bind = nn.ModuleList([nn.Linear(d, 4 * d, bias=False), nn.Linear(2 * d, 4 * d, bias=False), nn.Linear(4 * d, d)]) if bind else None      # products of what an action is and what the situation is (FAILURE_LEDGER V30: "this key IF this sign" was never learned by sums)
        for l in (self.q, self.pi):
            nn.init.zeros_(l.weight)
            nn.init.zeros_(l.bias)

    def support(self):
        return torch.linspace(*self.span, self.bins)

    def forward(self, tok, tmask, act, amask, depth=None, tamper=None):
        T, A = self.tok(tok), self.act(act)
        B, a = A.shape[:2]
        S = self.core(self.S0.expand(B, -1, -1), torch.cat([T, A], 1), torch.cat([tmask, amask], 1), depth, tamper=tamper)[0]
        c = torch.cat([S, CO.norm(T)], 1)
        m = torch.cat([amask | True, torch.ones(B, S.shape[1], dtype=torch.bool), tmask], 1)[:, None, None]
        m = torch.cat([amask, m[:, 0, 0, a:]], 1)[:, None, None]
        h = CO.norm(self.read(A, c, m))
        if self.bind:
            u, v, w = self.bind
            a, b = u(h), v(torch.cat([CO.norm(S.mean(1)), CO.norm((CO.norm(T) * tmask[..., None]).sum(1))], -1))[:, None]
            h = h + w(nn.functional.gelu(a + b) if self.how == "sum" else a * b)
        pi = self.pi(h)[..., 0].masked_fill(~amask, -1e9)
        q = self.q(h)
        if self.bins:                                                                        # a distribution over returns; its mean is the value (gradients stay bounded, the mean is not biased by rare large losses)
            self.logits, q = q, (torch.softmax(q, -1) * self.support()).sum(-1, keepdim=True)
        return q[..., 0], pi, (torch.log_softmax(self.ans(S.mean(1)), -1) if self.ans else None)


def two_hot(x, support):
    """A number as weights of its two neighbours on the grid; the mean of the weights is the number (inside the grid)."""
    x = x.clamp(support[0], support[-1])
    k = torch.searchsorted(support, x.contiguous(), right=True).clamp(1, len(support) - 1)
    u = (x - support[k - 1]) / (support[k] - support[k - 1])
    return torch.zeros(*x.shape, len(support)).scatter(-1, k[..., None] - 1, 1 - u[..., None]).scatter(-1, k[..., None], u[..., None])


# ---------------------------------------------------------------- environments: all outcomes are drawn before the first decision
class Twins:
    """Paired problems with equal immediate values. A clue tells which of two keys opens the path; the key then tells which lens is right; with both, reading
    shows the hidden answer (of 4). ``peek`` halves the possibilities at once but leaves too little budget for the path (3 units). Order and looks of the actions are random."""
    NAMES = ("keyA", "keyB", "lens0", "lens1", "read", "peek", "stop")
    A, FT, FA, ANS, BUDGET = 7, 7 + 2 + 2 + 4 + 2 + 4 + 3, 7 + 4, 4, 3                              # the last 3 columns: when it happened

    def __init__(self, r, B, clue=True):
        self.B, self.clue_on = B, clue
        half = B // 2                                                                         # twins: same everything, opposite clue
        two = lambda x: np.concatenate([x, x])
        self.clue = np.concatenate([np.zeros(half, int), np.ones(half, int)])
        self.y, self.lens, self.other = two(r.integers(0, 4, half)), two(r.integers(0, 2, half)), two(r.integers(1, 4, half))
        self.noise = two(r.integers(0, 4, (half, 3)))
        self.lie = two(r.integers(0, 2, half))
        self.perm = np.argsort(two(r.random((half, self.A))), 1)                              # position -> action
        self.look = two(r.normal(0, 1, (half, self.A, 4)))
        self.hist = np.full((B, 3), -1)
        self.n = np.zeros(B, int)
        self.over = np.zeros(B, bool)

    def clone(self, rows):
        o = copy.copy(self)
        for k, v in vars(self).items():
            if isinstance(v, np.ndarray):
                setattr(o, k, v[rows].copy())
        o.B = len(rows)
        return o

    def view(self):
        B = self.B
        tok = np.zeros((B, 4, self.FT), np.float32)
        tm = np.zeros((B, 4), bool)
        tm[:, 0] = True
        tok[:, 0, 7 + 2 + 2 + 4:7 + 2 + 2 + 4 + 2] = np.eye(2)[self.clue] if self.clue_on else 0.5
        i = np.arange(B)
        key, lens = np.zeros(B, bool), np.zeros(B, bool)
        for t in range(3):
            a = self.hist[:, t]
            tm[:, t + 1] = a >= 0
            x = tok[:, t + 1]

            def put(m, col, v=1):
                x[i[m], (col[m] if isinstance(col, np.ndarray) else col)] = v
            put(a >= 0, a)
            put(a >= 0, 21 + t)                                                                # order of events; without it a reading before and after the key look alike
            k = (a == 0) | (a == 1)
            right = k & (a == self.clue)
            key |= right
            put(k, 7 + np.where(right, self.lens, self.lie))                                   # the outcome looks the same for both keys
            l = (a == 2) | (a == 3)
            lens |= l & (a - 2 == self.lens)
            put(l, 9)
            put(a == 4, 11 + np.where(key & lens, self.y, self.noise[:, t]))
            put(a == 5, 17 + self.y)
            put(a == 5, 17 + (self.y + self.other) % 4)
        act = np.concatenate([np.eye(7)[self.perm], np.take_along_axis(self.look, self.perm[..., None], 1)], -1).astype(np.float32)
        am = np.ones((B, 7), bool)
        am &= ~((self.n >= self.BUDGET) | self.over)[:, None] | (self.perm == 6)
        return tok, tm, act, am

    def step(self, a):
        k = self.perm[np.arange(self.B), a]
        go = (k != 6) & ~self.over & (self.n < self.BUDGET)
        self.hist[np.flatnonzero(go), self.n[go]] = k[go]
        self.n += go
        self.over |= ~go | (self.n >= self.BUDGET)

    def rich(self):
        """Privileged: the action that makes the next reading informative. Used only to produce histories from which the ANSWER is learned; the policy never sees or imitates it."""
        want = np.where(self.n == 0, self.clue, np.where(self.n == 1, 2 + self.lens, 4))
        return (self.perm == want[:, None]).argmax(1)

    def done(self):
        return self.over

    def loss(self, net):
        with torch.no_grad():
            la = net(*map(torch.as_tensor, self.view()))[2]
        return -la[torch.arange(self.B), torch.as_tensor(self.y)].numpy().astype(float)

    def exact(self):
        """Loss of a perfect reader of the history (Bayes), so that a plan can be judged apart from the learned answer."""
        h = self.hist
        key, lens, out = np.zeros(self.B, bool), np.zeros(self.B, bool), np.full(self.B, math.log(4))
        for t in range(3):
            key |= h[:, t] == self.clue
            lens |= h[:, t] - 2 == self.lens
            ok = (h[:, t] == 4) & (key & lens if self.clue_on else False)
            out = np.where(ok, 0.0, np.where(h[:, t] == 5, np.minimum(out, math.log(2)), out))
        return out

    def kinds(self, a):
        return self.perm[np.arange(self.B), a]


class Pilots:
    """Real tables whose inputs are hidden in ``G`` groups. ``buy`` j makes group j usable, for the learning rows and for every later use (price 4). ``pilot`` j is a quick real
    trial of group j on a few separate rows (price 1): it returns how well a specialist made from them predicted the rest of them, and gives nothing usable.
    The final loss is that of the specialist generated from the bought groups, on independent rows. All of it is measured beforehand by ``pilots.table``."""
    PB, PP, BUDGET = 4, 1, 12

    def __init__(self, tab, rows, r=None):
        self.t, self.G = tab, tab["pilot"].shape[1]
        self.A, self.FT, self.FA, self.ANS = 2 * self.G + 1, 3 + self.G + 3 + 4, 3 + self.G + 3 + 4, 0
        self.ix = np.asarray(rows)
        self.B = len(self.ix)
        self.mask = np.zeros(self.B, int)
        self.pil = np.zeros((self.B, self.G), int)
        self.left = np.full(self.B, self.BUDGET)
        self.over = np.zeros(self.B, bool)
        r = r or np.random.default_rng(0)
        self.name = np.argsort(r.random((self.B, self.G)), 1)                                 # neutral names of the groups
        self.log = np.full((self.B, 16), -1)
        self.n = np.zeros(self.B, int)

    clone = Twins.clone

    def _has(self, j=None):
        return (self.mask[:, None] >> np.arange(self.G)) & 1

    def view(self):
        B, G = self.B, self.G
        T = self.pil.sum(1).max(initial=0)
        card = self.t["card"][self.ix]
        has, nb = self._has(), self._has().sum(1)
        rem = np.stack([self.left / 12, nb / 3, self.t["now"][self.ix, self.mask]], 1)           # what the investigator itself can measure: cross-checked loss on its learning rows
        g = np.zeros((B, G, self.FT), np.float32)                                              # one token per group: name, state, what the pilots said
        g[:, :, 0] = has
        g[:, :, 1] = self.pil > 0
        g[:, :, 2] = self.t["cols"][self.ix] / 5
        g[np.arange(B)[:, None], np.arange(G)[None], 3 + self.name] = 1
        g[:, :, 3 + G:3 + G + 3] = np.where(self.pil[..., None] > 0, self.t["pilot"][self.ix], 0)
        h = np.zeros((B, 1, self.FT), np.float32)
        h[:, 0, :3], h[:, 0, -4:] = rem, card
        act = np.concatenate([g, g, h], 1)
        act = np.concatenate([act, np.zeros((B, 2 * G + 1, 0), np.float32)], -1)
        act[:, :G, -4], act[:, G:2 * G, -3], act[:, -1, -2] = 1, 1, 1                              # pilot, buy, stop
        am = np.zeros((B, 2 * G + 1), bool)
        on = ~self.over
        am[:, :G] = (self.pil == 0) & (has == 0) & (self.left >= self.PP)[:, None] & on[:, None]
        am[:, G:2 * G] = (has == 0) & (self.left >= self.PB)[:, None] & on[:, None]
        am[:, -1] = True
        tok = np.concatenate([h, g], 1)
        return tok, np.ones((B, G + 1), bool), act.astype(np.float32), am

    def step(self, a):
        G, i = self.G, np.arange(self.B)
        a = np.where(self.over, 2 * G, a)
        p, b, s = a < G, (a >= G) & (a < 2 * G), a == 2 * G
        self.pil[i[p], a[p]] = 1
        self.mask[b] |= 1 << (a[b] - G)
        self.left -= p * self.PP + b * self.PB
        self.log[i[~s], self.n[~s]] = a[~s]
        self.n += ~s
        self.over |= s | (self.left < self.PP)

    def done(self):
        return self.over

    def loss(self, net=None):
        """Log loss minus that of the class shares, so 0 = nothing bought."""
        return (self.t["loss"][self.ix, self.mask] - self.t["loss"][self.ix, 0]).astype(float)

    def kinds(self, a):
        return np.where(a < self.G, 0, np.where(a < 2 * self.G, 1, 2))


# ---------------------------------------------------------------- rolling out and learning
def ask(net, env, by=None, **kw):
    v = [torch.as_tensor(x) for x in env.view()]
    with torch.no_grad():
        q, pi, _ = net(*v, **kw)
    if (by or net.by) == "critic":
        pi = (q / 0.05).masked_fill(~v[3], -1e9)
    return q.numpy(), pi.numpy(), v[3].numpy()


def pick(pi, am, u=None, eps=0.0, greedy=True):
    if greedy:
        return pi.argmax(1)
    p = np.exp(pi - pi.max(1, keepdims=True)) * am
    p /= p.sum(1, keepdims=True)
    p = (1 - eps) * p + eps * am / am.sum(1, keepdims=True)
    return (p.cumsum(1) < u[:, None] * p.sum(1, keepdims=True)).sum(1).clip(0, p.shape[1] - 1)


def finish(net, env, horizon, limit=20):
    """Let the policy go on for at most ``horizon`` decisions (greedy)."""
    for _ in range(min(horizon, limit)):
        if env.done().all():
            break
        _, pi, am = ask(net, env)
        env.step(pick(pi, am))
    return env


def branches(net, env, horizon, answer=None):
    """Returns [B, A] of every feasible action after a frozen continuation; infeasible = nan."""
    _, _, _, am = env.view()
    B, A = am.shape
    i, a = np.nonzero(am)
    e = env.clone(i)
    e.step(a)
    finish(net, e, horizon)
    R = np.full((B, A), np.nan)
    R[i, a] = -e.loss(answer or net)
    return R, len(i)


def learn(make, net, rounds=60, B=128, inner=6, horizon=20, temp=0.1, lr=1e-3, seed=0, shuffle=False, minutes=None, log=None, thin=1.0, warm=0, wide=512, rich=0.0, starts=0.0, credit="hindsight", calm=0.03, follow=None, wander=False, relative=False):
    """``relative``: values are differences to the mean return of all actions of the state (same choice, less to represent). ``wander``: histories are made by random choices instead of the exploring head (is a learned explorer needed at all?). ``follow``: who finishes a branch, "policy" (the exploring head) or "critic" (default: whoever decides in this network). Histories always come from the policy head. ``make(r, B)`` -> environment. ``thin``: share of the decision points that are labelled by branching (chosen at random). ``warm``: steps in which only the reading of evidence is learned, on histories of ``wide`` random investigations
    (no plan is shown, nothing is imitated); afterwards such histories stay in the mixture. ``rich``: share of actions in these histories that come from ``env.rich`` (excellent evidence first; identical for all arms). ``starts``: share of episodes whose first actions (0 to all but one) come from ``env.rich`` with probability ``rich``, so that
    late states are visited at all; the policy then acts by itself, and every action is judged by its return only, never imitated. ``credit``: "expected" raises the average measured return of the policy's own choice
    probabilities (every action's branch is measured, so this is the exact gradient of the expected return; ``calm`` weighs a term that keeps it from committing early); "critic" imitates the choice that the critic, fitted with squared error and therefore predicting the EXPECTED return, would make: every action keeps a target, however rarely the policy takes it; "cooling" starts as "hindsight", which is optimistic and finds plans, and has moved to "critic", which is right under uncertainty, after 60% of the rounds; "hindsight" (old, FAILURE_LEDGER V10) imitates what was best
    in the single problem and gambles when the outcome is uncertain. One round: collect histories with the current policy, freeze it, label by branching, fit. Returns the record of training."""
    torch.manual_seed(seed)
    o = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    hist, sims, t0 = [], 0, time.time()
    total = rounds * inner

    def anything(r, B):
        """Loss of the answer after investigations of random length that never stop by themselves; their actions are random or, with probability ``rich``, privileged."""
        env = make(r, B)
        for _ in range(int(r.integers(1, env.BUDGET + 1))):
            am = env.view()[3] & (env.perm != env.A - 1)
            a = np.where(am.any(1), pick(np.zeros(am.shape), am, r.random(B), 0.0, False), (env.perm == env.A - 1).argmax(1))
            env.step(np.where(r.random(B) < rich, env.rich(), a) if rich else a)
        return F.nll_loss(net(*map(torch.as_tensor, env.view()))[2], torch.as_tensor(env.y))
    for k in range(warm):
        l = anything(np.random.default_rng([seed, 10 ** 6 + k]), wide)
        for g in o.param_groups:
            g["lr"] = lr * min(1, (k + 1) / 50)
        o.zero_grad()
        l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        o.step()
        if log and k % 200 == 199:
            print("reading", k + 1, round(float(l.detach()), 4), round(time.time() - t0), "s", flush=True)
    for k in range(rounds):
        if log:
            SV.breathe()                                                                     # an unread review stops long practice here (R000004/F13, R000006)
        r = np.random.default_rng([seed, k])
        net.logits = None                                                                    # belongs to the last pass, not to the network
        frozen = copy.deepcopy(net).eval()
        frozen.by = follow or net.by
        env = make(r, B)
        data, eps, t = [], 1.0 if wander else max(0.1, 1 - 2 * k / rounds), 0
        led = np.where(r.random(env.B) < starts, r.integers(0, getattr(env, "BUDGET", 1), env.B), 0) if starts else np.zeros(env.B, int)
        while not env.done().all():                                                           # histories of the current policy, with some exploration
            live = np.flatnonzero(~env.done() & (r.random(env.B) < thin))
            if len(live):
                e = env.clone(live)
                R, n = branches(frozen, e, horizon)
                sims += n
                data.append((e.view(), R, None))
            _, pi, am = ask(frozen, env, by="policy")
            a = pick(pi, am, r.random(env.B), eps, False)
            env.step(np.where((t < led) & (r.random(env.B) < rich), env.rich(), a) if starts else a)
            t += 1
        final = None
        if net.ans is not None:
            final = (env.view(), env.y)
        for s in range(inner):
            loss = 0
            for v, R, _ in data:
                q, pi, _ = net(*map(torch.as_tensor, v))
                am = torch.as_tensor(v[3])
                Rt = torch.as_tensor(np.nan_to_num(R), dtype=torch.float32)
                if shuffle:                                                                    # control: returns of other actions
                    g = torch.rand(Rt.shape).masked_fill(~am, 9).argsort(1).argsort(1)
                    srt = torch.where(am, Rt, torch.full_like(Rt, 9e9)).gather(1, torch.rand(Rt.shape).masked_fill(~am, 9).argsort(1))
                    Rt = srt.gather(1, g).masked_fill(~am, 0)
                c = am.sum(1, keepdim=True)
                adv = Rt - (Rt * am).sum(1, keepdim=True) / c
                if relative:                                                                 # the deciding head learns how much better than the other actions, not how hard the problem is
                    Rt = adv
                target = torch.softmax((adv / temp).masked_fill(~am, -1e9), 1)
                many = (c[:, 0] > 1).float()
                lp = torch.log_softmax(pi, 1).masked_fill(~am, 0)
                if credit == "expected":
                    p = lp.exp() * am
                    actor = -(p * adv).sum(1) + calm * (p * lp).sum(1)
                    critic = (F.mse_loss(q, Rt, reduction="none") * am).sum(1) / c[:, 0]
                elif credit in ("critic", "cooling"):
                    qa = q.detach() * am
                    qa = qa - qa.sum(1, keepdim=True) / c
                    if credit == "cooling":
                        u = min(1.0, k / (0.6 * rounds))
                        qa = (1 - u) * adv + u * qa
                    actor = -(torch.softmax((qa / temp).masked_fill(~am, -1e9), 1) * lp).sum(1)
                    critic = (F.mse_loss(q, Rt, reduction="none") * am).sum(1) / c[:, 0]
                else:
                    actor = -(target * lp).sum(1)
                    critic = (F.huber_loss(q, Rt, reduction="none") * am).sum(1) / c[:, 0]
                if net.bins:
                    critic = (-(two_hot(Rt, net.support()) * torch.log_softmax(net.logits, -1)).sum(-1) * am).sum(1) / c[:, 0]
                loss = loss + ((actor + critic) * many).sum() / many.sum().clamp(min=1) / len(data)
            if final:
                la = net(*map(torch.as_tensor, final[0]))[2]
                loss = loss + F.nll_loss(la, torch.as_tensor(final[1]))
                if warm:
                    loss = loss + anything(np.random.default_rng([seed, 2 * 10 ** 6 + k * inner + s]), wide // 2)
            for g in o.param_groups:
                g["lr"] = lr * min(1, (k * inner + s + 1) / 20) * (1 - 0.9 * (k * inner + s) / total)
            o.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            o.step()
        hist.append(round(float(loss.detach()), 4))
        if log and k % log == log - 1:
            print(k + 1, hist[-1], round(time.time() - t0), "s", flush=True)
        if minutes and time.time() - t0 > 60 * minutes:
            break
    return {"loss": hist, "branches": sims, "seconds": round(time.time() - t0, 1), "rounds": len(hist)}


def play(chooser, env, net=None):
    """One investigation per row. ``chooser(env)`` -> positions. Returns (final loss, kinds of the actions taken)."""
    K = []
    for _ in range(20):
        if env.done().all():
            break
        a = chooser(env)
        K.append(np.where(env.done(), -1, env.kinds(a)))
        env.step(a)
    return env.loss(net), (np.stack(K, 1) if K else np.zeros((env.B, 0), int))


def by_policy(net, **kw):
    return lambda env: pick(*ask(net, env, **kw)[1:])


def at_random(seed):
    r = np.random.default_rng(seed)

    def f(env):
        am = env.view()[3].copy()
        return pick(np.zeros(am.shape), am, r.random(env.B), 0.0, False)
    return f


def myopic_exact(net):
    """Best action if judged immediately: every action tried in a copy. Privileged about outcomes, blind to the future."""
    return lambda env: np.nan_to_num(branches(net, env, 0)[0], nan=-1e9).argmax(1)


def ranking(net, env, horizon=20):
    """Agreement of the predicted values with measured returns at one state: rank correlation, regret of the first choice, scale error."""
    R, _ = branches(net, env, horizon)
    q, pi, am = ask(net, env)
    rho, reg, rnd = [], [], []
    for i in range(env.B):
        m = am[i]
        if m.sum() < 3 or np.ptp(R[i, m]) < 1e-9:
            continue
        a, b = np.argsort(np.argsort(q[i, m])), np.argsort(np.argsort(R[i, m]))
        rho.append(np.corrcoef(a, b)[0, 1])
        reg.append(np.nanmax(R[i]) - R[i, pi[i].argmax()])
        rnd.append(np.nanmax(R[i]) - np.nanmean(R[i]))
    ok = am & np.isfinite(R)
    return {"rank_correlation": float(np.mean(rho)), "regret": float(np.mean(reg)), "regret_random": float(np.mean(rnd)), "value_error": float(np.sqrt(np.mean((q[ok] - R[ok]) ** 2))), "histories": len(rho)}
