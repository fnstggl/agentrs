"""``research_episode``: the one way in which an investigator works on a problem. Training, investigation, generation, evaluation, editing and the tests of descendants all call it.

    state    initial portion of evidence, thinking, K graphs with learning rules, belief
    repeat   think; forecast what every open action would show; choose an action that can still be paid; write the forecast down; the host carries the action out; revise
    export   the chosen graph and its learning rule. Nothing learned in a trial leaves the episode.

The host (``Public`` in worlds.py, ``Bill`` here) owns evidence and budget. ``deploy`` stands outside: it starts a fresh learner from the artifact, lets it learn from the evidence that was bought and
asks the private judge. One action is carried out for every problem in every round; problems that chose the same kind of action are computed together."""
from __future__ import annotations

import dataclasses
import hashlib
import math
from types import SimpleNamespace

import torch

from . import graph as G
from . import keyed as KE
from . import lab as LAB
from . import learn as LE
from . import solve as SO
from . import bank as BK, tables as TB
from . import workspace as WS
from . import plastic as PL, routes as RT, integrate as IM, switches as SW, assembly as AS, combine as CO, conventions as CV
from . import probe as PB

A = {n: i for i, n in enumerate(WS.ACTIONS)}
M = 1e6                                                                                      # work is counted in millions of floating point operations


@dataclasses.dataclass
class Budget:
    work: float | torch.Tensor = 100000.0                                                    # millions of operations for everything: thinking, writing, trials, deployment
    labels: int = 128
    rounds: int = 8                                                                          # most decisions
    trial: int = 24                                                                          # updates of a trial
    final: int = 96                                                                          # most updates of the deployed learner
    how: str = "descent"                                                                     # how a child learns: "descent" (rules, updates) or "solve" (solve.py: written means and spreads of its weights, exact solve)
    starts: int = 4                                                                          # independent starts of a solved child


class Intervention:
    """What an experimenter does to an episode from outside. The default does nothing. ``feedback``: "own", "none" (a trial says nothing), "swapped" (what the trials of another problem said).
    ``taught``: the draws of the writer carry no gradient, because it is taught with other graphs. ``recall`` (state, ratings [B, L]) -> ratings by which graphs are taken from the memory instead of the investigator's."""

    def __init__(self, feedback="own", tamper=None, graphs=None, rules=None, depth=None, stop_at=None, taught=False, made=None, recall=None):
        self.recall = recall
        self.made = made                                                                     # written means of the weights: None as written, "none" zero, or a function
        self.feedback, self.tamper, self.graphs, self.rules, self.depth, self.stop_at, self.taught = feedback, tamper, graphs, rules, depth, stop_at, taught


class Memory:
    """Graphs that earlier problems left behind. ``graphs`` [L] for all problems, or [B * L] with ``B``: another pool for every problem. The investigator knows of an entry what it computes, nothing else."""

    def __init__(self, graphs, B=None):
        self.graphs, self.B, self.L = graphs, B, len(graphs) if B is None else len(graphs) // B

    def cards(self, agent, B):
        c = agent.card(agent.writer.encode(self.graphs)[1])
        return c[None].expand(B, -1, -1) if self.B is None else c.view(B, self.L, -1)

    def pick(self, w, j):
        """Entries j [W, m] for the problems w [W]"""
        return self.graphs.pick((j if self.B is None else w[:, None] * self.L + j).flatten())

    def flops(self, agent, n):
        """Of asking about every entry in a state with n [B] rows (forward)."""
        m = sum(p.numel() for p in agent.net[0].parameters())
        return self.L * agent.blocks * (2.0 * m + 4 * (agent.S + n.float()) * agent.d)


class Learned:
    """The investigator chooses. ``sure``: the most likely action instead of a draw."""

    def __init__(self, sure=False, heat=1.0):
        self.sure, self.heat = sure, heat

    def __call__(self, s, logits, open_, r):
        l = (logits.float() / self.heat).masked_fill(~open_, -1e9)
        return l.argmax(1) if self.sure else KE.choose(torch.softmax(l, 1), s.key, ("action", r))


class Script:
    """A fixed sequence written down beforehand (names of the actions after round 0, which is the first writing, or with ``begin`` "retrieve" the first look into the memory); what cannot be paid becomes deployment."""

    def __init__(self, *names, begin="write"):
        self.names, self.begin = names, begin

    def __call__(self, s, logits, open_, r):
        a = A[self.names[r - 1]] if r <= len(self.names) else 0
        return torch.where(open_[:, a], a, 0)


class Chance:
    def __call__(self, s, logits, open_, r):
        return KE.choose(open_.float(), s.key, ("action by chance", r))


class First:
    """Forced first actions [B, m] (-1: free) from round ``at`` on, then ``then``: the branches of a fork."""

    def __init__(self, at, acts, then):
        self.at, self.acts, self.then = at, acts, then

    def __call__(self, s, logits, open_, r):
        a = self.then(s, logits, open_, r)
        if self.at <= r < self.at + self.acts.shape[1]:
            f = self.acts[:, r - self.at]
            a = torch.where((f >= 0) & open_.gather(1, f.clamp(min=0)[:, None])[:, 0], f, torch.where(f >= 0, 0, a))
        return a


class State(SimpleNamespace):
    """Everything an episode is at one moment: plain tensors by problem [B, ..] or by hypothesis [B * K, ..], graphs and rules. ``pick`` forks it, ``pack`` writes it down as bytes."""

    def pick(self, i):
        K, k = self.K, (i[:, None] * self.K + torch.arange(self.K, device=i.device)[None]).flatten()
        f = lambda v: v.pick(k) if isinstance(v, G.Graphs) else {a: b[k] for a, b in v.items()} if isinstance(v, dict) else v if not torch.is_tensor(v) else v[i]
        return State(**{a: f(v) for a, v in self.__dict__.items()})

    def pack(self):
        import io
        b = io.BytesIO()
        torch.save({a: ("graphs", {x: getattr(v, x).cpu() for x in G.Graphs.F}) if isinstance(v, G.Graphs) else {x: y.cpu() for x, y in v.items()} if isinstance(v, dict) else v.cpu() if torch.is_tensor(v) else v
                    for a, v in self.__dict__.items()}, b)
        return b.getvalue()

    @staticmethod
    def unpack(raw, device="cuda"):
        import io
        d = torch.load(io.BytesIO(raw), map_location=device, weights_only=True)
        return State(**{a: G.Graphs(**v[1]) if isinstance(v, tuple) else v for a, v in d.items()})


LOW = True                                                                                   # 16-bit matrices in the investigator. Against 32 bits: 1% of the drawn graphs differ (ties), states by 0.3%, no action. False: the reference


def _amp(s):
    return torch.autocast("cuda", torch.bfloat16, enabled=LOW and s.Z.is_cuda)


def _info(s, env, budget):
    return torch.stack([torch.log(s.n + 1.0) / 5, env.k / 4, (s.work / s.cap).clamp(max=2), torch.log(s.cap) / 10, torch.full_like(s.work, s.round / budget.rounds), s.n / budget.labels], 1)


def begin(agent, env, budget, key):
    """The free first portion of evidence and nothing else."""
    B, K, dev = env.B, agent.K, env.dev
    n = torch.full((B,), env.first, device=dev)
    X, y, on = env.rows(n)
    s = State(key=key, K=K, round=0, n=n, work=torch.zeros(B, device=dev), cap=torch.as_tensor(budget.work, dtype=torch.float, device=dev).expand(B).clone(), Z=agent.slots[None].expand(B, -1, -1), alive=torch.ones(B, dtype=torch.bool, device=dev),
              pickd=torch.zeros(B, dtype=torch.long, device=dev), graphs=None, rule=None, flops=torch.zeros(B, K, device=dev), tried=torch.zeros(B, K, WS.TRIED, device=dev), E=None, made=None, how=budget.how, starts=budget.starts)
    with _amp(s):
        s.E = agent.label(X, y, torch.full(y.shape, torch.nan, device=dev))
    return s


def think(agent, env, budget, s, iv, questions=None, cards=0):
    """One stage of recurrent thought for every problem that is still open, and what can be read off the state afterwards."""
    X, y, on = env.rows(s.n)
    c = agent.flops(s.n) / M * ((iv.depth or agent.depth) / agent.depth)
    with _amp(s):
        Z, E, q = agent.think(s.Z, s.E, on, _info(s, env, budget), questions, iv.depth, iv.tamper)
        go = s.alive[:, None, None]
        s.Z, s.E = torch.where(go, Z, s.Z.to(Z.dtype)), torch.where(go, E, s.E.to(E.dtype))
        h = s.Z[:, agent.where["hypotheses"]]
        w = torch.cat([s.Z[:, agent.where["uncertainty"]].mean(1), s.Z[:, agent.where["history"]].mean(1) + h.mean(1)], 1)
        f = WS.norm(h)                                                                       # heads read directions, not sizes
        w = WS.norm(w)
        o = SimpleNamespace(belief=torch.log_softmax(agent.belief(f)[..., 0].float(), 1), act=agent.act(w).float(), value=agent.value(w.detach()).float(), trial=agent.expect(f).float(), rows=agent.expect_rows(WS.norm(s.Z[:, agent.where["uncertainty"]].mean(1))).float(),
                            direct=None if q is None or q.shape[1] == cards else agent.direct(q[:, :q.shape[1] - cards], env.classes), cards=agent.rated(q[:, q.shape[1] - cards:]) if cards else None, h=h)
    s.work = s.work + c * s.alive
    return o


def price(agent, env, budget, s, o, mem=None):
    """[B, actions] what every action would cost now, thinking about its outcome included, and what must be left for the smallest valid deployment."""
    n, th = s.n.float(), agent.flops(s.n) / M
    more = (2 * s.n).clamp(max=env.most)
    fl = s.flops.sum(1)
    p = torch.zeros(len(n), len(A), device=n.device)
    p[:, A["think"]] = th
    p[:, A["observe"]] = agent.flops(more) / M
    solved = budget.how == "solve"
    p[:, A["probe"]] = (SO.cost(s.flops, s.n[:, None], budget.starts).sum(1) / M if solved else 3 * fl * n * budget.trial / M) + th
    p[:, A["revise"]] = agent.writer.flops() / M + th
    p[:, A["retrieve"]] = th + (0 if mem is None else mem.flops(agent, s.n) / M)
    if solved:                                                                               # all hypotheses are deployed together
        return p, SO.cost(s.flops, more[:, None], budget.starts).sum(1) / M
    k = o.belief.argmax(1)
    return p, 3 * s.flops.gather(1, k[:, None])[:, 0] * more * 16 / M


def write(agent, env, s, o, name, iv, where=None):
    """New graphs and rules for all hypotheses of the problems ``where``: each continues, changes, replaces or recombines what is there."""
    K, dev = agent.K, env.dev
    w = torch.arange(env.B, device=dev) if where is None else where
    kk = (w[:, None] * K + torch.arange(K, device=dev)[None]).flatten()
    asked = (o.h[w], s.Z[w], KE.sub(s.key[w], K), name, None if s.graphs is None else s.graphs.pick(kk), s.tried[w].flatten(0, 1))      # kept for lessons: the same question can be answered with other graphs
    with _amp(s), torch.set_grad_enabled(torch.is_grad_enabled() and not iv.taught):
        a = agent.writer(*asked)
        made, rule = agent.writer.weights(a)
    g = a["graphs"] if iv.graphs is None else iv.graphs(w, s, a["graphs"])
    r = {k: v.detach() for k, v in rule.items()} if iv.rules is None else iv.rules(w, s, {k: v.detach() for k, v in rule.items()})
    plan = G.Plan(g, torch.arange(len(w), device=dev).repeat_interleave(K), len(w), check=False)
    if iv.made is not None:
        made = {k: v.detach() * 0 for k, v in made.items()} if iv.made == "none" else iv.made(w, s, {k: v.detach() for k, v in made.items()})
    if s.how == "solve":
        d = {k: v.detach() for k, v in made.items()}
        s.made = d if s.graphs is None else {k: v.index_copy(0, kk, d[k]) for k, v in s.made.items()}
    if s.graphs is None:
        s.graphs, s.rule = g, r
    else:
        s.graphs = G.Graphs(**{f: getattr(s.graphs, f).index_copy(0, kk, getattr(g, f)) for f in G.Graphs.F})
        s.rule = {k: v.index_copy(0, kk, r[k]) for k, v in s.rule.items()}
    s.flops = s.flops.index_copy(0, w, plan.flops.view(-1, K))
    if getattr(s, "at", None) is not None:
        s.at = s.at.index_fill(0, w, -1)
    par = a["parent"].view(-1, K) % K if "parent" in a else None
    old = s.tried[w].gather(1, par[..., None].expand(-1, -1, WS.TRIED)) * a["keep"].view(-1, K, 1)      # what is known about a graph goes with it; of a new one nothing is known
    s.tried = s.tried.index_copy(0, w, old)
    with _amp(s):
        seen = agent.writer.back(agent.writer.encode(g)[1]).view(len(w), K, -1)
        h, c = agent.where["hypotheses"], agent.where["candidates"]
        d = torch.zeros_like(s.Z)
        d[w, h.start:h.stop] = seen.to(d.dtype)
        d[w, c.start:c.start + min(K, c.stop - c.start)] = seen[:, :c.stop - c.start].to(d.dtype)
        s.Z = s.Z + d
    s.work = s.work.index_add(0, w, torch.full((len(w),), agent.writer.flops() / M, device=dev))
    return dict(a, where=w, rule=rule, made=made, plan=plan, used=g, asked=asked)


def recall(agent, env, s, o, mem, iv, where=None):
    """Hypotheses out of the memory, with ordinary starts: those entries that are rated best (lowest expected loss) and were not taken in this episode yet. At first all K; later they replace the half of the
    hypotheses that has the least weight by its own trials and the investigator's belief."""
    K, dev = agent.K, env.dev
    if s.how != "solve":
        raise ValueError("remembered graphs are solved")
    w = torch.arange(env.B, device=dev) if where is None else where
    said = o.recall.detach().float()
    if iv.recall is not None:
        said = iv.recall(s, said)
    if s.graphs is None:
        place = torch.arange(K, device=dev).expand(len(w), K)
    else:
        known = s.tried[w][..., -1] > 0
        weight = torch.where(known, SO.blend(None, -s.tried[w][..., 0], s.n[w], o.belief[w].detach().float()), 0.0)        # what was never tried stays
        place = weight.topk(K // 2, largest=False).indices
    m = place.shape[1]
    j = said[w].masked_fill(s.had[w], math.inf).topk(m, largest=False).indices
    g = mem.pick(w, j)
    if s.graphs is None:
        s.graphs, s.rule = g, LE.rule(env.B * K, dev)
        s.made = {k: torch.zeros(env.B * K, *v, device=dev) for k, v in G.shapes(WS.C).items()}
    else:
        kk = (w[:, None] * K + place).flatten()
        s.graphs = G.Graphs(**{f: getattr(s.graphs, f).index_copy(0, kk, getattr(g, f)) for f in G.Graphs.F})
        s.rule = {k: v.index_copy(0, kk, LE.rule(len(kk), dev)[k]) for k, v in s.rule.items()}
        s.made = {k: v.index_fill(0, kk, 0.0) for k, v in s.made.items()}
    ww = w[:, None].expand(-1, m)
    s.had, s.at = s.had.index_put((ww, j), torch.ones_like(j, dtype=torch.bool)), s.at.index_put((ww, place), j)
    s.tried = s.tried.index_put((ww, place), torch.zeros((), device=dev, dtype=s.tried.dtype))
    s.flops = s.flops.index_put((ww, place), G.Plan(g, torch.arange(len(w), device=dev).repeat_interleave(m), len(w), check=False).flops.view(-1, m).to(s.flops.dtype))
    with _amp(s):
        seen = agent.writer.back(agent.writer.encode(g)[1]).view(len(w), m, -1)
        h = torch.zeros_like(s.Z).index_put((ww, agent.where["hypotheses"].start + place), seen.to(s.Z.dtype))
        s.Z = s.Z + h
    s.work = s.work.index_add(0, w, mem.flops(agent, s.n[w]) / M)
    return SimpleNamespace(where=w, place=place, entry=j, said=said)


def trial(agent, env, budget, s, w, iv, r):
    """Trials of all hypotheses of the problems ``w`` on two thirds of the bought rows; the rest is asked before and after. Fresh weights, thrown away at the end."""
    K, dev = agent.K, env.dev
    kk = (w[:, None] * K + torch.arange(K, device=dev)[None]).flatten()
    sub = env.pick(w)
    X, y, on = sub.rows(s.n[w])
    back = (KE.uniform(s.key[w], ("held back", r), X.shape[1]).masked_fill(~on, 2.0).argsort(1).argsort(1) < (s.n[w] // 3).clamp(min=2)[:, None]) & on
    prob = torch.arange(len(w), device=dev).repeat_interleave(K)
    rule = {k: v[kk] for k, v in s.rule.items()}
    if s.how == "solve":
        return solved_trial(s, sub, kk, prob, rule, X, y, on, r)
    c = LE.start(s.graphs.pick(kk), prob, len(w), sub.classes, KE.sub(s.key[w], K), rule, f"trial {r}", check=False)
    cv = c.learn(X, y, (on & ~back).float(), rule, budget.trial)
    lp = c.logp(X)
    t = y[prob]
    l = -lp.gather(2, t[..., None])[..., 0]
    b = back[prob].float()
    p = lp.exp() * sub.classes[prob][:, None]
    feed = torch.cat([l[..., None].clamp(max=7), (torch.nn.functional.one_hot(t, WS.C).float() - p), torch.ones_like(l)[..., None]], -1) * b[..., None]
    held = (l * b).sum(1) / b.sum(1)
    z = torch.nan_to_num(cv, nan=7.0).clamp(max=7)
    size = lambda v: torch.log1p(torch.nan_to_num(v, nan=1e3, posinf=1e3).clamp(max=1e6)) / 5
    tried = torch.stack([held.clamp(max=7), z[0], z[len(z) // 2], z[-1], (held - z[-1]).clamp(-3, 7), size(sum(v.flatten(1).square().sum(1) for v in c.v.values()).sqrt() * 100), size(sum(v.flatten(1).square().sum(1) for v in c.P.values()).sqrt()),
                         torch.log(c.plan.size) / 8, torch.log(c.plan.flops) / 10, torch.ones_like(held)], 1)
    n = X.shape[1]
    return feed.view(len(w), K, n, -1), tried.view(len(w), K, -1), c.work.view(-1, K).sum(1) / M, on


def solved_trial(s, sub, kk, prob, rule, X, y, on, r):
    """The same report from exact solves: every bought row was forecast by the others, none is held back."""
    K, B, dev = s.K, len(X), X.device
    f = SO.Fit(s.graphs.pick(kk), prob, X, y, on, sub.classes, KE.sub(s.key[kk[::K] // K], K), f"trial {r}", X[:, :0], {k: v[kk] for k, v in s.made.items()}, rule, s.starts)
    t, b = y[prob], on[prob].float()
    l = -f.own.gather(2, t[..., None])[..., 0]
    feed = torch.cat([l[..., None].clamp(max=7), (torch.nn.functional.one_hot(t, WS.C).float() - f.own.exp()) * sub.classes[prob][:, None], torch.ones_like(l)[..., None]], -1) * b[..., None]
    n, k = b.sum(1), sub.k[prob].float().log()
    held = -f.score
    var = ((l - held[:, None]) ** 2 * b).sum(1) / n
    share = SO.blend(None, f.score.view(B, K), n.view(B, K)[:, 0]).flatten()
    worst = (l * b).amax(1)
    tried = torch.stack([held.clamp(max=7), k, var.sqrt().clamp(max=7), worst.clamp(max=7), (held - k).clamp(-3, 7), share.clamp(min=-10) / 5, torch.log1p(n) / 5, torch.log(f.plan.size) / 8, torch.log(f.plan.flops) / 10, torch.ones_like(held)], 1)
    return feed.view(B, K, X.shape[1], -1), tried.view(B, K, -1), f.work.view(B, K).sum(1) / M, on


def _event(agent, s, w, act, said, seen, cost):
    """One entry of the history of the investigation: what was done, what had been expected, what came out."""
    e = torch.zeros(len(w), len(A) + 6, device=w.device)
    e[torch.arange(len(w)), act] = 1
    e[:, len(A):] = torch.stack([said[:, 0], said[:, 1], seen, seen - said[:, 0], torch.log1p(cost) / 10, s.n[w] / 128], 1)
    h = agent.where["history"]
    d = torch.zeros_like(s.Z)
    d[w, h.start + s.round % (h.stop - h.start)] = agent.event(e).to(d.dtype)
    s.Z = s.Z + d


def step(agent, env, budget, s, policy, iv, questions=None, cards=0, mem=None):
    """One round. Returns what was thought, foreseen, decided and observed."""
    o = think(agent, env, budget, s, iv, questions, cards)
    if mem is not None:                                                                      # the first of the cards are the memory
        o.recall, o.recall_sd, o.cards = o.cards[:, :mem.L, 0], o.cards[:, :mem.L, 1], o.cards[:, mem.L:] if cards > mem.L else None
    rec = SimpleNamespace(round=s.round, alive=s.alive, n=s.n, out=o, key=s.key)
    if s.graphs is None:                                                                     # the first graphs come before the first decision
        a = "retrieve" if mem is not None and getattr(policy, "begin", "write") == "retrieve" else "revise"
        if a == "retrieve":
            rec.recalled = recall(agent, env, s, o, mem, iv)
        else:
            rec.first = write(agent, env, s, o, f"r{s.round}", iv)
        rec.act = torch.full((env.B,), A[a], device=env.dev)
        rec.said, rec.seen, rec.work = None, None, s.work
        s.round += 1
        return rec
    p, reserve = price(agent, env, budget, s, o, mem)
    can = (s.work[:, None] + p + reserve[:, None] <= s.cap[:, None]) & (s.round < budget.rounds)
    can[:, A["observe"]] &= s.n < min(env.most, budget.labels)
    can[:, A["retrieve"]] &= mem is not None and s.how == "solve" and int(s.had.sum(1).max()) + s.K // 2 <= mem.L      # there is a memory, and something in it that was not tried
    can[:, 0] = True
    act = torch.where(s.alive, policy(s, o.act, can, s.round), 0)
    rec.open, rec.act, rec.logits = can, act, o.act
    # what is expected is on record before anything is paid
    k = o.belief.argmax(1)
    b = o.belief.exp()
    rec.said = torch.where((act == A["observe"])[:, None], o.rows, (o.trial[..., :2] * b[..., None]).sum(1))
    rec.seal = hashlib.sha256(torch.cat([rec.said, o.trial.flatten(1), act[:, None].float()], 1).detach().float().cpu().numpy().tobytes()).hexdigest()
    s.pickd = torch.where(s.alive, k, s.pickd)
    s.alive = s.alive & (act != 0)
    before = s.work
    rec.seen = torch.full((env.B,), torch.nan, device=env.dev)
    w = (s.alive & (act == A["observe"])).nonzero()[:, 0]
    if len(w):
        a, n = s.n, s.n.index_copy(0, w, (2 * s.n[w]).clamp(max=min(env.most, budget.labels)))
        X, y, on = env.rows(n)
        new = on & (torch.arange(on.shape[1], device=env.dev)[None] >= a[:, None])
        with _amp(s):
            with torch.no_grad():
                pad = lambda E: torch.nn.functional.pad(E, (0, 0, 0, X.shape[1] - E.shape[1]))
                q = agent.think(s.Z[w], s.E[w], env.rows(a)[2][w], _info(s, env, budget)[w], agent.rows(X[w]), iv.depth)[2]
                lp = agent.direct(q, env.classes[w])
            loss = torch.full(y.shape, torch.nan, device=env.dev)
            loss[w] = -lp.gather(2, y[w][..., None])[..., 0]
            E = agent.label(X, y, loss)
            s.E = torch.where(new[..., None], E, pad(s.E).to(E.dtype))
        s.n = n
        rec.seen[w] = (torch.nan_to_num(loss) * new).sum(1)[w] / new.sum(1)[w]
        s.work = s.work.index_add(0, w, agent.flops(a[w]) / M)
        rec.rows_loss = rec.seen
        _event(agent, s, w, A["observe"], rec.said[w].detach(), rec.seen[w], s.work[w] - before[w])
    w = (s.alive & (act == A["probe"])).nonzero()[:, 0]
    if len(w):
        with torch.no_grad():
            feed, tried, cost, on = trial(agent, env, budget, s, w, iv, s.round)
        rec.trial = SimpleNamespace(where=w, held=tried[..., 0], feed=feed, tried=tried)
        if iv.feedback == "none":
            feed, tried = feed * 0, tried * 0
        elif iv.feedback == "swapped":
            feed, tried = feed.roll(1, 0), tried.roll(1, 0)
        elif callable(iv.feedback):
            feed, tried = iv.feedback(s, w, feed, tried)
        rec.trial.shown = (feed, tried)
        listen(agent, env, s, w, feed, tried, on, cost, rec.said, before)
        rec.seen[w] = (rec.trial.held * b[w].detach()).sum(1)
    w = (s.alive & (act == A["revise"])).nonzero()[:, 0]
    if len(w):
        rec.first = write(agent, env, s, o, f"r{s.round}", iv, w)
    w = (s.alive & (act == A["retrieve"])).nonzero()[:, 0]
    if len(w):
        rec.recalled = recall(agent, env, s, o, mem, iv, w)
    rec.work = s.work
    s.round += 1
    return rec


def listen(agent, env, s, w, feed, tried, on, cost, said, before):
    """The state after the outcome of trials has been told. Separate, so that one frozen moment can be told different outcomes."""
    s.work = s.work.index_add(0, w, cost)
    s.tried = s.tried.index_copy(0, w, tried)
    with _amp(s):
        Z = agent.hear(s.Z[w], s.E[w][:, :feed.shape[2]], on, feed, tried)
        s.Z = s.Z.index_copy(0, w, Z.to(s.Z.dtype))
        _event(agent, s, w, A["probe"], said[w].detach(), tried[..., 0].mean(1), s.work[w] - before[w])


def export(agent, s):
    """The artifact: for every problem the graph it believes in most and its learning rule. No weight, no memory, no trial."""
    B, dev = len(s.n), s.n.device
    i = torch.arange(B, device=dev) * s.K + s.pickd
    return SimpleNamespace(graphs=s.graphs.pick(i), rule={k: v[i] for k, v in s.rule.items()}, n=s.n, work=s.work, left=(s.cap - s.work).clamp(min=0),
                           made=None if s.made is None else {k: v[i] for k, v in s.made.items()}, starts=s.starts)


def research_episode(investigator, public_env, budget, rng, intervention=None, *, policy, questions=None, state=None, candidates=None, memory=None, **scarce):
    """-> (artifact, trace, state). ``rng``: keys [B]. ``policy``: who chooses the actions; there is no default, nobody can switch the choice off by leaving it out. ``questions``: unlabelled rows for the
    direct answers that train the trunk; they are read by nothing that acts. ``state``: go on from there.
    ``candidates`` [B * m]: graphs about whose loss the investigator is asked at every stage; they read the state and nothing reads them. ``memory``: opens the action "retrieve"."""
    if isinstance(budget, LAB.Plan):                                                         # many rows, scarce trainings (lab.py): ``policy`` names the graphs that are trained next, ``memory``: the graphs everybody starts from;
        assert intervention is None and state is None and questions is None and candidates is None      # an experimenter's hand goes into the policy (``scouted``: tell)
        return LAB.episode(policy, public_env, budget, rng, memory, **scarce)
    assert not scarce, sorted(scarce)
    if isinstance(public_env, AS.Host):
        assert intervention is None and state is None and memory is None and questions is None and candidates is None
        from . import refine as RF
        if isinstance(policy, RF.Explore):
            return RF.run(investigator, public_env, policy, budget)
        if isinstance(policy, PB.Probe):
            return PB.run(investigator, public_env, policy, budget)
        if isinstance(policy, (CO.Search, CV.Alternatives)):
            return CO.run(investigator, public_env, policy, budget)
        return AS.run(investigator, public_env, policy, budget)
    if isinstance(public_env, SW.Host):
        assert intervention is None and state is None and memory is None
        return SW.run(investigator,public_env,policy,budget)
    if isinstance(public_env, PL.Study):
        assert state is None and questions is None and candidates is None
        return PL.run(investigator, public_env, policy, budget, memory, intervention)
    if isinstance(public_env, TB.Bench):                                                     # operations supplied as tables: ``policy`` is the rule of buying and stopping (tables.py)
        assert investigator is None and state is None and questions is None and candidates is None and memory is None
        return (BK if isinstance(public_env, BK.Bank) else TB).episode(policy, public_env, budget, rng, intervention)
    iv = intervention or Intervention()
    s = state or begin(investigator, public_env, budget, rng)
    if memory is not None and getattr(s, "had", None) is None:                               # which entries were taken in this episode, and which entry a hypothesis is (-1: written)
        s.had, s.at = torch.zeros(public_env.B, memory.L, dtype=torch.bool, device=public_env.dev), torch.full((public_env.B, investigator.K), -1, device=public_env.dev)
    if questions is not None:
        with _amp(s):
            questions = investigator.rows(questions)
    cards, both = 0, []
    if memory is not None:
        with _amp(s):
            both.append(memory.cards(investigator, public_env.B))
    if candidates is not None:
        with _amp(s):
            both.append(investigator.card(investigator.writer.encode(candidates)[1]).view(public_env.B, -1, investigator.d))
    if both:
        c = torch.cat(both, 1)
        cards, questions = c.shape[1], c if questions is None else torch.cat([questions, c.to(questions.dtype)], 1)
    trace = []
    while bool(s.alive.any()) and s.round <= budget.rounds + 1 and (iv.stop_at is None or s.round < iv.stop_at):
        trace.append(step(investigator, public_env, budget, s, policy, iv, questions, cards, memory))
    return (export(investigator, s) if s.graphs is not None and iv.stop_at is None else None), trace, s


def together(agent, s, belief):
    """The other artifact: all K graphs with their rules, answering as a mixture weighted by the investigator's ``belief`` [B, K] (log). Graphs of the same name count once in work only if they are one."""
    return SimpleNamespace(graphs=s.graphs, rule=s.rule, n=s.n, work=s.work, left=(s.cap - s.work).clamp(min=0), belief=belief.detach().float(), made=s.made, starts=s.starts)


def deploy_together(art, env, budget, key, judge, seed="deployment"):
    """Fresh learners for all graphs of a mixture; the purse is divided among them by equal numbers of updates. -> loss [B] of the mixture, of the most believed one, work, updates"""
    B, K = art.belief.shape
    prob = torch.arange(B, device=env.dev).repeat_interleave(K)
    X, y, on = env.rows(art.n)
    plan = G.Plan(art.graphs, prob, B)
    if getattr(art, "made", None) is not None:
        f = SO.Fit(art.graphs, prob, X, y, on, env.classes, KE.sub(key, K), seed, judge.X, art.made, art.rule, art.starts, plan)
        a, sc = f.said.gather(2, judge.y[prob][..., None])[..., 0].view(B, K, -1), f.score.view(B, K)
        w = SO.blend(a, sc, art.n, art.belief)
        mix = lambda w: -torch.logsumexp(w[..., None] + a, 1).mean(1)
        return SimpleNamespace(loss=mix(w), one=-a[torch.arange(B), w.argmax(1)].mean(1), equal=mix(torch.full_like(w, -math.log(K))), scored=mix(SO.blend(a, sc, art.n)), each=-a.mean(2), work=art.work + f.work.view(B, K).sum(1) / M, updates=torch.zeros(B, device=env.dev))
    c = LE.start(art.graphs, prob, B, env.classes, KE.sub(key, K), art.rule, seed, plan=plan)
    each = 3 * plan.flops.view(B, K).sum(1) * art.n
    t = (art.left * M / each.clamp(min=1)).floor().clamp(1, budget.final)
    c.learn(X, y, on.float(), art.rule, int(t.max()), t.repeat_interleave(K))
    a = torch.nan_to_num(c.logp(judge.X).gather(2, judge.y[prob][..., None])[..., 0], nan=-9.0).clamp(min=-9).view(B, K, -1)
    return SimpleNamespace(loss=-torch.logsumexp(art.belief[..., None] + a, 1).mean(1), one=-a[torch.arange(B), art.belief.argmax(1)].mean(1), equal=-torch.logsumexp(a - math.log(K), 1).mean(1), work=art.work + c.work.view(B, K).sum(1) / M, updates=t)


def updates(art, plan, budget):
    """How many updates the rest of the budget pays for: [G]"""
    return (art.left * M / (3 * plan.flops * art.n).clamp(min=1)).floor().clamp(1, budget.final)


def deploy(art, env, budget, key, judge, prob=None, train=False, seed="deployment", **routes):
    """Outside the researcher: a fresh learner from the artifact alone, new random weights, new memories of the update rule; it learns from the rows that were bought and is judged on private ones.
    ``prob`` [G]: problem of every artifact when there are several for one problem. ``routes``: only for graphs with ordered table nodes (tables.deploy)."""
    from .compact import Council
    if isinstance(art, Council):
        assert not train and prob is None and not routes
        return art.deploy(env,judge)
    if isinstance(art, CO.Program):
        assert not train and prob is None and not routes
        return CO.deploy(art, env, judge)
    if isinstance(art, AS.Circuit):
        assert not train and prob is None
        return AS.deploy(art, env, judge, **routes)
    if isinstance(art, SW.Circuit):
        assert not routes and not train and prob is None
        return SW.deploy(art,env,judge)
    if isinstance(art, IM.Distribution):
        assert not routes and not train and prob is None
        return IM.deploy(art,env,judge)
    if isinstance(art, RT.Routed):
        assert not routes and not train and prob is None
        return RT.deploy(art,env,judge)
    if isinstance(art, PL.Program):
        assert not routes and not train and prob is None
        return PL.deploy(art, env, judge)
    if isinstance(art, (TB.Ordered, BK.Grafted)):
        return (TB if isinstance(art, TB.Ordered) else BK).deploy(art, env, judge, **routes)
    assert not routes, sorted(routes)
    prob = torch.arange(env.B, device=env.dev) if prob is None else prob
    X, y, on = env.rows(art.n if len(art.n) == env.B else torch.zeros(env.B, dtype=torch.long, device=env.dev).scatter_reduce(0, prob, art.n, "amax"))
    plan = G.Plan(art.graphs, prob, env.B)
    if getattr(art, "made", None) is not None:
        if train:
            raise ValueError("solved children are taught by teach.solved")
        f = SO.Fit(art.graphs, prob, X, y, on, env.classes, key, seed, judge.X, art.made, art.rule, art.starts, plan)
        return SimpleNamespace(loss=judge.loss(f.said, prob), work=art.work + f.work / M, updates=torch.zeros_like(art.work), child=f)
    c = LE.start(art.graphs, prob, env.B, env.classes, key, art.rule, seed, plan=plan)
    first = c.P.map(torch.clone) if train else None
    t = updates(art, plan, budget)
    c.learn(X, y, on.float(), art.rule, int(t.max()), t)
    r = SimpleNamespace(loss=judge.loss(c.logp(judge.X), prob), work=art.work + c.work / M, updates=t, child=c)
    if train:
        _, r.pull = plan.grad(c.P, judge.X, judge.y, torch.ones_like(judge.y, dtype=torch.float), env.classes)
        r.moved = G.Params({k: v - first[k] for k, v in c.P.items()})
    return r
