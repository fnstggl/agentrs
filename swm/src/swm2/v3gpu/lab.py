"""Research where trainings are what is scarce: many rows, children trained by minibatches, graphs invented from the outcomes of earlier ones.

    Notes    everything an episode has tried on every problem: graphs, held scores, whose child, operations. What is private (``loss``) is written by the host for later judgement and is read by no proposer.
    run      first graphs, then rounds of: a proposer names graphs from the notes, the host trains them on the rows that are not held back and writes down their held scores; every operation is charged
    deploy   fresh learners for the graphs with the best held scores, longer, on all rows; mixture by held scores; private judge

A proposer is a function (notes, round, key [B], m) -> (graphs [B * m], parent [B, m], cut [B, m], operations [B]). Evolution, chance, library, screening by cheap solves and the investigator differ in nothing else."""
from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import torch

from . import graph as G
from . import keyed as KE
from . import learn as LE
from . import solve as SO
from . import workspace as WS

M = 1e6
NEVER = -1e4                                                                                # held score of a graph that nobody could pay for
RULE = dict(lr=0.01, wd=0.5, cool=0.1)                                                       # grow.py, mb: known mechanisms

# ``share``: the reader may set aside a share of the answers as random and learns it, with that step relative to the others; 0: it has no such thing (LEDGER, 20:45 on 2026-12-28).
# How a graph learns, as small steps on ladders that a researcher may change with the graph or instead of it: step, decay, size of the starting weights, and the step of three kinds of tensors relative to it
LADDERS = dict(step=(0.003, 0.01, 0.03, 0.1), decay=(0.0, 0.02, 0.1, 0.5, 1.5), start=(0.5, 1.0, 2.0, 3.0), maps=(1 / 3, 1.0, 3.0), marks=(1 / 3, 1.0, 3.0), reader=(1 / 3, 1.0, 3.0), share=(0.0, 1.0, 3.0, 10.0))
PLAIN = (1, 3, 1, 1, 1, 1, 0)                                                                   # the ordinary rule above
KINDS = dict(maps=("W", "Wb", "F", "Fb"), marks=("P", "C"), reader=("O", "Ob"))


def ruled(genes):
    """genes [n, 7] -> the update rule of every tensor of n children. A reader with a share is an entry "E"; then all n must have one"""
    if genes.shape[1] < len(PLAIN):                                                          # rules from before a ladder was added
        genes = torch.cat([genes, plain(len(genes), genes.device)[:, genes.shape[1]:]], 1)
    at = {k: torch.tensor(v, device=genes.device)[genes[:, i]] for i, (k, v) in enumerate(LADDERS.items())}
    r = LE.rule(len(genes), genes.device, **{**RULE, "lr": at["step"], "wd": at["decay"], "scale": at["start"]})
    out = {}
    for kind, names in KINDS.items():
        for k in names:
            out[k] = r[k].clone()
            out[k][..., 0] = out[k][..., 0] * at[kind][:, None]
    out = {k: out[k] for k in r}
    if bool((genes[:, 6] > 0).any()):
        if not bool((genes[:, 6] > 0).all()):
            raise ValueError("graphs with and without a share are trained apart")
        out["E"] = LE.rule(len(genes), genes.device, lr=at["step"] * at["share"], wd=0.0, cool=RULE["cool"])["Ob"].clone()
    return out


def learning(text):
    """"2.0.1.1.0.1" -> the steps on the ladders"""
    return told_rule(json.dumps(dict(learn=[int(x) for x in text.split(".")])))


def plain(n, device):
    return torch.tensor(PLAIN, device=device).expand(n, -1)


def told_rule(text):
    """The rule written into the sentence of a graph; without one, the ordinary rule"""
    v = json.loads(text).get("learn")
    if v is None:
        return PLAIN
    v = list(v) + list(PLAIN[len(v):])                                                       # sentences from before a ladder was added
    if len(v) != len(PLAIN) or any(not 0 <= int(x) < len(l) for x, l in zip(v, LADDERS.values())):
        raise ValueError(f"no such rule: {v}")
    return tuple(int(x) for x in v)


@dataclasses.dataclass
class Plan:
    """How much a trial is: ``updates`` of ``batch`` rows. ``held``: share of the rows that score it. ``final``: updates of a deployed learner, ``top``: how many graphs are deployed together."""
    updates: int = 300
    batch: int = 128
    held: float = 0.25
    final: int = 1000
    top: int = 4
    chunk: int = 1536                                                                        # trainings side by side; changes nothing but memory and time
    whole: bool = False                                                                      # True: the purse also pays for the first graphs (they differ between researchers with different memories)
    learn: tuple = PLAIN                                                                     # how every graph learns unless a proposer says otherwise (LADDERS); written into the exported sentence
    purse: float = 200000.0                                                                  # millions of operations for proposals and trials; deployment is charged on top and is the same for all


class Notes:
    def __init__(self, env, n, key, plan, read=0):
        self.env, self.key, self.plan, self.B, self.n = env, key, plan, env.B, n
        self.X, self.y, _ = env.rows(torch.full((env.B,), n, device=env.dev))
        self.w = (KE.uniform(key, "held back", n).argsort(1).argsort(1) >= int(n * plan.held)).float() if getattr(env, "back", None) is None else 1 - env.back[:, :n].float()      # ``env.back``: rows that the problem itself holds back
        self.genes = None                                                                    # [graphs, 7] how each learns, once anybody has asked for more than the ordinary rule
        self.graphs, self.held, self.loss, self.parent, self.cut, self.born, self.spent = None, None, None, None, None, None, torch.zeros(env.B, device=env.dev)
        self.sizes = []
        k = int((1 - self.w).sum(1).max())
        self.back = (1 - self.w).argsort(dim=1, descending=True, stable=True)[:, :k]         # the held rows, and what the graphs answered on the first ``read`` of them: errors row by row, for a proposer that reads
        self.Xh, self.yh = (v.gather(1, self.back.view(self.B, k, *(1,) * (v.dim() - 2)).expand(-1, -1, *v.shape[2:])) for v in (self.X, self.y))
        self.read, self.said = read, None

    @property
    def N(self):
        return 0 if self.held is None else self.held.shape[1]

    def at(self, j):
        """Positions in ``graphs`` (kept block after block) of the notes j [B, m]"""
        out, off, base, b = torch.zeros_like(j), 0, 0, torch.arange(self.B, device=j.device)[:, None]
        for s in self.sizes:
            inside = (j >= off) & (j < off + s)
            out = torch.where(inside, base + b * s + j - off, out)
            off, base = off + s, base + self.B * s
        return out

    def pick(self, j):
        return self.graphs.pick(self.at(j).flatten())

    def add(self, g, parent, cut, held, loss, work, t, said=None, genes=None):
        m = len(g) // self.B
        if genes is not None or self.genes is not None:
            have = self.genes if self.genes is not None else plain(0 if self.graphs is None else len(self.graphs), held.device)
            self.genes = torch.cat([have, plain(len(g), held.device) if genes is None else genes])
        cat = lambda a, b: b if a is None else torch.cat([a, b], 1)
        self.graphs = g if self.graphs is None else G.Graphs.cat([self.graphs, g])
        self.held, self.loss, self.parent, self.cut = cat(self.held, held.view(self.B, m)), cat(self.loss, loss.view(self.B, m)), cat(self.parent, parent), cat(self.cut, cut)
        if said is not None:
            self.said = cat(self.said, said.view(self.B, m, *said.shape[1:]))
        self.born = cat(self.born, torch.full((self.B, m), t, device=held.device))
        self.spent = self.spent + work.view(self.B, m).sum(1) / M
        self.sizes.append(m)


def train(g, prob, X, y, w, classes, key, name, updates, batch, rule=None, chunk=1536, some=None, genes=None):
    """Children of the graphs g [N], or of the positions ``some``, with fresh weights -> batch after batch (positions, trained child). ``g``: equally many a problem, one problem after the other;
    a child's weights follow from its problem and its place there, not from the neighbours."""
    for i in (torch.arange(len(g), device=X.device) if some is None else some).split(chunk):
        r = LE.rule(len(i), X.device, **{**RULE, **(rule or {})}) if genes is None else ruled(genes[i])
        c = LE.start(g.pick(i), prob[i], len(X), classes, KE.mix(key[prob[i]] + KE.phase(name) + 7919 * (i % (len(g) // len(X)))), r, "lab")
        c.learn(X, y, w, r, updates, batch=batch, key=KE.mix(key + KE.phase(name)))
        yield i, c


def said_by(c, X, rows=512):
    """Answers of trained children, some rows at a time"""
    return torch.cat([c.logp(x) for x in X.split(rows, 1)], 1)


def attempt(notes, g, parent, cut, t, J=None, pays=None, genes=None):
    """The host trains the proposed graphs and writes down what came out. ``pays`` [B]: problems that still can; graphs of the others are not trained, cost nothing and never count."""
    B, m, p = notes.B, len(g) // notes.B, notes.plan
    prob = torch.arange(B, device=notes.X.device).repeat_interleave(m)
    if genes is None and tuple(p.learn) != PLAIN:
        genes = torch.tensor(p.learn, device=notes.X.device).expand(len(g), -1)
    held, loss, work = (torch.full((len(g),), v, device=notes.X.device) for v in (NEVER, -NEVER, 0.0))
    on = torch.arange(len(g), device=notes.X.device) if pays is None else torch.nonzero(pays[prob])[:, 0]
    said = torch.zeros(len(g), notes.read, notes.env.classes.shape[1], device=notes.X.device, dtype=torch.half) if notes.read else None
    for i, c in train(g, prob, notes.X, notes.y, notes.w, notes.env.classes, notes.key, f"trial {t}", p.updates, p.batch, chunk=p.chunk, some=on, genes=genes):
        a = said_by(c, notes.Xh)                                                                 # only the held rows are answered
        held[i] = a.gather(2, notes.yh[prob[i]][..., None])[..., 0].mean(1)
        if notes.read:
            said[i] = a[:, :notes.read].clamp(min=-20).half()
        work[i] = c.work
        if J is not None:
            loss[i] = -said_by(c, J.X).gather(2, J.y[prob[i]][..., None])[..., 0].mean(1)
    if genes is not None:                                                                    # some rules make a training run away: a very bad result, never a missing number
        held, loss = held.nan_to_num(-30.0, 30.0, -30.0), loss.nan_to_num(30.0, 30.0, -30.0)
    notes.add(g, parent, cut, held, loss, work, t, said, genes)
    return held.view(B, m)


def run(env, n, key, plan, first, propose, kids=48, rounds=99, J=None, notes=None, watch=None):
    """``first`` [B * m] graphs that everybody starts from. Every problem spends its own purse: one that cannot pay for its next round stops for good, the
    others go on. A proposer's own operations are charged when it has proposed, paid trials or not. -> Notes"""
    notes = notes or Notes(env, n, key, plan)
    none = lambda m: torch.full((env.B, m), -1, device=env.dev)
    if notes.N == 0:
        m = len(first) // env.B
        own = getattr(propose, "first", None)                                                # a proposer with a rule of its own has the first graphs learn by it too
        attempt(notes, first, none(m), none(m) * 0, 0, J, genes=None if own is None else torch.tensor(own, device=env.dev).expand(len(first), -1))
        notes.start = notes.spent.clone()
        notes.trained = torch.zeros_like(notes.spent)                                        # of what was spent since: trials alone, without the proposer's own operations
        if watch:
            watch(notes, 0)
    notes.pays = torch.ones(env.B, dtype=torch.bool, device=env.dev)
    for t in range(1, rounds + 1):
        private, notes.loss = notes.loss, None                                               # the judge's numbers are out of reach while anybody decides: who reads them, fails
        try:
            g, parent, cut, cost, *genes = propose(notes, t, KE.mix(key + KE.phase(("round", t))), kids)      # a fifth thing, if there is one: how each child learns
        finally:
            notes.loss = private
        price = G.Plan(g, torch.arange(env.B, device=env.dev).repeat_interleave(kids), env.B, check=False).flops.view(env.B, kids).sum(1) * (3 * plan.updates * plan.batch + int(n * plan.held)) / M      # training and answers to the held rows
        notes.pays = notes.pays & (notes.spent - notes.start * (not plan.whole) + cost + price <= plan.purse)
        if not bool(notes.pays.any()):
            break
        notes.spent = notes.spent + cost * notes.pays
        was = notes.spent
        attempt(notes, g, parent, cut, t, J, notes.pays, *genes)
        notes.trained = notes.trained + notes.spent - was
        if watch:
            watch(notes, t)
    return notes


# ---------------------------------------------------------------- proposers
def children(notes, key, m, best=12, power=2.0, name="child", edits=True):
    """Graphs of the ``best`` held scores, better ones more often, with one small change each (graph.py: mutate), or, without ``edits``, rewritten by chance from some node on. -> graphs, parent, place of the change"""
    k = KE.sub(key, m)
    top = notes.held.topk(min(best, notes.N), 1).indices
    pick = top.gather(1, (KE.uniform(k, (name, "parent")).view(notes.B, m) ** power * top.shape[1]).long().clamp(max=top.shape[1] - 1))
    if edits:
        mate = top.gather(1, (KE.uniform(k, (name, "mate")).view(notes.B, m) * top.shape[1]).long().clamp(max=top.shape[1] - 1))
        g, _, at = G.mutate(k, notes.pick(pick), notes.pick(mate), name)
        return g, pick, at.view(notes.B, m)
    cut = 1 + KE.integers(k, (name, "cut"), G.N - 1)
    return G.randomly(k, name=name, base=notes.pick(pick), cut=cut), pick, cut.view(notes.B, m)


def evolution(best=12, power=2.0, edits=True):
    def f(notes, t, key, m):
        g, p, c = children(notes, key, m, best, power, edits=edits)
        return g, p, c, torch.zeros(notes.B, device=key.device)
    return f


def averaged(notes, S):
    """Held scores of the ``S`` first graphs from all their trainings (``again``) -> mean [B, S], drawn towards the mean of all graphs like one more training, and how many trainings [B, S]"""
    r = torch.arange(notes.N, device=notes.held.device).expand(notes.B, -1)
    r = torch.where(notes.parent >= 0, notes.parent, r)
    ok = (notes.held > NEVER / 2).float()
    m = torch.zeros(notes.B, S, device=r.device).scatter_add_(1, r, ok)
    s = torch.zeros(notes.B, S, device=r.device).scatter_add_(1, r, notes.held.nan_to_num(0.0).clamp(min=-30.0) * ok)
    first = notes.held[:, :S].clamp(min=-30.0)
    return (s + first.median(1, keepdim=True).values) / (m + 1), m


def again(noise=0.05):
    """No new graph, ever: the whole purse goes into further trainings, with new weights, of the graphs that were there at first; each round those with the best mean score plus ``noise`` / sqrt(trainings)"""
    def f(notes, t, key, m):
        S = notes.sizes[0]
        a, c = averaged(notes, S)
        j = (a + noise / c.clamp(min=1).sqrt()).topk(min(m, S), 1).indices
        j = j.repeat(1, -(-m // j.shape[1]))[:, :m]
        return notes.pick(j), j, torch.zeros_like(j), torch.zeros(notes.B, device=key.device)
    return f


def coupled(graph=2 / 3, rule=0.5, best=12, power=2.0):
    """Evolution of graph and learning rule together: a child inherits both; its graph gets a small change with chance ``graph``, its rule one step on one ladder with chance ``rule``, never neither (then the rule moves, or, where
    rules are not to change, the graph). graph=1, rule=0 is ``evolution``, graph for graph."""
    def f(notes, t, key, m):
        g, p, c = children(notes, key, m, best, power)
        k = KE.sub(key, m)
        u, move = KE.uniform(k, ("coupled", "what"), 2), KE.uniform(k, ("coupled", "move"), 2)
        at = notes.at(p).flatten()
        have = plain(len(notes.graphs), key.device) if notes.genes is None else notes.genes
        genes, edit = have[at].clone(), u[:, 0] < graph
        turn = (u[:, 1] < rule) | (~edit & (rule > 0))
        edit = edit | ~turn
        top = torch.tensor([len(v) for v in LADDERS.values()][:6], device=key.device)        # whether there is a share is not changed by chance
        i = (move[:, :1] * len(top)).long().clamp(max=len(top) - 1)
        now = genes.gather(1, i)
        step = torch.where(move[:, 1:] < 0.5, -1, 1)
        step = torch.where((now + step < 0) | (now + step >= top[i]), -step, step)
        genes = torch.where(turn[:, None], genes.scatter(1, i, now + step), genes)
        old = notes.graphs.pick(at)
        g = G.Graphs(**{q: torch.where(edit.view(-1, *(1,) * (getattr(g, q).dim() - 1)), getattr(g, q), getattr(old, q)) for q in G.Graphs.F})
        return g, p, c, torch.zeros(notes.B, device=key.device), genes
    return f


def always(genes, propose):
    """One other rule for everything that is tried and deployed"""
    genes = tuple(genes) + PLAIN[len(genes):]                                                # rules from before a ladder was added
    def f(notes, t, key, m):
        return *propose(notes, t, key, m)[:4], torch.tensor(genes, device=key.device).expand(notes.B * m, -1)
    f.first = genes
    return f


def chance(notes, t, key, m):
    none = torch.full((notes.B, m), -1, device=key.device)
    return G.randomly(KE.sub(key, m), name="search"), none, none * 0, torch.zeros(notes.B, device=key.device)


def shelf(graphs):
    """The graphs of a library in their order, the same for every problem; then chance"""
    def f(notes, t, key, m):
        g, off = chance(notes, t, key, m)[0], (t - 1) * m
        none = torch.full((notes.B, m), -1, device=key.device)
        j = torch.arange(m, device=key.device) + off
        both = G.Graphs.cat([graphs, g])
        i = torch.where(j < len(graphs), j, len(graphs) + torch.arange(m, device=key.device))
        at = i[None] + torch.where(j < len(graphs), 0, 1)[None] * torch.arange(notes.B, device=key.device)[:, None] * m
        return both.pick(at.flatten()), none, none * 0, torch.zeros(notes.B, device=key.device)
    return f


def screened(times=8, rows=128, starts=4, best=12):
    """Evolution with a cheap look first: ``times`` as many children are solved on ``rows`` rows (random inner weights), the best leave-one-out scores are trained"""
    def f(notes, t, key, m):
        B, big = notes.B, times * m
        g, p, c = children(notes, key, big, best)
        prob = torch.arange(B, device=key.device).repeat_interleave(big)
        i = (notes.w > 0).float().argsort(dim=1, descending=True, stable=True)[:, :rows]
        at = torch.arange(B, device=key.device)[:, None]
        X, y = notes.X[at, i], notes.y[at, i]
        on, s, w = torch.ones_like(y, dtype=torch.bool), [], []
        for j in torch.arange(len(g), device=key.device).split(2048):
            f_ = SO.Fit(g.pick(j), prob[j], X, y, on, notes.env.classes, KE.mix(key[prob[j]] + 7919 * (j % big)), "screen", X[:, :0], E=starts)
            s.append(f_.score)
            w.append(f_.work)
        j = torch.cat(s).view(B, big).topk(m, 1).indices
        return g.pick((at * big + j).flatten()), p.gather(1, j), c.gather(1, j), torch.cat(w).view(B, big).sum(1) / M
    return f


def shown(notes, agent, n, most=160):
    """What the investigator is told: ``most`` of the trained graphs (the best by held rows and some of the others, parents of both not guaranteed) with their answers to the first n held rows. Private losses are not in it.
    -> input of ``study`` without the children, [B, N] place of every note in it (-1: not shown), [B, m] which notes they are"""
    B, N, dev = notes.B, notes.N, notes.X.device
    if getattr(notes, "whole", None) is None or notes.whole.shape[1] < N:                    # what a graph looks like is computed once
        a = 0 if getattr(notes, "whole", None) is None else notes.whole.shape[1]
        w = agent.writer.encode(notes.pick(torch.arange(a, N, device=dev).expand(B, -1)))[1].view(B, N - a, -1).float()
        fl = G.Plan(notes.pick(torch.arange(a, N, device=dev).expand(B, -1)), torch.arange(B, device=dev).repeat_interleave(N - a), B, check=False).flops.view(B, N - a)
        notes.whole, notes.flops = (w, fl) if a == 0 else (torch.cat([notes.whole, w], 1), torch.cat([notes.flops, fl], 1))
    real = notes.held > NEVER / 2
    m = min(most, N)
    keep = notes.held.masked_fill(~real, -1e9)
    lead = torch.zeros_like(keep).scatter(1, keep.topk(max(1, m * 4 // 5), 1).indices, 1.0)
    j = (lead * 2 + KE.uniform(notes.key, ("shown", N), N) - 10.0 * ~real).topk(m, 1).indices.sort(1).values
    on = real.gather(1, j)
    back = torch.full((B, N), -1, device=dev).scatter(1, j, torch.where(on, torch.arange(m, device=dev).expand(B, -1), -1))
    p = notes.parent.gather(1, j)
    return dict(X=notes.Xh[:, :n], y=notes.yh[:, :n], k=notes.env.k, notes=SimpleNamespace(whole=notes.whole.gather(1, j[..., None].expand(-1, -1, notes.whole.shape[2])), held=notes.held.gather(1, j), said=notes.said[torch.arange(B, device=dev)[:, None], j, :n],
                parent=torch.where(p >= 0, back.gather(1, p.clamp(min=0)), -1), flops=notes.flops.gather(1, j), on=on)), back, j


def scouted(agent, times=8, n=128, best=12, most=160, tell=None, own=False, rate=True, **hear):
    """The investigator names the children: ``times`` as many are written as can be paid for, it forecasts for every one how it will do against the present best, and the most promising are trained. The forecasts are written into
    ``notes.said_before`` before anything is trained. ``own``: its editor writes the children (workspace.py: propose) instead of chance; ``rate`` False: they are trained as they come, without a forecast.
    ``tell``(x) -> x: an experimenter's hand in what it is told. Its operations are charged."""
    @torch.no_grad()
    def f(notes, t, key, m):
        B, big = notes.B, (times if rate else 1) * m
        x, back, which = shown(notes, agent, n, most)
        g, p, c = children(notes, key, big, best) if not own else (None,) * 3
        x = tell(x) if tell else x
        T = x["notes"].held.shape[1] if hear.get("heard", True) else 0
        cost = 0.0
        if own:
            with torch.autocast("cuda", torch.bfloat16):
                Z, N = agent.study(x["X"], x["y"], x["k"], x["notes"], **hear)
            with torch.no_grad():
                w = WS.propose(agent, Z.float(), N.float(), notes.pick(which), x["notes"], key, big)
            g, p, c = w.graphs, which.gather(1, w.parent), w.cut
            notes.kl = getattr(notes, "kl", []) + [w.kl.mean(1).cpu()]
            cost += (agent.study_flops(n if hear.get("rows", True) else 0, T, 0) + big * agent.editor.flops()) / M
        if not rate:
            return g, p, c, torch.full((B,), float(cost), device=key.device)
        fl = G.Plan(g, torch.arange(B, device=key.device).repeat_interleave(big), B, check=False).flops.view(B, big)
        with torch.autocast("cuda", torch.bfloat16):
            kids = SimpleNamespace(whole=agent.writer.encode(g)[1].view(B, big, -1), parent=back.gather(1, p), cut=c, flops=fl)
            said = agent.study(x["X"], x["y"], x["k"], x["notes"], kids, **hear)
        j = (-said[..., 0]).topk(m, 1).indices
        if not hasattr(notes, "said_before"):
            notes.said_before = []
        notes.said_before.append((t, notes.N, said.gather(1, j[..., None].expand(-1, -1, 2)).cpu()))
        at = torch.arange(B, device=key.device)[:, None]
        cost += agent.study_flops(n if hear.get("rows", True) else 0, T, big) / M
        return g.pick((at * big + j).flatten()), p.gather(1, j), c.gather(1, j), torch.full((B,), float(cost), device=key.device)
    return f


def guided(decide, times=8, best=12):
    """Chance writes ``times`` as many children as are trained; ``decide``(notes, graphs, parent [B, M], place [B, M]) -> scores [B, M], operations [B]: who is trained (mirror.py)"""
    @torch.no_grad()
    def f(notes, t, key, m):
        g, p, c = children(notes, key, times * m, best)
        s, cost = decide(notes, g, p, c)
        j = s.topk(m, 1).indices
        at = torch.arange(notes.B, device=key.device)[:, None] * times * m
        return g.pick((at + j).flatten()), p.gather(1, j), c.gather(1, j), cost
    return f


# ---------------------------------------------------------------- the end
def export(notes, top=None, j=None):
    """The artifact of an episode: sentences of the language for the graphs with the best held scores (or for the notes ``j`` [B, k]), and what it cost. No weight, no score, no state."""
    k = j.shape[1] if j is not None else top or notes.plan.top
    j = notes.held.topk(k, 1).indices if j is None else j
    g = notes.pick(j)
    texts = [g.text(i) for i in range(len(g))]
    if notes.genes is not None:                                                              # how a graph learns is part of its sentence
        texts = [json.dumps({**json.loads(x), "learn": v}) for x, v in zip(texts, notes.genes[notes.at(j).flatten()].tolist())]
    return SimpleNamespace(texts=texts, top=k, B=notes.B, chosen=j, work=notes.spent.clone(), left=(notes.plan.purse - (notes.spent - notes.start * (not notes.plan.whole))).clamp(min=0))


def fresh(art, env, n, plan, key, J, name="deployment"):
    """Another process's work: reads the sentences, starts new learners, trains them on all rows and hands them to the private judge. -> loss of the first [B], of the mixture [B], operations [B]"""
    B, k, dev = art.B, art.top, env.dev
    g, prob = G.parse(art.texts).to(dev), torch.arange(B, device=dev).repeat_interleave(k)
    X, y, _ = env.rows(torch.full((B,), n, device=dev))
    a, work, out = [], [], []
    genes = torch.tensor([told_rule(x) for x in art.texts], device=dev) if any('"learn"' in x for x in art.texts) else None
    for i, c in train(g, prob, X, y, torch.ones_like(y, dtype=torch.float32), env.classes, key, name, plan.final, plan.batch, genes=genes):
        a.append(said_by(c, J.X).gather(2, J.y[prob[i]][..., None])[..., 0])
        work.append(c.work)
        out.append(c)
    a = torch.cat(a).view(B, k, -1)
    if genes is not None:
        a = a.nan_to_num(-30.0, 30.0, -30.0)
    return SimpleNamespace(one=-a[:, 0].mean(1), mix=-(torch.logsumexp(a, 1) - torch.log(torch.tensor(float(k)))).mean(1), each=-a.mean(2), chosen=art.chosen, work=torch.cat(work).view(B, k).sum(1) / M, learners=out)


def deploy(notes, J, top=None, name="deployment"):
    """``export`` and ``fresh`` in one call"""
    return fresh(export(notes, top), notes.env, notes.n, notes.plan, notes.key, J, name)


def episode(propose, env, plan, key, first, kids, n=None, read=0, rounds=99, J=None, top=None, watch=None):
    """What ``episode.research_episode`` runs under a ``Plan``. -> (artifact, trace, notes). One entry of the trace for every round: what was forecast before anything was trained (None: the proposer says nothing), what it cost to
    decide and to try, which graphs (``at``: their places in ``notes.graphs``), whose children, what came out, and all that was spent so far. ``J`` belongs to the host: it fills ``notes.loss``, which no proposer can read."""
    n, trace, was = n or env.most, [], [0.0, 0.0]
    notes = Notes(env, n, key, plan, read=read)

    def write(notes, t):
        m = notes.sizes[-1]
        said = [q for q in getattr(notes, "said_before", []) if q[0] == t]
        j = torch.arange(notes.N - m, notes.N, device=env.dev).expand(notes.B, -1)
        trace.append(dict(round=t, forecast=said[0][2] if said else None, first=notes.N - m, at=notes.at(j).cpu(), parent=notes.parent[:, -m:].cpu(), held=notes.held[:, -m:].cpu(), paid=notes.pays.cpu() if t else None,
                          tried=(notes.trained - was[1]).cpu() if t else notes.start.cpu(), decided=(notes.spent - notes.start - notes.trained - was[0]).cpu() if t else None, spent=notes.spent.cpu()))
        was[:] = [notes.spent - notes.start - notes.trained, notes.trained.clone()]
        if watch:
            watch(notes, t)
    run(env, n, key, plan, first, propose, kids, rounds, J, notes, write)
    return export(notes, top), trace, notes
