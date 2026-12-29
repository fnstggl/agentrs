"""WHEN is a node to be replaced? (R000053/F100, round 36) python gate.py NAME PRACTICE [groups=256 seed=91 train=768]      PRACTICE: record of banked.py whose locked rule is used
Five recipients a group share donor, readout, first rows, bank and lots: unchanged, two different replacements of the same node, an unrelated law, a replacement nobody asks about.
Six lots for everybody through episode.research_episode; the donor's nodes stay; the word inside the edits is the likeliest edit for EVERY arm. Only the class of the action differs: keep / edit / other law.
It is decided before the artifact is made (bank.Rule.decide). Deployed afresh from the recipient's true 32 rows.
  single      the likeliest single hypothesis (as until now)          pooled      the class with the largest weight of all its hypotheses
  keep, edit, raw    always the same                                  scores      the class whose own fit says the recipient's outside rows best, each without itself
  line        a linear rule on pooled weights and scores, fitted to the loss after deployment on practice groups (with biases, so it knows the frequencies)
  line, weights only      the same on the pooled weights alone
  gate        a recurrent network over the six lots: for keep, all edits, best edit, other law the forecast made BEFORE the purchase (its entropy) and the error after it; then weights and scores. Same loss, same groups
  blind       the same network fed only with what is known before the first answer
  crossed     the gate fed with the feedback of another recipient of the group, whose right class is another one; the word stays the own
Diagnosis only: class told; node told too; word told too; "half told": the class that is best on one half of the questions, judged on the other half.
soft          the three deployments mixed with the weights of an arm instead of its choice
Losses: all questions; groups are the units. Differences: positive = the first is better."""
import json
import math
import sys
import time

import numpy as np
import torch

from swm2.v3gpu import bank as BK, contract, episode as E, records as RD, solve as SO, tables as TB
from evidence import pair
import banked as B
import twins as TW

T, D, F, J, KINDS = B.T, B.D, B.F, 5, ("holds", "replaced A", "replaced B", "other law", "no value")
CLASS, HEARS = [0, 1, 1, 2, 1], [1, 3, 0, 2, 3]                                                # the right class by construction; whose feedback the crossed arm gets


class Shared:
    """What the recipients of a group have in common, kept once; asked for by recipient"""

    def __init__(self, G, key, n=5):
        self.v, self.n = torch.as_tensor(np.stack([G[i][key] for i in range(0, len(G), n)]), device="cuda"), n

    def __getitem__(self, i):
        return self.v[i // self.n]


COMMON = ("tables", "sharper", "donor_X", "donor_y", "lots")


def invent(seed, groups):
    G, key = [], 0
    a, b = np.meshgrid(B.grid, B.grid, indexing="ij")
    while len(G) < J * groups:
        r = np.random.default_rng([seed, 36, key])
        key += 1
        d, k = int(r.integers(6, D + 1)), int(r.integers(2, 5))
        X = r.normal(0, 1, (4096, D)).astype(np.float32)
        X[:, d:] = 0
        use, node, slots = r.choice(len(B.OPS), 4, replace=False), int(r.integers(2)), r.permutation(d)[:4]
        ops = [int(use[0]), int(use[1])]
        new = r.permutation([int(o) for o in use if o != ops[node]])[:2]
        tr = BK.units(torch.tensor(np.stack([B.OPS[o](a, b) for o in (*ops, *new)]))).numpy().astype(np.float32)
        c, side = int(r.choice([q for q in range(d) if q not in slots])), int(r.choice([-1, 1]))
        outside = side * X[:, c] > 0
        q = [BK.quantities(torch.tensor(tr)[None], torch.tensor(slots)[None], torch.tensor([[0, 2]]), torch.tensor([h]), torch.tensor(X)[None], torch.ones(1, len(X), dtype=torch.bool))[0].numpy() for h in (0, *(BK.named(4, node, t, 0, 0) for t in (2, 3)))]

        def law():
            W, o, p = r.normal(0, 1.2, (12, 2)), r.normal(0, 1, 12), r.uniform(0, 6.3, 12)
            s = [np.sin(v @ W.T + p) @ o for v in q]
            cuts = np.quantile(s[0], np.arange(1, k) / k)
            return [np.searchsorted(cuts, v) for v in s]
        (f, ga, gb), (h, _, _) = law(), law()
        inn, out = np.nonzero(~outside[1024:])[0] + 1024, np.nonzero(outside[1024:])[0] + 1024
        if min((x[out] != y[out]).mean() for x, y in ((f, ga), (f, gb), (ga, gb), (f, h))) < .15 or np.bincount(f[:1024], minlength=k).min() < 1024 / k / 3 or len(np.unique(f[inn[:F]])) < 2:
            continue
        flip = int(r.integers(2))
        lots, mixed, only = np.stack([inn[F:F + 24], out[:24]][::-1 if flip else 1]), np.concatenate([inn[200:328], out[200:328]]), inn[200:456]
        t0, t1, what = TW.shelves(r, use)
        for j, g in enumerate((f, ga, gb, h, ga)):
            y, ask = np.where(outside, g, f), only if j == 4 else mixed
            G.append(dict(first=X[inn[:F]], first_y=f[inn[:F]], lots=X[lots], asked=X[ask], donor_X=X[:1024], donor_y=f[:1024], k=k, slots=slots, tables=t0, sharper=t1, replies=y[lots], y=y[ask], what=what, node=node,
                          new=int(new[1 if j == 2 else 0]) if CLASS[j] == 1 else -1))
    t = lambda q: torch.as_tensor(np.stack([g[q] for g in G]), device="cuda")
    return {q: Shared(G, q, J) if q in COMMON else t(q) for q in G[0] if q not in ("replies", "y")}, np.stack([g["replies"] for g in G]), t("y")


def batches(R):
    return [torch.arange(a, min(a + 6 * J, len(R)), device="cuda") for a in range(0, len(R), 6 * J)]


def scores(b, art):
    """Mean score of the recipient's outside rows, each row forecast by the fit without it, as ``bank.deploy`` would fit (without the donor's rows) -> [B]"""
    X, y, on = b.bought()
    o, none = b.outside(X), art.change > 8 * art.tables.shape[1]
    K, out = BK.quantities(art.tables, art.slots, art.nodes, art.change, X, o), []
    for i in torch.arange(len(K), device=K.device).split(8):
        a = SO.solve(X[i] if bool(none[i].all()) else K[i], X[i, :1] if bool(none[i].all()) else K[i, :1], y[i], on[i], b.classes[i])[0]
        l = a.gather(2, y[i][..., None])[..., 0] * (on[i] & o[i])
        out.append(l.sum(1) / (on[i] & o[i]).sum(1).clamp(min=1))
    return torch.cat(out)


def evidence(b, tr, s):
    """What an arm may look at: [B, 6 lots, 14] per lot; [B, 8] at the end (pooled weights, scores, share of the best edit, classes); [B, 7] what was known before the first answer"""
    k = torch.log(b.k.float())
    H = lambda p: -(p.exp() * p.clamp(min=-30)).sum(-1).mean(-1)                             # [B, 4]
    mass = lambda w: torch.stack([w[:, 0], torch.logsumexp(w[:, 1:-1], 1), w[:, -1]], 1).clamp(min=-12)
    lots = []
    for t in tr:
        miss = -t.four.gather(3, t.replies.clamp(min=0)[:, None, :, None].expand(-1, 4, -1, 1))[..., 0].clamp(min=-7).mean(2)
        lots.append(torch.cat([H(t.four) / k[:, None], miss / k[:, None], mass(t.belief) / 4, t.tells[:, None] * 4, t.seen[:, None] / k[:, None], k[:, None]], 1))
    w, act = torch.log_softmax(s.belief, 1), BK.actions(s)
    own = torch.stack([scores(b, BK.Grafted(b.tables, b.slots, s.nodes, act[:, j])) for j in range(3)], 1)
    end = torch.cat([mass(w), own, (w[:, 1:-1].amax(1) - torch.logsumexp(w[:, 1:-1], 1))[:, None], k[:, None]], 1)
    now = torch.cat([H(tr[0].four)[:, [0, 1, 3]] / k[:, None], tr[0].tells[:, None] * 4, k[:, None], (tr[0].four.exp()[:, 0] - tr[0].four.exp()[:, 1]).abs().sum(2).mean(1)[:, None], (tr[0].four.exp()[:, 0] - tr[0].four.exp()[:, 3]).abs().sum(2).mean(1)[:, None]], 1)
    return torch.stack(lots, 1), end, now


@torch.no_grad()
def played(g, R, y, rule, told):
    """Every recipient once: evidence, the three deployments (and those that need the key when ``told``)"""
    out, put = {}, lambda n, v: out.setdefault(n, []).append(v.float().cpu())
    for i in batches(R):
        b = B.bench(g, R, i)
        nodes = BK.donors(B.bench(g, R, i[::J])).repeat_interleave(J, 0)                      # the group shares the donor
        art, tr, s = BK.episode(rule, b, nodes=nodes)
        act, r = BK.actions(s), torch.arange(len(i), device="cuda")
        lots, end, now = evidence(b, tr, s)
        put("lots", lots), put("end", end), put("now", now), put("single", torch.where(art.change == 0, 0, torch.where(art.change > 8 * T, 2, 1)))
        each = lambda b_, h: E.deploy(BK.Grafted(b_.tables, b_.slots, nodes, h), b_, None, None, None, donor=False)
        three = torch.stack([each(b, act[:, j]) for j in range(3)], 1)
        put("answers", three)
        if told:
            node, C = g["node"][i], torch.tensor(CLASS, device="cuda")[i % J]
            v = s.belief[:, 1:-1].view(-1, 2, 4 * T)[r, node]                                  # edits of the right node
            right = (g["what"][i] == g["new"][i][:, None]).repeat_interleave(4, 1)
            m = 1 + node * 4 * T + v.argmax(1)
            w = 1 + node * 4 * T + v.masked_fill(~right, -torch.inf).argmax(1)
            for n, e in (("node told", m), ("word told", w)):
                put(n, each(b, torch.where(C == 1, e, act.gather(1, C[:, None])[:, 0])))
            z = B.bench(g, R, i, tables="sharper")
            z.sold = b.sold.clone()
            put("answers, sharper", torch.stack([each(z, act[:, j]) for j in range(3)], 1))
            edit = act[:, 1] - 1
            put("found", torch.stack([edit // (4 * T) == node, (edit // (4 * T) == node) & right[r, edit % (4 * T)]], 1))
    return {k: torch.cat(v) for k, v in out.items()}


class Gate(torch.nn.Module):
    def __init__(self, lots, end, now, blind, h=48):
        super().__init__()
        self.blind = blind
        for n, x in (("lots", lots.flatten(0, 1)), ("end", end), ("now", now)):
            self.register_buffer(n + "_m", x.mean(0)), self.register_buffer(n + "_s", x.std(0) + 1e-3)
        self.into, self.gru, self.out = torch.nn.Linear(lots.shape[-1], h), torch.nn.GRU(h, h, batch_first=True), torch.nn.Sequential(torch.nn.Linear(h + end.shape[-1] + now.shape[-1], h), torch.nn.GELU(), torch.nn.Linear(h, 3))

    def forward(self, lots, end, now):
        z = lambda n, x: ((x - getattr(self, n + "_m")) / getattr(self, n + "_s")).clamp(-5, 5)
        a, e = z("lots", lots), z("end", end)
        if self.blind:
            a, e = a * 0, e * 0
        return self.out(torch.cat([self.gru(torch.nn.functional.gelu(self.into(a)))[0][:, -1], e, z("now", now)], 1))


def gates(P, L, blind, seeds=4):
    """Four starts, stopped by the loss of the last quarter of the practice groups -> logits (mean of the four), record"""
    x, l, nets, note = [P[n].cuda() for n in ("lots", "end", "now")], L.cuda(), [], []
    hold = torch.arange(len(l), device="cuda") >= len(l) // J * 3 // 4 * J
    for q in range(seeds):
        torch.manual_seed(q)
        net = Gate(*x, blind).cuda()
        o, best = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=.05), (math.inf, None)
        for step in range(1200):
            i = torch.randint(int((~hold).sum()), (512,), device="cuda")
            (torch.softmax(net(*(v[i] for v in x)), 1) * l[i]).sum(1).mean().backward()
            o.step()
            o.zero_grad()
            if step % 25 == 0:
                with torch.no_grad():
                    v = float((torch.softmax(net(*(v[hold] for v in x)), 1) * l[hold]).sum(1).mean())
                if v < best[0]:
                    best = v, {k: t.detach().clone() for k, t in net.state_dict().items()}, step
        net.load_state_dict(best[1])
        nets.append(net.eval()), note.append([round(best[0], 4), best[2]])
    return lambda P: torch.stack([torch.log_softmax(n(*(P[k].cuda() for k in ("lots", "end", "now"))), 1) for n in nets]).mean(0).detach().cpu(), note


def line(P, L, use):
    """Softmax of a linear map of ``use`` columns of "end", fitted to the expected loss after deployment on the first three quarters"""
    x, l, n = P["end"][:, use].cuda(), L.cuda(), len(L) // J * 3 // 4 * J
    m, s = x.mean(0), x.std(0) + 1e-3
    best = None
    for wd in (1e-4, 1e-3, 1e-2):
        W = torch.zeros(3, len(use) + 1, device="cuda", requires_grad=True)
        o = torch.optim.LBFGS([W], max_iter=200, line_search_fn="strong_wolfe")
        q = lambda W, x: torch.cat([(x - m) / s, torch.ones_like(x[:, :1])], 1) @ W.T

        def f():
            o.zero_grad()
            v = (torch.softmax(q(W, x[:n]), 1) * l[:n]).sum(1).mean() + wd * W[:, :-1].square().sum()
            v.backward()
            return v
        o.step(f)
        v = float((torch.softmax(q(W.detach(), x[n:]), 1) * l[n:]).sum(1).mean())
        if best is None or v < best[0]:
            best = v, W.detach(), wd
    return lambda P: torch.log_softmax(torch.cat([(P["end"][:, use].cuda() - m) / s, torch.ones(len(P["end"]), 1, device="cuda")], 1) @ best[1].T, 1).cpu()


def lost(logp, y):
    return -logp.clamp(min=math.log(1e-4)).gather(-1, y.cpu().view(len(y), *(1,) * (logp.dim() - 3), -1, 1).expand(*logp.shape[:-1], 1))[..., 0]


if __name__ == "__main__":
    contract.check()
    name, practice, kw, t0 = sys.argv[1], sys.argv[2], dict(x.split("=", 1) for x in sys.argv[3:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 5))), "GB", flush=True)
    n, seed, m = int(kw.get("groups", 256)), int(kw.get("seed", 91)), int(kw.get("train", 768))
    k = RD.facts(f"v3_banked_{practice}")["locked"]
    rule = BK.Rule(1., 6, k["prior"], True, False, k["keep"], k["gain"], k["trust"])
    g, R, y = invent(seed + 1000, m)
    P = played(g, R, y, rule, False)
    L = lost(P["answers"], y).mean(2)                                                         # [recipients, 3]
    print("practice", len(L), "recipients", round(time.time() - t0), "s", flush=True)
    how, note = {}, {}
    how["gate"], note["gate"] = gates(P, L, False)
    how["blind"], note["blind"] = gates(P, L, True)
    how["line"], how["line, weights only"] = line(P, L, [0, 1, 2, 3, 4, 5]), line(P, L, [0, 1, 2])
    how["pooled"], how["scores"] = lambda P: P["end"][:, :3], lambda P: P["end"][:, 3:6] * 32
    for j, w in enumerate(("keep", "edit", "raw")):
        how[w] = lambda P, j=j: torch.nn.functional.one_hot(torch.full((len(P["end"]),), j), 3).float() * 50
    how["single"] = lambda P: torch.nn.functional.one_hot(P["single"].long(), 3).float() * 50
    hold = len(L) // J * 3 // 4 * J
    held = {w: round(float(L[hold:].gather(1, f({q: v[hold:] for q, v in P.items()}).argmax(1)[:, None]).mean()), 4) for w, f in how.items()}
    cheap = min((w for w in how if w not in ("gate", "blind")), key=lambda w: held[w])
    print("held practice groups", json.dumps(held), "strongest cheap rule:", cheap, note, round(time.time() - t0), "s", flush=True)

    g, R, y = invent(seed, n)
    P = played(g, R, y, rule, True)
    A3, S3 = lost(P["answers"], y), lost(P["answers, sharper"], y)                             # [recipients, 3, questions]
    pick, kind = (lambda A, a: A[torch.arange(len(A)), a]), torch.arange(len(y)) % J
    hears = torch.arange(len(y)) // J * J + torch.tensor(HEARS)[kind]
    choice = {w: f(P).argmax(1) for w, f in how.items()}
    choice["crossed"], choice["class told"] = choice["gate"][hears], torch.tensor(CLASS)[kind]
    A = {w: pick(A3, a) for w, a in choice.items()}
    A["node told"], A["word told"] = lost(P["node told"], y), lost(P["word told"], y)
    half = torch.arange(A3.shape[2]) % 2 == 0
    A["half told"] = torch.where(half, pick(A3, A3[..., ~half].mean(2).argmin(1)), pick(A3, A3[..., half].mean(2).argmin(1)))
    for w in ("single", "pooled", cheap, "gate"):
        A[w + ", sharper"] = pick(S3, choice[w])
    for w in ("pooled", "line", "line, weights only", "gate", "scores"):
        A["soft " + w] = lost(torch.logsumexp(P["answers"] + torch.log_softmax(how[w](P), 1)[:, :, None, None], 1), y)
    # the live path once more, the gate inside: the same choices and the same answers
    ok = []
    for i in batches(R)[:8]:
        def decide(b, tr, s):
            lots, end, now = evidence(b, tr, s)
            return BK.actions(s).gather(1, how["gate"](dict(lots=lots, end=end, now=now)).argmax(1).cuda()[:, None])[:, 0]
        b = B.bench(g, R, i)
        rule.decide = decide
        art, _, s = E.research_episode(None, b, None, None, None, policy=rule)
        rule.decide = None
        same = (art.change == BK.actions(s).gather(1, choice["gate"].cuda()[i][:, None])[:, 0]).float().mean()
        a = lost(E.deploy(art, b, None, None, None, donor=False).cpu(), y[i])
        ok.append([float(same), float((a - A["gate"][i.cpu()]).abs().max()), bool(torch.equal(a, lost(E.deploy(art.swapped(art.change * 0).swapped(art.change), b, None, None, None, donor=False).cpu(), y[i])))])
    live = dict(same_choice=min(o[0] for o in ok), largest_difference=round(max(o[1] for o in ok), 6), restored=all(o[2] for o in ok))
    print("live path", live, flush=True)
    M = {w: v.mean(1) for w, v in A.items()}
    by = lambda w, j=None: M[w].view(-1, J).mean(1) if j is None else M[w].view(-1, J)[:, j]
    table = {w: [round(float(by(w).mean()), 4)] + [round(float(by(w, j).mean()), 4) for j in range(J)] for w in A}
    share = {w: [[round(float((a[kind == j] == c).float().mean()), 3) for c in range(3)] for j in range(J)] for w, a in choice.items() if w not in ("keep", "edit", "raw")}
    print(f"{'loss':28s}", ["all", *KINDS], flush=True)
    for w, v in table.items():
        print(f"    {w:28s}", v, flush=True)
    for w, v in share.items():
        print(f"    keep/edit/raw by {w:22s}", v, flush=True)
    print("    likeliest edit: right node, right word", [round(float(x), 3) for x in P["found"][(kind == 1) | (kind == 2)].mean(0)], flush=True)
    todo = [("class told", "single"), ("class told", "pooled"), ("class told", cheap), ("node told", "class told"), ("word told", "node told"), ("half told", cheap), ("pooled", "single"), (cheap, "pooled"), ("gate", "single"), ("gate", "pooled"), ("gate", cheap), ("gate", "blind"), ("gate", "crossed"),
            ("half told", "gate"), ("single, sharper", "single"), (f"{cheap}, sharper", cheap), ("gate, sharper", "gate"), ("soft pooled", "pooled"), ("soft line", "line"), ("soft gate", "gate"), ("soft gate", "soft line"), ("soft gate", "soft pooled")]
    res = {f"{a} over {b}": dict(all=pair(by(b), by(a)), unchanged=pair(by(b, 0), by(a, 0))) for a, b in todo if a != b}
    for w, v in res.items():
        print("      ", f"{w:44s}", v, flush=True)
    c = lambda w: w not in res or res[w]["all"][1] > 0
    verdict = dict(room_told=c(f"class told over {cheap}"), room_half_told=c(f"half told over {cheap}"), gate=c(f"gate over {cheap}") and c("gate over pooled") and c("gate over blind") and c("gate over crossed"), pooling=c("pooled over single"), sharper=c(f"{cheap}, sharper over {cheap}"))
    print(cheap, verdict, round(time.time() - t0), "s", flush=True)
    RD.save(f"v3_gate_{name}", dict(practice=practice, groups=n, seed=seed, train=m, rule=k, held=held, cheap=cheap, starts=note, loss=table, shares=share, results=res, live=live, verdict=verdict, seconds=round(time.time() - t0), complete=True))
    torch.save({w: v for w, v in M.items()} | {"found": P["found"]}, f"{RD.RUNS}/v3_gate_{name}_losses.pt")
