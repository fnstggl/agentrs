"""The trained core beside the enumerator on the nameless bank (R000052/F99: "run the learned investigator alongside the enumerator"). python bankcore.py NAME ADVISED TWIN PRACTICE [groups=128 seed=82 fit=64]
ADVISED: a core that learned to read the forecasts, errors and answers of three advisers (round 30), here unchanged, without any practice on banks; TWIN: the same practice without advisers; PRACTICE: record of banked.py (locked rule).
Six telling lots through episode.research_episode; then the core reads the recipient's 32 rows and, as its three advisers,
  the mixture of the six likeliest hypotheses / the choice / all columns without operations,
for every labelled row the forecast made without that row, for every question the answer. The ten columns stand on five places of two numbers, a form its practice contained.
What it has to beat: the strongest ordinary combination of the four answers (twin core, mixture, choice, no operations): one weight, fixed factors or factors that move with the scores, fitted on ``fit`` groups of seed + 1000 (advice.py).
Decision (all questions, the four kinds together, groups as units): credit for the core only if it is ahead of that combination AND of the mixture, lower bounds above zero, AND worse with the advisers of another recipient."""
import json
import math
import sys
import time

import torch

from swm2.v3gpu import bank as BK, contract, records as RD, solve as SO, tables as TB
from evidence import pair
import advice as AD
import advised as AV
import banked as B


def grid(X):
    """[B, n, 10] -> [B, n, 8 places, 4 numbers]: five places of two numbers"""
    out = X.new_zeros(*X.shape[:2], 8, 4)
    out[..., :5, :2] = X.view(*X.shape[:2], 5, 2)
    return out


def both(K, Q, y, on, classes, own, chunk):
    """-> forecasts of the first ``own`` rows, each made without itself; answers"""
    r = [SO.solve(K[i], Q[i], y[i], on[i], classes[i])[:2] for i in torch.arange(len(K), device=K.device).split(chunk)]
    return torch.cat([a[:, :own] for a, _ in r]), torch.cat([b for _, b in r])


@torch.no_grad()
def advisers(b, art, s, most=6):
    """-> forecasts of the recipient's rows [B, n, 3, C], answers [B, q, 3, C], scores [B, 3], rows, labels, present"""
    X, y, on = b.bought()
    n, o, far = X.shape[1], b.outside(X), b.outside(b.asked)
    raw = both(X, b.asked, y, on, b.classes, n, 64)
    w, h = torch.log_softmax(s.belief, 1).topk(most, 1)
    w, L, A = torch.log_softmax(w, 1), [], []
    for j in range(most):
        c, none = h[:, j], h[:, j] > 8 * b.T
        q = lambda X_, o_: BK.quantities(b.tables, b.slots, art.nodes, c, X_, o_)
        K = torch.cat([q(X, o), q(b.donor_X, torch.zeros_like(b.donor_y, dtype=torch.bool))], 1)
        l, a = both(K, q(b.asked, far), torch.cat([y, b.donor_y], 1), torch.cat([on & ~(none[:, None] & o), torch.ones_like(b.donor_y, dtype=torch.bool)], 1), b.classes, n, 8)
        L.append(torch.where((none[:, None] & o)[..., None], raw[0], l)), A.append(torch.where((none[:, None] & far)[..., None], raw[1], a))
    mix = lambda v: torch.logsumexp(torch.stack(v, 1) + w[:, :, None, None], 1)
    rows, said = torch.stack([mix(L), L[0], raw[0]], 2), torch.stack([mix(A), A[0], raw[1]], 2)
    t = rows.gather(3, y[:, :, None, None].expand(-1, -1, 3, 1))[..., 0]
    return rows, said, (t * on[..., None]).sum(1) / on.sum(1)[:, None], X, y, on


class Read:
    """What advised.read needs of an environment, and its tools"""

    def __init__(self, b, got):
        self.rows_, self.said, self.score, X, self.y, self.on = got
        self.X, self.B, self.dev, self.k, self.classes = grid(X), b.B, b.dev, b.k, b.classes

    def rows(self, n):
        return self.X, self.y, self.on

    def __call__(self, X, y, on, classes, key, Q):
        k = torch.log(self.k.float())[:, None, None, None]
        see = lambda a: torch.where(classes[:, None, None], (a.clamp(min=-7) + k) / 2, 0.0)
        lost = -self.rows_.gather(3, y[:, :, None, None].expand(-1, -1, 3, 1))[..., 0].clamp(max=7) / 2
        score = self.score + torch.log(self.k.float())[:, None]
        con = lambda m: score[:, None].expand(-1, m, -1)
        return (torch.cat([see(self.rows_).flatten(2), lost, con(X.shape[1])], 2) * on[..., None], torch.cat([see(self.said).flatten(2), torch.zeros(self.B, Q.shape[1], 3, device=self.dev), con(Q.shape[1])], 2), self.said)


@torch.no_grad()
def play(seed, groups, rule, cores):
    g, R, C, y, kind = B.invent(seed, groups)
    fixed = BK.Rule(1., 6, rule["prior"], True, False, rule["keep"], rule["gain"], rule["trust"])
    out = {}
    for i in B.groups_of(R):
        b = B.bench(g, R, i)
        art, _, s = B.go(b, fixed)
        e = Read(b, advisers(b, art, s))
        put = lambda n, v: out.setdefault(n, []).append(v.float().cpu())
        Q, away = grid(b.asked), torch.arange(len(i), device="cuda") // 4 * 4 + torch.tensor([1, 2, 0, 0], device="cuda")[kind[i]]
        for n, (net, tools) in cores.items():
            put(n, AV.read(net, e, None, [e.X.shape[1]], Q, e if tools else None)[-1])
            if tools:
                put(n + ", advisers of another recipient", AV.read(net, e, None, [e.X.shape[1]], Q, e, away=away)[-1])
        for j, n in enumerate(("mixture", "choice", "no operations")):
            put(n, e.said[:, :, j])
        put("scores", torch.cat([AD.forecast(cores["twin"][0], e, None, e.X.shape[1])[:, None], e.score], 1)), put("outside", b.outside(b.asked).float())
    return {k: torch.cat(v) for k, v in out.items()}, y.cpu(), kind.cpu(), g["k"].cpu()


if __name__ == "__main__":
    contract.check()
    name, adv, twin, practice, kw, t0 = *sys.argv[1:5], dict(x.split("=", 1) for x in sys.argv[5:]), time.time()
    print("card", RD.cap(float(kw.get("gb", 4))), "GB", flush=True)
    n, seed, m = int(kw.get("groups", 128)), int(kw.get("seed", 82)), int(kw.get("fit", 64))
    rule, cores = RD.facts(f"v3_banked_{practice}")["locked"], {}
    for word, r in (("core", adv), ("twin", twin)):
        d = RD.load(f"v3_advised_{r}")
        a = AV.Advised(**d["cfg"]).cuda().eval()
        a.load_state_dict(d["m"], strict=True)
        cores[word] = a, word == "core"
        assert bool(RD.facts(f"v3_advised_{r}")["conf"]["tools"]) == (word == "core"), "the first core must have learned with advisers, the twin without"
    P, y, kind, k = play(seed + 1000, m, rule, cores)
    four = lambda P: torch.stack([P[x] for x in ("twin", "mixture", "choice", "no operations")], 2).clamp(min=-30).cuda()
    cl = lambda k: torch.arange(SO.C, device="cuda")[None] < k.cuda()[:, None]
    C = AD.Combination(four(P), P["scores"].cuda(), y.cuda(), cl(k), [0, 1, 2, 3])
    print("strongest combination", json.dumps(C.words()), round(time.time() - t0), "s", flush=True)
    P, y, kind, k = play(seed, n, rule, cores)
    P["combination"] = C(four(P), P["scores"].cuda(), cl(k)).cpu()
    L = {a: -v.clamp(min=math.log(1e-4)).gather(2, y[..., None])[..., 0] for a, v in P.items() if v.dim() == 3}
    far, res = P["outside"], {}
    side = {"all": torch.ones_like(far), "inside": 1 - far, "outside": far}
    for s_, w in side.items():
        l = {a: (v * w).sum(1) / w.sum(1).clamp(min=1) for a, v in L.items()}
        for j, kd in enumerate(("all kinds", *B.KINDS)):
            if s_ == "outside" and kd in ("all kinds", "no value"):
                continue
            at = lambda a: l[a].view(-1, 4).mean(1) if kd == "all kinds" else l[a][kind == j - 1]
            res[f"{kd}, {s_}"] = dict(loss={a: round(float(at(a).mean()), 4) for a in l}, **{f"core over {a}": pair(at(a), at("core")) for a in l if a != "core"}, **{"combination over mixture": pair(at("mixture"), at("combination"))})
            print(kd, s_, json.dumps(res[f"{kd}, {s_}"]), flush=True)
    r = res["all kinds, all"]
    verdict = dict(credit=all(r[f"core over {a}"][1] > 0 for a in ("combination", "mixture", "core, advisers of another recipient")))
    print(verdict, flush=True)
    RD.save(f"v3_bankcore_{name}", dict(advised=adv, twin=twin, practice=practice, groups=n, seed=seed, combination=C.words(), results=res, verdict=verdict, seconds=round(time.time() - t0), complete=True))
