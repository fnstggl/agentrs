"""Practice only (R000095/F144): informative rows gave a better belief and a WORSE deployed graph (round 54). Is it the graph that was chosen, or the rows its readout was fitted on? From one 24-label state two disjoint lots of eight are bought of the same natural
rows, each from its own random half (roles exchanged on every other pair): one lot by what it tells, one by chance; a third, blind, by what it would tell a reader who heard the twin's replies, from the half of the first. One graph is locked per lot on its own 32 rows;
then every graph meets every fit. Swaps have seen 40 labels: they diagnose, they are not offered as a result.
    crossfit.py run PREFIX SOURCES OUT [part=8 guesses=8192 chains=128 moves=60 only=outside order=forward|reverse]      crossfit.py read PREFIX OUT
    crossfit.py same OUT OUT2      two runs, field for field (the order of the arms is a sham)      crossfit.py export OUT FILE.npz      whole graphs, masks of rows, budgets, forecasts, bills (F146)"""
import copy
import math
import sys
import time

import numpy as np
import torch

import evidence
import nested as NS
import ordinary as O
import parts as PA
import probe as PB
import twins as TW
from swm2.v3gpu import compose as CO, contract, episode as E, records as RD

COMMON, LOT, SEED = 16, 8, 5400                                                              # bought; with the 8 of the prefix 24 and 32
LOTS = ("told most", "chance", "crossed replies")


@torch.no_grad()
def one(z, y, idx, lib, source, sizes, mask, say, turned=False):
    W, columns, count, memory, _ = NS.problems(z, y, idx)
    B, out = 2 * len(idx), {}
    source.serve(torch.as_tensor(z["history"][idx]).cuda().repeat_interleave(2) % source.S.shape[0])
    s = CO.Shop(**W)
    s.columns, s.count = columns, count
    b, g, start, lab = torch.arange(B, device="cuda")[:, None], torch.Generator("cuda").manual_seed(SEED + int(idx[0])), torch.arange(COMMON, device="cuda").expand(B, -1), W["labels"]
    M, twin = s.open.shape[1], torch.arange(B, device="cuda") ^ 1
    half = torch.rand(B // 2, M, device="cuda", generator=g).repeat_interleave(2, 0)
    half[:, :COMMON] = 9.                                                                    # the common rows are sold
    order = half.argsort(1)[:, :M - COMMON]
    halves = [torch.zeros(B, M, dtype=torch.bool, device="cuda").scatter(1, order[:, i::2], True) for i in (0, 1)]
    turn = (torch.as_tensor(idx).cuda().repeat_interleave(2) % 2 == 1)[:, None]              # which half is whose
    told, by_chance = torch.where(turn, halves[1], halves[0]), torch.where(turn, halves[0], halves[1])

    def reader(j, y, seed):
        """A cold reading of a transcript: the 32-row path of every arm is this one, so an arm restarted from its rows IS the arm"""
        p = PB.Prober(lib, source, memory["after 16"], sizes[2], None, TW.WITH, sizes[0], sizes[1]).setting(None, "all")
        p.begin(s, torch.Generator("cuda").manual_seed(seed))
        TW.Reader.listen(p, j, y)
        return p
    base, heard = reader(start, lab[b, start], SEED), reader(start, lab[twin][b, start], SEED)
    rows, in_order = {}, (lambda q: list(q)[::-1] if turned else list(q))
    base.believe(), heard.believe()                                                          # the common state is whole before anybody forks it
    prefix = {"told most": base.meter.clone(), "chance": base.meter.clone(), "crossed replies": heard.meter.clone()}
    for name, sale, p0 in in_order((("told most", told, base), ("crossed replies", told, heard), ("chance", by_chance, base))):
        p, taken, j, before = copy.copy(p0), torch.zeros(B, M, dtype=torch.bool, device="cuda"), start, []
        p.meter = p0.meter.clone()                                                           # a fork pays for itself only
        p.shop, p.sale, p.how_ = copy.copy(s), sale, "chance" if name == "chance" else "all"
        p.g, p.every = torch.Generator("cuda").manual_seed(SEED + 7), 10 ** 6                # between purchases the particles are weighed by the replies
        for i in range(LOT):
            p.shop.taken = taken
            r, _ = p.ask(1)
            q = p.some(256)
            before.append((torch.logsumexp(p.forecast(s.open[b, r], s.view()["open"].transpose(1, 2)[b, r].transpose(1, 2), q), 1) - math.log(256))[:, 0])      # said before the purchase
            taken = taken.scatter(1, r, True)
            p.listen(r, (lab[twin] if name == "crossed replies" else lab)[b, r])
            j = torch.cat([j, r], 1)
        rows[name], out[f"rows:{name}"], out[f"said before:{name}"] = j, j, torch.stack(before, 1).exp()
        out[f"bill, common state:{name}"], out[f"bill, buying:{name}"], out[f"sale:{name}"] = prefix[name], p.meter - prefix[name], sale
        assert torch.equal(p0.meter, prefix[name]), "a fork charged the common state"
        assert bool((torch.gather(sale, 1, j[:, COMMON:])).all()) and all(len(set(q)) == COMMON + LOT for q in j.tolist()), "a row twice or from the wrong half"
    assert not bool((torch.zeros(B, M, device="cuda").scatter(1, rows["told most"][:, COMMON:], 1.) * by_chance).any()), "the lots overlap"
    fits = {"common 24": s.fitted(s.open[b, start], lab[b, start], donor_rows=512)} | {n: s.fitted(s.open[b, j], lab[b, j], donor_rows=512) for n, j in rows.items()}

    def lock(p, fit, seed):
        p.believe()                                                                          # a reading that already believes keeps its belief
        r = p.part(p.kinds, seed)
        r.artifact(s)
        say_, F = r.said.exp(), torch.stack([E.deploy(r.written([t[:, i] for t in r.sixty]), fit, None, None, None, donor=False) for i in range(64)], 1)
        on = s.outside(s.asked)[:, None] if mask == "outside" else torch.ones(B, 1, 256, dtype=torch.bool, device="cuda")
        best = ((say_[:, None] * F.clamp(min=math.log(1e-4))).sum(3) * on).sum(2).argmax(1)
        return r.written([t[torch.arange(B, device="cuda"), best] for t in r.sixty]), r.said, best
    graphs = {"locked at 24": lock(base, fits["common 24"], SEED + 1)}
    for n in in_order(rows):
        p = reader(rows[n], lab[b, rows[n]], SEED + 2)
        graphs[n] = lock(p, fits[n], SEED + 1)
        out[f"bill, reading again:{n}"] = p.meter.clone()
    again = lock(reader(rows["told most"], lab[b, rows["told most"]], SEED + 2), fits["told most"], SEED + 1)[0]
    assert torch.equal(TW.fields(again), TW.fields(graphs["told most"][0])), "the replay of a transcript gives another graph"
    for n, (g_, said, best) in graphs.items():
        out[f"belief:{n}"], out[f"graph:{n}"], out[f"choice:{n}"] = said.exp(), TW.fields(g_), best
        for f, fit in fits.items():
            out[f"arm:{n} | {f}"] = E.deploy(g_, fit, None, None, None, donor=False).exp()
    return {k: v.cpu() for k, v in out.items()}


def read(R, z, prv, say):
    some, H = R["pairs"], len(z["banks"])
    yq, away, h = torch.as_tensor(prv["yq"][some].reshape(-1, 256)).long(), torch.as_tensor(np.repeat(prv["away"][some], 2, 0)).float(), np.repeat(z["history"][some], 2)
    L = {k.split(":", 1)[-1] if k.startswith("arm") else k: -(v.float().gather(2, yq[..., None])[..., 0].clamp(min=1e-4).log() * away).sum(1) / away.sum(1) for k, v in R["out"].items() if k.startswith(("arm:", "belief:"))}
    by = lambda v: torch.tensor([float(v[h == q].mean()) for q in range(H)])
    say(f"{'graph / fitted on':22s}" + "".join(f"{f:>18s}" for f in ("common 24", *LOTS)) + "            belief")
    for g in ("locked at 24", *LOTS):
        say(f"{g:22s}" + "".join(f"{float(L[f'{g} | {f}'].mean()):18.4f}" for f in ("common 24", *LOTS)) + f"{float(L['belief:' + g].mean()):18.4f}")
    c = lambda a, b, t: say(f"  {t}:", evidence.pair(by(L[b]), by(L[a]), H))
    for f in ("told most", "chance"):
        c(f"told most | {f}", f"chance | {f}", f"GRAPH of the informative lot better than that of chance, both fitted on the rows of '{f}'")
    for g in ("told most", "chance", "locked at 24"):
        c(f"{g} | chance", f"{g} | told most", f"FIT on rows of chance better than on informative ones, graph of '{g}' held")
    for a in LOTS[1:]:
        c("told most | told most", f"{a} | {a}", f"whole path at 32 labels, informative better than '{a}'")
    c("told most | told most", "locked at 24 | told most", "a new graph better than the one locked at 24, same fit")
    c("belief:told most", "belief:chance", "belief, informative better than chance")
    for n in LOTS:
        say(f"  million values of operations a problem, '{n}':", {k.split(":")[0][6:]: round(float(v.mean()) / 1e6, 2) for k, v in R["out"].items() if k.startswith("bill") and k.endswith(":" + n)})


def same(A, B, say):
    """The same arms run in another order: every graph, forecast, row and bill, bit for bit"""
    for k in sorted(set(A["out"]) | set(B["out"])):
        a, b = A["out"].get(k), B["out"].get(k)
        if a is None or b is None or a.shape != b.shape:
            say(f"  {k}: only in one, or of another shape")
        elif not torch.equal(a, b):
            say(f"  {k}: DIFFERS in {int((a != b).flatten(1).any(1).sum())} of {len(a)} problems, by at most {float((a.float() - b.float()).abs().max()):.3g}")
    say("compared", len(set(A["out"]) & set(B["out"])))


def export(R, dest):
    out, D = {}, R["out"]
    M, pairs = D["sale:chance"].shape[1], lambda v: np.asarray(v.reshape(-1, 2, *v.shape[1:]))
    of = {"common 24": torch.arange(COMMON).expand(len(D["rows:chance"]), -1)} | {n: D[f"rows:{n}"] for n in LOTS}
    seen = {n: torch.zeros(len(j), M, dtype=torch.bool).scatter(1, j, True) for n, j in of.items()}
    names = []
    for g in ("locked at 24", *LOTS):
        out[f"graph:{g}"], out[f"arm:{g}, belief"] = pairs(D[f"graph:{g}"]), pairs(D[f"belief:{g}"])
        mine = seen["common 24" if g == "locked at 24" else g]
        for f in of:
            a, both = f"{g} | {f}", mine | seen[f]
            names.append((a, g))
            out[f"arm:{a}"], out[f"fitted:{a}"], out[f"used:{a}"], out[f"released:{a}"], out[f"budget:{a}"] = pairs(D[f"arm:{a}"]), pairs(seen[f]), pairs(both), pairs(both), np.array(8 + int(both.sum(1).max()))
    for k, v in D.items():
        if k.startswith(("bill", "sale:", "rows:", "said before:", "choice:")):
            out[k] = pairs(v)
    np.savez_compressed(dest, graph_of=np.array(names), pairs=np.asarray(R["pairs"]), sizes=np.array(R["sizes"]), **out)


if __name__ == "__main__":
    contract.check()
    what, prefix, *a = sys.argv[1:]
    if what in ("same", "export"):
        R = torch.load(prefix, weights_only=False)
        same(R, torch.load(a[0], weights_only=False), print) if what == "same" else export(R, a[0])
        sys.exit()
    a, kw, say, t0 = [q for q in a if "=" not in q], dict(q.split("=", 1) for q in a if "=" in q), (lambda *q: print(*q, flush=True)), time.time()
    z, prv = np.load(prefix + "_public.npz", allow_pickle=False), np.load(prefix + "_private.npz", allow_pickle=False)
    if what == "run":
        say("card", RD.cap(float(kw.get("gb", 6))), "GB")
        y, H, lib, some = np.load(prefix + "_replies.npz", allow_pickle=False)["replies"], len(z["banks"]), O.Lib(PA.N, torch.Generator("cuda").manual_seed(4300)), np.nonzero(prv["strange"] == 0)[0]
        some = some[:int(kw.get("pairs", 999))]
        src = TW.sources_of(prefix + "_past.npz", H, kw, say, a[0])["maker own"]
        sizes, part, done = tuple(int(kw.get(k, v)) for k, v in (("guesses", 8192), ("chains", 128), ("moves", 60))), int(kw.get("part", 8)), []
        for i in range(0, len(some), part):
            done.append(one(z, y, some[i:i + part], lib, src, sizes, kw.get("only", "outside"), say, kw.get("order") == "reverse"))
            torch.save(dict(out={k: torch.cat([d[k] for d in done]) for k in done[0]}, pairs=some[:i + part], sizes=sizes, only=kw.get("only", "outside")), a[1])
            say("  pairs", i + part, "of", len(some), round(time.time() - t0), "s")
        a = a[1:]
    read(torch.load(a[0], weights_only=False), z, prv, say)
