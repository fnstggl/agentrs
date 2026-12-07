"""C6-SCI-3 successor proposal, small real-bank measurement (development only; law 9,150,000, layouts 9,151,000 + j
(T 128) and 9,152,000 + j (T 512); M4-thermal; no agents). Per claim and layout: valid cases n_L and hits k_L over
t0 in [0, T - h], split at t0 = 32; then a crude empirical check of a case-level ratio t-test with layout clusters
(CR2-type SE, df = G_eff - 1) on banks resampled from the measured layouts (truth = all layouts' pooled rate)."""
import json, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import t as tdist
from crucible6 import gen
from crucible6.evalx.science import claim as cl
from crucible6.evalx.science.claim import eval_obs, eval_pre, make_claim, obs_tree, pre_tree, read0
from crucible6.evalx.science.sources import WorldBank, relayout
from crucible6.gen.families4 import family_config
from crucible6.law import lang as L
CFG = family_config("M4-thermal"); K = CFG.chemistry.n_species
W, C, R = cl.word, (lambda v: cl.word(L.CONST, v)), (lambda j: cl.word(L.READ, j))
HEAT, M0 = 0, 3; NSUM = L.n_base(K) + HEAT
TRUE = [C(0), C(0), W(L.EQ)]
def ge(j, v): return [C(int(v) - 1), R(j), W(L.LT)]
SHAPES = {
    "heat>=59 -> heat(t+1)>=59 [onset]": (ge(HEAT, 59), [R(HEAT)], 59, 1 << 30, 1),
    "heat>=59 -> heat(t+4)>=59": (ge(HEAT, 59), [R(HEAT)], 59, 1 << 30, 4),
    "heat>=1 -> heat(t+2)>=1": (ge(HEAT, 1), [R(HEAT)], 1, 1 << 30, 2),
    "nsum>=200 -> heat(t+1)>=30": (ge(NSUM, 200), [R(HEAT)], 30, 1 << 30, 1),
    "nsum>=100 -> heat rises [onset]": (ge(NSUM, 100), [R(HEAT), read0(HEAT, K), W(L.SUB)], 1, 1 << 30, 1),
    "matter0>=1 -> heat(t+1)>=59 [tick-0]": (ge(M0, 1), [R(HEAT)], 59, 1 << 30, 1),
    "TRUE -> heat(t+1)<=1 [tick-0]": (TRUE, [R(HEAT)], -1, 1, 1),
    "heat>=300 -> heat(t+1)>=300 [rare]": (ge(HEAT, 300), [R(HEAT)], 300, 1 << 30, 1),
}
LAW = 9_150_000
def layout(args):
    seed, T = args
    law = gen.generate(CFG, LAW)
    f = WorldBank([(CFG,) + relayout(CFG, law, seed)], T=T).run().fields[0]
    out = {}
    for name, (pre, obs, lo, hi, h) in SHAPES.items():
        c = make_claim(pre, obs, lo, hi, h, 512)
        Tn = f.shape[0] - h
        m = np.asarray(eval_pre(pre_tree(c, K), np.moveaxis(f[:Tn], 1, 0)), bool)
        o = np.asarray(eval_obs(obs_tree(c, K), np.moveaxis(f[h:h + Tn], 1, 0), np.moveaxis(f[:Tn], 1, 0)))
        hit = (o >= lo) & (o <= hi) & m
        out[name] = [int(m[:32].sum()), int(hit[:32].sum()), int(m[32:].sum()), int(hit[32:].sum())]
    return out
def test(nj, kj, p, alpha):
    N = nj.sum()
    if N < 64: return "INC-N"
    geff = N ** 2 / np.sum(nj.astype(float) ** 2)
    if geff < 6: return "INC-G"
    q = kj.sum() / N; e = kj - q * nj; h = nj / N
    V = np.sum(e ** 2 / np.maximum(1e-9, 1 - h)) / N ** 2
    se = max(np.sqrt(V), np.sqrt(p * (1 - p) / geff))
    return "REJ" if abs(q - p) / se > tdist.ppf(1 - alpha / 2, geff - 1) else "OK"
if __name__ == "__main__":
    res = {}
    with ProcessPoolExecutor(8) as ex:
        for T, base, nL in ((128, 9_151_000, 96), (512, 9_152_000, 48)):
            rows = list(ex.map(layout, [(base + j, T) for j in range(nL)]))
            res[T] = rows
    json.dump(res, open(sys.argv[1], "w"))
    g = np.random.default_rng(1)
    for T, rows in res.items():
        print(f"== T {T}: {len(rows)} layouts")
        for name in SHAPES:
            a = np.array([r[name] for r in rows])                 # [L, 4]
            n = a[:, 0] + a[:, 2]; k = a[:, 1] + a[:, 3]
            if n.sum() == 0: print(f"  {name}: no cases"); continue
            q_all = k.sum() / n.sum(); q_early = a[:, 1].sum() / max(1, a[:, 0].sum()); q_late = a[:, 3].sum() / max(1, a[:, 2].sum())
            share_early = a[:, 0].sum() / n.sum()
            qL = np.where(n > 0, k / np.maximum(n, 1), np.nan)
            res_line = f"  {name}: cases {n.sum()}, rate {q_all:.3f} (t0<32: {q_early:.3f}, {share_early:.0%} of cases; t0>=32: {q_late:.3f}); layouts with cases {int((n > 0).sum())}; per-layout rate sd {np.nanstd(qL):.3f}; max layout share {n.max() / n.sum():.2f}"
            print(res_line)
            for G in (12, 24):
                if G > len(rows): continue
                stats = {"OK": 0, "REJ": 0, "INC-N": 0, "INC-G": 0}; geffs = []
                for _ in range(2000):
                    s = g.choice(len(rows), G, replace=False)
                    nj, kj = n[s], k[s]
                    if nj.sum(): geffs.append(nj.sum() ** 2 / np.sum(nj.astype(float) ** 2))
                    stats[test(nj, kj, min(max(q_all, 1 / 1024), 1023 / 1024), 0.01)] += 1
                print(f"     G {G}: G_eff median {np.median(geffs):.1f}; resampled-bank outcomes at true p, alpha 0.01: " + ", ".join(f"{k_} {v / 2000:.3f}" for k_, v in stats.items()))
