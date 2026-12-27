"""Do trained researchers carry over to training problems of a kind they never practised? No further learning: frozen researchers construct rules for deeper, wider, longer, worse
scaled, noisier and smaller problems, on the held-out tables and kinds of functions. Opponents: the searched fixed rule of the practised family (also carried over, zero tries),
AdamW re-tuned for the new kind (nine tries on practice problems of that kind), the rule searched anew for the new kind (SEARCH tries there), and AdamW that trains three networks
(a third, one and three times its re-tuned step size) and keeps the one with the lowest kept loss, at three times the cost. Unit: seed. Development.
python transfer.py FAMILY TAG STEP_SIZE [KIND ..] [blind=TAG]
blind: researchers of the same seeds that practised as long without ever seeing a training; what is left of the lead against them is what observing carries over (R000009)."""
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
from scipy import stats

from headroom import LRS
from probe import other
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R, sources as S

W = F.FAMILY["wide"]
KINDS = {"as practised": W, "deeper": dict(W, layers=(4, 5)), "wider": dict(W, hidden=(48, 64)), "longer": dict(W, T=(128, 192)), "much shorter": dict(W, T=(8, 16)), "worse scaled": dict(W, scale=3.0),
         "noisier steps": dict(W, mb=4), "few rows": dict(W, n=(32, 48)), "all of it": dict(W, layers=(4, 5), hidden=(48, 64), T=(128, 192), scale=3.0, mb=4)}
F.FAMILY.update({"new " + k: v for k, v in KINDS.items()})
SEARCH, SETS, B = 64, 4, 128
AT_ONCE = 16                                                                                 # rules per call: memory only, every rule meets the same problems (names, not places, choose them)


def test(d):
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return [round(float(x), 4) for x in (d.mean(), d.mean() - h, d.mean() + h)]


def fixed(Z, pool, fam, name):
    out = [RC.evaluate(F.fixed(z), pool, ["common"] * len(z), fam, SETS, B, name=name, raw=True)[0] for z in torch.as_tensor(np.asarray(Z), dtype=torch.float32, device="cuda").split(AT_ONCE)]
    return torch.cat(out).flatten(1).cpu().numpy()                                           # [rules, problems]


def chosen_by_kept(Z, pool, fam, name):
    """Every rule trains its own network; per problem the one with the lowest kept loss is taken."""
    a, k = [], []
    for i in range(SETS):
        t = F.Targets(pool, [(name, "common", i)] * len(Z), (name, i), B, fam, 0.25)
        with torch.no_grad():
            o, rec = F.research(F.fixed(torch.as_tensor(np.asarray(Z), dtype=torch.float32, device="cuda")), t, 0, False, record=True)
        a.append(o.reshape(len(Z), -1))
        k.append(torch.nan_to_num(torch.stack(rec["kept"]), nan=9e9).min(0).values.reshape(len(Z), -1))
    a, k = torch.cat(a, 1), torch.cat(k, 1)
    return a.gather(0, k.argmin(0)[None])[0].cpu().numpy()


if __name__ == "__main__":
    blind = next((x[6:] for x in sys.argv if x.startswith("blind=")), None)
    sys.argv = [x for x in sys.argv if not x.startswith("blind=")]
    base, tag, lr, t0 = sys.argv[1], sys.argv[2], float(sys.argv[3]), time.time()
    j, d, o = json.load(open(f"{RD.RUNS}/learn_{base}_{tag}.json")), RD.load(f"learn_{base}_{tag}"), json.load(open(f"{RD.RUNS}/opponents_{base}.json"))
    use = [i for i, r in enumerate(j["rows"]) if abs(r[1] - lr) < 1e-9 and r[0]]
    seeds = [j["rows"][i][2] for i in use]
    if blind:
        jb = json.load(open(f"{RD.RUNS}/learn_{base}_{blind}.json"))
        at = {r[2]: i for i, r in enumerate(jb["rows"]) if abs(r[1] - lr) < 1e-9 and not r[0]}
        assert set(at) >= set(seeds) and all(jb[k] == j[k] for k in ("width", "planned", "guard", "target_steps"))
        unseeing = RD.load(f"learn_{base}_{blind}")["P"].cuda()[[at[s] for s in seeds]]
    c, th, practice, dev = F.Controller(j["width"], write=j.get("write", 12) > 12), d["P"][use].cuda(), PO.Pool("practice"), PO.Pool("develop")
    old = f"{RD.RUNS}/transfer_{base}_{tag}.json"
    about, out = dict(seeds=seeds, blind=blind, step_size=lr, pool=dev.digest, runner=hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16]), {}
    if sys.argv[4:] and os.path.exists(old):                                                 # named kinds are added to what is there, never to results of other researchers or problems
        was = json.load(open(old))
        if any(was[k] != v for k, v in about.items() if k != "runner") or any(was["kinds"][k] != json.loads(json.dumps(KINDS[k])) for k in was["result"]):
            raise SystemExit("the stored kinds were measured on other researchers, problems or settings")
        out = was["result"]
    for kind in sys.argv[4:] or KINDS:
        AT_ONCE = 4 if kind == "all of it" else 16
        fam, r = "new " + kind, S.rng("transfer", kind)
        G = [R.inverse(lr=l, wd=1e-4).numpy() for l in LRS]
        g = fixed(G, practice, fam, "tune").mean(1)
        lr_new = LRS[int(g.argmin())]
        Z = [*G, np.array(o["universal"])] + [r.uniform(-1, 1, R.D) for _ in range(6)]
        v = fixed(Z, practice, fam, "tune").mean(1)
        for s in (0.4, 0.3, 0.2):                                                            # 16 + 3 x 16 tries
            top = np.argsort(v)[:4]
            new = [np.clip(Z[top[i % 4]] + r.normal(0, s, R.D), -1.25, 1.25) for i in range(16)]
            Z, v = Z + new, np.concatenate([v, fixed(new, practice, fam, "tune").mean(1)])

        def me(seen=None, th=th, sight=None):
            return np.concatenate([RC.evaluate(c.bind(x, sight and F.sight([False] * len(x), c.nf, "cuda")), dev, ["common"] * len(x), fam, SETS, B, name="transfer", raw=True, seen=None if seen is None else seen(len(x)))[0].flatten(1).mean(1).cpu().numpy() for x in th.split(AT_ONCE)])
        own, swap = me(), me(other)
        dark = me(None, unseeing, True) if blind else None
        f = fixed([o["universal"], R.inverse(lr=o["adamw"], wd=1e-4).numpy(), R.inverse(lr=lr_new, wd=1e-4).numpy(), Z[int(v.argmin())]], dev, fam, "transfer").mean(1)
        three = float(chosen_by_kept([R.inverse(lr=lr_new * x, wd=1e-4).numpy() for x in (1 / 3, 1, 3)], dev, fam, "transfer").mean())
        opp = dict(zip(("searched rule, carried over", "AdamW, carried over", "AdamW re-tuned", "rule searched anew"), map(float, f)), **{"best of three AdamW by kept loss": three})
        out[kind] = dict(made_by=RD.SOURCE, runner=about["runner"], researcher=own.tolist(), exchanged=swap.tolist(), opponents=opp, retuned=lr_new, tries=len(Z), lead={k: test(x - own) for k, x in opp.items()}, exchange_costs=test(swap - own), **(dict(blind=dark.tolist(), lead_over_blind=test(dark - own)) if blind else {}))
        print(f"{kind:14s} researcher {own.mean():.4f} worst {own.max():.3f}  " + "  ".join(f"{k} {x:.4f}, lead {test(x - own)}" for k, x in opp.items()), " seeing another training costs", test(swap - own), *(("  never saw any", round(float(dark.mean()), 4), "lead", test(dark - own)) if blind else ()), round(time.time() - t0), "s", flush=True)
        RD.save(f"transfer_{base}_{tag}", dict(about, kinds={k: KINDS[k] for k in out}, result=out))
