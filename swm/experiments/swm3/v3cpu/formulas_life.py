"""Lives through a book of physics formulas (results/swm3/v3cpu/DESIGN_FORMULAS.md)
  formulas_life.py live SALT DIR LIFE [last volume: I (practice) or III] [ranges: same or moved]   -> DIR/life.LIFE.npz, written after every problem
  formulas_life.py read DIR [volumes to judge]                             -> the numbers and the verdicts
The learner's own memory, and beside it with the same labels, search and trust: a memory of alien computations, untaught nets, a person's primitives; privileged: the formulas themselves. All are mixed with the four ordinary learners by a trust
learned in the same life; the ordinary learners alone have such a trust too"""
import glob
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
from swm2.v3cpu import book as BK, formulas as FM, pins, reader as RD, revise as RV, sharpen as SH      # noqa: E402

FIRST, POOR = 10, "own, 256 labels"                                                            # the memory of the first ten formulas; a memory that found its computations with a quarter of the labels


def live(salt, out, life, last, ranges="same"):
    torch.set_num_threads(1)
    names = [n for n in FM.F if FM.PART[n].split(".")[0] in {"I": ("I",), "III": ("I", "II", "III")}[last]]
    know = {"own": {}, "alien": {}, "untaught": {}, "person": BK.person(), "truth": {}, POOR: {}}
    L, rec, t0 = BK.Life(know, twins=("own, smooth reader", "alien, smooth reader")), {}, time.time()
    put = lambda q, v: rec.setdefault(q, []).append(v)
    path = os.path.join(out, f"life.{life}.npz")

    def save(p):
        h = L.habit["own"]
        np.savez(path + ".part.npz", names=names, habit=np.concatenate([h.empty, h.joined, L.blur["own"].n]), **{q: np.array(v) for q, v in rec.items()})
        os.replace(path + ".part.npz", path)
        print(p + 1, [*names, *names][p], round(time.time() - t0), "s", flush=True)
    for p, name in enumerate([*names, *names]):
        again = p >= len(names)                                                              # the second time through the book: every formula was met once, nothing more is stored or learned
        X, y, k, t, at = FM.problem(name, (salt, life, "again") if again else (salt, life), cuts="varied", ranges=ranges)
        U = BK.unit(X)
        lo = lambda q: float(-np.log(np.maximum(q[512:][np.arange(512), y[BK.JUDGE]], 1e-4)).mean())
        like = {b: FM.alike(name, b) for b in know["own"]}
        same = {b for b, v in like.items() if v > .99}
        put("likeness", max(like.values(), default=0.))
        one = [b for b in know["own"] if b.startswith("I.")]
        parts = {"own": {"own": set(know["own"]), "own, no equal": set(know["own"]) - same, "own, volume I": set(one), f"own, first {FIRST}": set(one[:FIRST])}} if one else {}
        for n, arms, tops, sec in L.forecast(U, y, k, U[512:1536], parts, seed=p, also=("own", "own, smooth reader", POOR, "own, no equal", "own, volume I", f"own, first {FIRST}", "alien", "alien, smooth reader", "untaught", "truth")):
            put(f"value told|{n}", lo(SH.readout(t[:n, None], y[:n], k, t[512:1536, None])))
            put(f"even mixture|{n}", lo(arms["conventional"][:BK.PARTS].mean(0)))
            [put(f"seconds, {a}|{n}", s) for a, s in sec.items()]
            put(f"conventional|{n}", lo(L.mix("conventional", n, arms["conventional"])))
            for q, P in arms.items():
                if q == "conventional":
                    continue
                if P is None:                                                                # an empty memory: the learner is the conventional one
                    put(f"{q}|{n}", rec[f"conventional|{n}"][-1])
                    put(f"{q}, alone|{n}", rec[f"conventional|{n}"][-1])
                    put(f"{q}, trust|{n}", 0.)
                    continue
                put(f"{q}|{n}", lo(L.mix(q, n, P)))
                put(f"{q}, alone|{n}", lo(P[BK.PARTS]))
                put(f"{q}, trust|{n}", float(L.trust[q].weights(n, len(P))[BK.PARTS:].sum()))
            if not again:                                                                    # after the problem: its other labels say how good the forecasts were
                L.score(n, arms, tops, slice(0, 512), y[BK.OWN], U.shape[1], n == BK.AT[-1])
        if again:
            save(p)
            continue
        c, l = BK.store(know["own"], name, X, y, k)
        BK.store(know[POOR], name, X, y, k, 256)
        put("found: right columns", float(set(c) == set(at.tolist())))
        v = know["own"][name][0](torch.tensor(U[1024:][:, c])).numpy()
        put("found: likeness", abs(float(np.corrcoef(FM.rankdata(v), FM.rankdata(t[1024:]))[0, 1])))
        m = FM.F[name][0]
        aX, ay, ak, _, _ = FM.problem(f"alien {p}", (salt, life), law=(m, FM.alien(m, (salt, life, p))), cuts="varied", ranges=ranges)
        BK.store(know["alien"], f"alien {p}", aX, ay, ak)
        know["untaught"][f"untaught {p}"], know["truth"][name] = BK.blank(m, 1000 * life + p), BK.truth(name)
        save(p)
    open(os.path.join(out, f"done.{life}"), "w").write(json.dumps(pins.preflight()))


def read(out, volumes=("II", "III"), skip=0):
    """First time through the book, and the second. Unit of inference: the formula, averaged over lives"""
    r = part(out, volumes, skip, 0)
    if r["positions"] == 2:
        q = part(out, volumes, 0, 1)
        low = all(q["over"]["own over conventional"][str(n)][1] > 0 for n in (16, 32, 64, 128))
        r["second time"] = {a: q[a] for a in ("formulas", "loss", "over", "change of the lead over the conventional learner", "labels the conventional learner needs for the same loss, times", "bill")}
        r["verdicts"]["6 once is enough: formulas met once before, own memory over the conventional learner at 16, 32, 64, 128 labels, and at 32 labels less than a third of the labels it needs for the same loss"] = bool(low and q["labels the conventional learner needs for the same loss, times"]["32"][1] > 3)
    return r


def bill(D, n, stored):
    """Labels saved by the own memory at n labels (the conventional learner's need for the same loss, at most twice the largest size, less n), and after how many new problems the labels of the lived ones are paid back"""
    need = min(RD.factor(BK.AT, [D[f"conventional|{q}"].mean() for q in BK.AT], D[f"own|{n}"].mean()), 2 * BK.AT[-1])
    return {"saved": round(need - n, 1), "problems until paid back": round(stored / max(need - n, 1e-9)) if need > n else None}


def times(D, n, boot=2000):
    """How many times the labels does the conventional learner need for the loss the own memory has at n labels? Curves averaged over formulas, linear in log labels; twice the largest if 128 are not enough -> [estimate, low, high] over formulas"""
    g, m = np.random.default_rng(0), len(D["likeness"])
    C, o = np.stack([D[f"conventional|{q}"] for q in BK.AT]), D[f"own|{n}"]

    def one(i):
        return min(RD.factor(BK.AT, C[:, i].mean(1), o[i].mean()), 2 * BK.AT[-1]) / n
    b = [one(g.integers(0, m, m)) for _ in range(boot)]
    return [round(float(v), 2) for v in (one(np.arange(m)), np.quantile(b, .025), np.quantile(b, .975))]


def part(out, volumes, skip, second):
    Z = [dict(np.load(f)) for f in sorted(glob.glob(os.path.join(out, "life.[0-9]*.npz"))) if not f.endswith(".part.npz")]
    names = [str(n) for n in Z[0]["names"]]
    J, twice = [i for i, n in enumerate(names) if n.split(".")[0] in volumes and i >= skip], len(Z[0]["conventional|16"]) == 2 * len(names)
    D = {q: np.mean([z[q][[i + second * len(names) for i in J]] for z in Z], 0) for q in Z[0] if q not in ("names", "volume_one", "habit") and len(Z[0][q]) == len(names) * (1 + twice)}
    say = lambda d: [round(float(v), 4) for v in RV.interval(np.asarray(d))]
    arms = [q[:-3] for q in D if q.endswith("|16") and "seconds" not in q and "trust" not in q]
    over = lambda a, b, W=slice(None): {str(n): say((D[f"{b}|{n}"] - D[f"{a}|{n}"])[W]) for n in BK.AT}
    new = D["likeness"] < .99
    r = {"lives": len(Z), "positions": 1 + twice, "formulas": len(J), "without an equal in memory": int(new.sum()), "loss": {a: [round(float(D[f"{a}|{n}"].mean()), 4) for n in BK.AT] for a in arms},
         "over": {f"{a} over {b}": over(a, b) for a, b in (("own", "conventional"), ("own", "even mixture"), ("own", "alien"), ("own", "untaught"), ("own", "person"), ("own", f"own, first {FIRST}"), ("own", "own, volume I"), ("own", POOR), (POOR, "conventional"), (POOR, "alien"), ("own", "own, smooth reader"), ("own, smooth reader", "conventional"), ("own, no equal", "conventional"), ("own, no equal", "untaught"), ("own, no equal", "person"),
                                                              ("own, no equal", "alien"), ("alien", "conventional"), ("untaught", "conventional"), ("person", "conventional"), ("truth", "own"))},
         "formulas without an equal: own over conventional": over("own", "conventional", new), "formulas without an equal: own over alien": over("own", "alien", new), "formulas with an equal: own over conventional": over("own", "conventional", ~new) if (~new).sum() > 1 else None,
         "change of the lead over the conventional learner": {f"{a} to {b}": say((D[f"conventional|{b}"] - D[f"own|{b}"]) - (D[f"conventional|{a}"] - D[f"own|{a}"])) for a, b in ((16, 32), (32, 64), (64, 128), (32, 128))},
         "trust in the own memory": [round(float(D[f"own, trust|{n}"].mean()), 3) for n in BK.AT] if f"own, trust|{BK.AT[0]}" in D else None, "found": {q: round(float(np.mean([z[f"found: {q}"][J].mean() for z in Z])), 3) for q in ("right columns", "likeness")},
         "labels the conventional learner needs for the same loss, times": {str(n): times(D, n) for n in BK.AT}, "bill": {str(n): bill(D, n, BK.LABELS * len(names)) for n in BK.AT},
         "by formula, 32 labels: likeness, lead over conventional, over alien": {names[j]: [round(float(v), 2) for v in (D["likeness"][i], (D["conventional|32"] - D["own|32"])[i], (D["alien|32"] - D["own|32"])[i])] for i, j in enumerate(J)}}
    low = lambda q, *at: all(q[str(n)][1] > 0 for n in at)
    O = r["over"]
    fam = FM.families()                                                                      # added after the registration and before any score was read (review R000098, F147); it changes no statement
    known = {fam[n] for n in FM.F if n.startswith("I.")}
    G = {}
    for i, j in enumerate(J):
        G.setdefault(fam[names[j]], []).append(i)
    apart = lambda a, b, keep: {str(n): say([(D[f"{b}|{n}"] - D[f"{a}|{n}"])[i].mean() for g, i in G.items() if (g in known) == keep]) for n in BK.AT}
    pairs = [(a, b) for a in ("own", "own, no equal") for b in ("conventional", "alien", "untaught", "person")]
    if sum(g not in known for g in G) > 1:
        r["families"] = {"new": sum(g not in known for g in G), "old orderings under new names": [names[j] for j in J if fam[names[j]] in known], "over, new families": {f"{a} over {b}": apart(a, b, False) for a, b in pairs},
                         "over, old orderings": {f"{a} over {b}": apart(a, b, True) for a, b in pairs} if sum(g in known for g in G) > 1 else None}
        N = r["families"]["over, new families"]
        r["credit"] = "computations not met before are learned with fewer labels" if all(low(N[f"own over {b}"], 32, 64) for b in ("conventional", "alien", "untaught")) else "not shown for computations not met before: recall of known orderings, form or reader only"
    r["what the reader does to the worth of what was found: own over alien, sharp less smooth"] = {str(n): say((D[f"alien|{n}"] - D[f"own|{n}"]) - (D[f"alien, smooth reader|{n}"] - D[f"own, smooth reader|{n}"])) for n in BK.AT}
    r["verdicts"] = {"1 the learner's own memory pays: over the strongest conventional learner, both with a trust learned in the same life, at 16, 32, 64, 128 labels": low(O["own over conventional"], 16, 32, 64, 128),
                     "2 what it found in the book, not any memory of that form: over alien computations and over untaught nets at 32, 64, 128": low(O["own over alien"], 32, 64, 128) and low(O["own over untaught"], 32, 64, 128),
                     "3 also without an equal: all equals of the asked formula taken out of memory, over conventional, alien and untaught at 32 and 64": all(low(O[f"own, no equal over {b}"], 32, 64) for b in ("conventional", "alien", "untaught")),
                     "4 it grows: over the memory of the first ten formulas at 32 and 64": low(O[f"own over own, first {FIRST}"], 32, 64),
                     "5 the reader is the missing computation: the same memory with the sharp reader over the smooth one at 16, 32, 64": low(O["own over own, smooth reader"], 16, 32, 64)}
    return r


if __name__ == "__main__":
    receipt = pins.preflight()
    a = sys.argv[1:]
    if a[0] == "live":
        os.makedirs(a[2], exist_ok=True)
        live(a[1], a[2], int(a[3]), a[4] if len(a) > 4 else "III", a[5] if len(a) > 5 else "same")
    else:
        v = tuple(a[2].split(",")) if len(a) > 2 else ("II", "III")
        print(json.dumps({"read_with": receipt, **read(a[1], v, int(a[3]) if len(a) > 3 else 0)}, indent=1))
