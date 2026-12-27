"""Is a researcher of width 48 large enough, and practised long enough, for writing update functions? (ledger G28 with its amendment after R000020/F60.) Reads the researchers of
learn.py WIDTH wide STEPS capWIDTH ... write (two practice step sizes, seeds 0-15) and judges them again on the same problems of ``develop`` for all, 16 blocks.
RULES, fixed before any of these runs was read:
 weights     the last ones, as in every comparison of researchers so far; the running means are reported beside them and decide nothing
 step size   for every width the one with the lower mean loss over its 16 seeds on ``near`` (failed seeds count as they are); equal means: the smaller step size
 gain        loss of width 48 minus loss of the other arm, seeds in pairs, crossed over seeds and blocks of problems, 95%
 as written first (ceiling 0.010)   ADEQUATE: no larger width gains 0.005 or more with an interval above 0, and all upper bounds are at most 0.010; TOO SMALL: one does; else OPEN
 within 0.005                       ADEQUATE only if ALL upper bounds of the larger widths are below 0.005
 a winner                           a larger width is called better only if its interval at 98.33% (three larger widths) lies above 0
 longer practice                    the same three sentences for 1,024 steps at width 48 (one comparison, 95%)
 beyond 256 steps                   nothing is said if the largest width still improves: gain from step 128 to step 256 on ``near`` larger than that of width 48 by an interval above 0 -> then it gets
                                    1,024 steps too before anything general is said
python size.py
python size.py improver     the same question for the improver itself (ledger G30): prepare.py icapWIDTH wide WIDTH 0.5 512 3e-3,1e-2 300 end=0 untrained=0.5 each=2, widths 16, 48, 128, 256.
 Everything is read from the records of preparation: worth of an improver = mean loss of the researchers it edits (three untrained, one mature, one half each age), and the loss of the networks it
 trains itself. Step size per width by the sum of both at step 384, judged at step 512, last weights; seeds in pairs (the same recipients and lessons), t interval over seeds. Margin 0.0025, half of
 the margin of the registered recursion: ADEQUATE only if the upper bounds of all larger widths are below it, NOT ADEQUATE if one lower bound is above it; better: interval at 97.5% above 0.
 That reading is conditional on one bench of recipients, which also picked the step sizes (R000021/F61, before any of these runs was read). What is said in general rests on a second one: the picks
 are stored first, then the 16 picked improvers of every width each edit all 16 sets of the other half of the development recipients, judged on pool ``develop``, and train networks on ``develop``
 with draws of their own; intervals crossed over improvers and sets (blocks). The same margins; both endpoints must have both upper bounds below the margin for ADEQUATE in general."""
import json
import os
import sys
import time

import numpy as np
from learn import mark
from scipy import stats
from why import AT_ONCE, B, conditions, judged
from why import blocks as in_blocks

from swm2.fleet import engine as F, pool as PO, records as RD

ARMS = {"12": (12, "cap12"), "24": (24, "cap24"), "48": (48, "cap48"), "96": (96, "cap96"), "192": (192, "cap192"), "384": (384, "cap384"), "48, 1024 steps": (48, "caplong")}
LARGER, MARGIN, CEILING, RATES = ("96", "192", "384"), 0.005, 0.010, (3e-3, 1e-2)


def cross(D, level=0.95):
    """``why.cross`` with a level of its own."""
    D = np.asarray(D, float)
    s, k = D.shape
    m, r, c = D.mean(), D.mean(1), D.mean(0)
    e = ((D - r[:, None] - c[None] + m) ** 2).sum() / ((s - 1) * (k - 1))
    v = max(r.var(ddof=1) / s + c.var(ddof=1) / k - e / (s * k), r.var(ddof=1) / s, c.var(ddof=1) / k)
    h = stats.t.ppf(0.5 + level / 2, min(s, k) - 1) * v ** 0.5
    return [round(float(x), 5) for x in (m, m - h, m + h)]


def pick(rows, near):
    """{step size: rows in the order of seeds} -> the step size with the lower mean on ``near``; equal: the smaller."""
    lrs = sorted({r[1] for r in rows})
    at = {l: [i for _, i in sorted((r[2], i) for i, r in enumerate(rows) if r[1] == l)] for l in lrs}
    return min(lrs, key=lambda l: (float(np.mean([np.mean(near[i]) for i in at[l]])), l)), at


def sentences(gains, tight):
    """``gains``: {arm: [mean, low, high]} over width 48; ``tight``: the same at the level for several arms."""
    big = {k for k, (m, lo, _) in gains.items() if m >= MARGIN and lo > 0}
    return {"as written first, ceiling 0.010": "TOO SMALL" if big else "ADEQUATE" if all(g[2] <= CEILING for g in gains.values()) else "OPEN",
            "within 0.005": "NOT ADEQUATE" if any(g[1] > MARGIN for g in gains.values()) else "ADEQUATE" if all(g[2] < MARGIN for g in gains.values()) else "OPEN",
            "better": [k for k, g in tight.items() if g[1] > 0]}


def read(loss, growth):
    """``loss`` {arm: [seeds, blocks]}, ``growth`` {arm: [seeds] gain on ``near`` from step 128 to 256}."""
    base = loss["48"]
    have = [k for k in LARGER if k in loss]
    g = {k: cross(base - v) for k, v in loss.items() if k != "48"}
    out = {"loss": {k: round(float(v.mean()), 4) for k, v in loss.items()}, "gain over width 48": g}
    if len(have) == len(LARGER):
        out["width 48"] = sentences({k: g[k] for k in LARGER}, {k: cross(base - loss[k], 1 - 0.05 / len(LARGER)) for k in LARGER})
        d = np.asarray(growth["384"]) - np.asarray(growth["48"])
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
        out["384 still improves faster than 48"] = [round(float(x), 5) for x in (d.mean(), d.mean() - h, d.mean() + h)]
        out["holds beyond 256 steps"] = "NOT SAID: the largest width still improves faster" if d.mean() - h > 0 else "no sign against it in the course of practice"
    if "48, 1024 steps" in loss:
        out["256 steps"] = sentences({"1024": g["48, 1024 steps"]}, {"1024": g["48, 1024 steps"]})
    return out


def checked(j, d, planned):
    """The record of learn.py against its weights (R000021/F62): both step sizes with seeds 0-15 once each, all seeing, finished, and every row of the weights is the one the record speaks of."""
    want = sorted((True, l, s) for l in RATES for s in range(16))
    if sorted((bool(a), l, s) for a, l, s in j["rows"]) != want:
        raise SystemExit("not both step sizes with seeds 0-15 once each")
    if d["a"] != j["planned"] or j["planned"] != planned or tuple(j["guard"]) != (0.3, 0.1) or j["form"] != "function":
        raise SystemExit("not finished, or not the researchers of this comparison")
    if j["weights"]["step"] != planned or [mark(x) for x in d["P"]] != j["weights"]["rows"]:
        raise SystemExit("other weights, or another order of them, than the record says")
    near = {a: j["curve"][str(a)]["last"]["near"] for a in (planned // 2, planned)}
    lr, at = pick(j["rows"], near[planned])
    return lr, at, near


def main():
    home, dev, loss, means, growth, about, grid, t0 = conditions()[0]["home"], PO.Pool("develop"), {}, {}, {}, {}, {}, time.time()
    near_digest = PO.Pool("near").digest
    for k, (w, tag) in ARMS.items():
        p = f"{RD.RUNS}/learn_wide_{w}_{tag}.json"
        if not os.path.exists(p):
            continue
        j, d = json.load(open(p)), RD.load(f"learn_wide_{w}_{tag}")
        planned = 1024 if tag == "caplong" else 256
        lr, at, near = checked(j, d, planned)
        if j["width"] != w or j["pools"] != {"near": near_digest, "develop": dev.digest}:
            raise SystemExit(f"{tag}: another width or other pools")
        grid[k] = [[l, s, *(round(float(np.mean(near[a][i])), 5) for a in (planned // 2, planned))] for i, (_, l, s) in enumerate(j["rows"])]
        c = F.Controller(w, write=True)
        run = lambda x: np.concatenate([judged(c.bind(y), home, dev, ["common"] * len(y), B, "size") for y in x[at[lr]].cuda().split(max(1, AT_ONCE // (1 if w < 192 else 4)))])
        loss[k], means[k] = run(d["P"]), run(d["mean"])
        growth[k] = [float(np.mean(near[planned // 2][i]) - np.mean(near[planned][i])) for i in at[lr]]
        about[k] = dict(tag=tag, step_size=lr, numbers=j["params"], failed=int((loss[k].mean(1) > 0.9).sum()), practice_updates=j["target_steps"], wall_s=j["wall_s"], made_by=j["made_by"], practice=j["practice"], learned_by=j["learned_by"])
        print(k, about[k], round(float(loss[k].mean()), 4), "running mean", round(float(means[k].mean()), 4), round(time.time() - t0), "s", flush=True)
    if len({(x["practice"], x["learned_by"], x["made_by"]) for x in about.values()}) != 1:
        raise SystemExit("other practice problems, another engine or another learning program among the arms")
    x = {k: in_blocks(v) for k, v in loss.items()}
    out = {"last weights": read(x, growth), "running means, for information": {"loss": {k: round(float(v.mean()), 4) for k, v in means.items()}, "gain over width 48": {k: cross(in_blocks(means["48"]) - in_blocks(v)) for k, v in means.items() if k != "48"}}}
    print(json.dumps(out, indent=1))
    RD.save("size", dict(cells=about, seeds=list(range(16)), loss={k: v.round(5).tolist() for k, v in loss.items()}, loss_mean={k: v.round(5).tolist() for k, v in means.items()}, growth=growth, near=grid, near_is="[step size, seed, mean loss on near at half of the practice, at its end]", reading=out, updates=F.MADE[0], complete=len(loss) == len(ARMS)))


IMPROVERS, HALF = (16, 48, 128, 256), 0.0025


def paired(d, level=0.95):
    d = np.asarray(d, float)
    h = stats.t.ppf(0.5 + level / 2, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
    return [round(float(x), 5) for x in (d.mean(), d.mean() - h, d.mean() + h)]


def words(g, tight):
    big = [w for w in g if w > 48]
    return {"gain over width 48": g, "width 48": "NOT ADEQUATE" if any(g[w][1] > HALF for w in big) else "ADEQUATE" if all(g[w][2] < HALF for w in big) else "OPEN", "better": [w for w in big if tight[w][1] > 0]}


def picked(recs):
    """{width: (step size, rows in the order of seeds)}, from step 384 alone. Both step sizes with 16 seeds each, the same for all widths."""
    out = {}
    for w, d in recs.items():
        if sorted(map(tuple, d["rows"])) != sorted((l, s) for l in RATES for s in range(300, 316)):
            raise SystemExit(f"width {w}: not both step sizes with seeds 300-315 once each")
        lr, at = pick([[None, *r] for r in d["rows"]], [[v] for v in sum(outcomes(d, "384").values())])
        out[w] = lr, at[lr]
    return out


def outcomes(d, a):
    m = {k: np.array(v) for k, v in d["marks"][a].items()}
    return {"as improver": (m["young"] + m["mature"]) / 2, "as trainer": m["networks"]}


def improvers(recs):
    """Conditional on the bench that also picked. ``recs``: {width: record of prepare.py}."""
    use = picked(recs)
    x = {w: {k: v[use[w][1]] for k, v in outcomes(d, "512").items()} for w, d in recs.items()}
    out = {"step size": {w: v[0] for w, v in use.items()}, "loss": {w: {k: round(float(v.mean()), 4) for k, v in y.items()} for w, y in x.items()}}
    return {**out, **{k: words(*({w: paired(x[48][k] - x[w][k], l) for w in recs if w != 48} for l in (0.95, 0.975))) for k in ("as improver", "as trainer")}}


def again(x):
    """``x`` {width: {outcome: [improvers, blocks]}} on fresh recipients and problems."""
    out = {"loss": {w: {k: round(float(v.mean()), 4) for k, v in y.items()} for w, y in x.items()}}
    for k in ("as improver", "as trainer"):
        out[k] = words(*({w: cross(x[48][k] - x[w][k], l) for w in x if w != 48} for l in (0.95, 0.975)))
    out["width 48 in general"] = "ADEQUATE" if all(out[k]["width 48"] == "ADEQUATE" for k in ("as improver", "as trainer")) else "NOT ADEQUATE" if any(out[k]["width 48"] == "NOT ADEQUATE" for k in ("as improver", "as trainer")) else "OPEN"
    return out


def apart(a, b):
    """Two benches [sets, 4, numbers] must not share a recipient."""
    x, y = ({mark(r) for r in z.flatten(0, 1)} for z in (a, b))
    if x & y or len(x) != len(a) * 4 or len(y) != len(b) * 4:
        raise SystemExit("a recipient of the bench that picked is used again, or one is there twice")
    return sorted(y)


def improver_main():
    from prepare import SETS, Bench, editor, networks
    F.FAST.update(on=True, unroll=8, again=True)
    recs, t0 = {w: json.load(open(f"{RD.RUNS}/prepare_icap{w}.json")) for w in IMPROVERS}, time.time()
    one = {json.dumps([d[k] for k in ("deep", "family", "planned", "end", "untrained", "each", "length", "broad", "rows", "early", "guard", "made_by")]) for d in recs.values()}
    if len(one) != 1 or any(d["width"] != w or "512" not in d["marks"] for w, d in recs.items()):
        raise SystemExit("different recipes or engines, or not finished")
    use = picked(recs)
    RD.save("size_improver_picks", {"picks": {w: [l, list(map(int, i))] for w, (l, i) in use.items()}, "made before": "anything of the second bench"})
    first = improvers(recs)
    print("conditional on the first bench", json.dumps(first), flush=True)
    practice, near, dev = PO.Pool("practice"), PO.Pool("near"), PO.Pool("develop")
    who = apart(Bench("wide", practice, near).rec, (bench := Bench("wide", practice, dev, salt="search")).rec)
    x = {}
    for w, d in recs.items():
        c, P = editor(w), RD.load(f"prepare_icap{w}")
        if P["a"] != 512 or not np.allclose(networks(c.bind(P["P"].cuda()), 32, near, "wide"), d["marks"]["512"]["networks"], atol=1e-4):
            raise SystemExit(f"width {w}: other weights, or another order of them, than the record says")
        P = P["P"][use[w][1]].cuda()
        e = [i for i in range(16) for _ in range(SETS)]
        y = bench(lambda lo, hi: c.bind(P[e[lo:hi]]), len(e), sets=[s for _ in range(16) for s in range(SETS)])
        F.FAST["on"] = False                                                                 # as in all other comparisons of trainers
        x[w] = {"as improver": np.reshape((np.array(y["young"]) + np.array(y["mature"])) / 2, (16, SETS)), "as trainer": in_blocks(judged(c.bind(P), conditions()[0]["home"], dev, ["common"] * 16, B, "size improver"))}
        F.FAST["on"] = True
        print(w, {k: round(float(v.mean()), 4) for k, v in x[w].items()}, round(time.time() - t0), "s", flush=True)
    out = {"on fresh recipients and problems": again(x), "conditional on the bench that picked": first}
    print(json.dumps(out, indent=1))
    RD.save("size_improver", dict(cells={w: {k: d[k] for k in ("width", "total_updates", "wall_s", "made_by")} for w, d in recs.items()}, rows=recs[48]["rows"], picks={w: [l, list(map(int, i))] for w, (l, i) in use.items()},
                                  marks={w: d["marks"] for w, d in recs.items()}, recipients=who, blocks={w: {k: v.round(5).tolist() for k, v in y.items()} for w, y in x.items()}, reading=out, updates=F.MADE[0], complete=True))


if __name__ == "__main__":
    improver_main() if "improver" in sys.argv else main()
