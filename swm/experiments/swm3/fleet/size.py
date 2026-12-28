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
from learn import judge_rows, mark
from prepare_marked import seals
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


def same_pick(rows, stored, again):
    """The scores that picked, given again by the stored weights: each row must be its own nearest one, and the new scores must pick the same step size (R000024/F70: small shifts that leave every row
    its own nearest can still exchange the two means). The first choice stays; if the second differs, it is called unresolved."""
    a, b = np.array(again, float), np.array(stored, float)
    if not np.allclose(a, b, atol=2e-3) or (np.abs(a[:, None] - b[None]).max(2).argmin(1) != np.arange(len(b))).any():
        raise SystemExit("the scores that pick are not those of these weights")
    mean = lambda x: {str(l): round(float(np.mean([x[i].mean() for i, r in enumerate(rows) if r[1] == l])), 6) for l in RATES}
    first, second = pick(rows, stored)[0], pick(rows, again)[0]
    return {"means that picked": mean(b), "means given again": mean(a), "picked": first, "would pick now": second, "verified": first == second}


def with_selection(reading, selection):
    """No sentence about width 48 or the 256 steps rests on an arm whose step size is not picked again."""
    bad = [k for k, x in selection.items() if not x["verified"]]
    for part, arms in (("width 48", ("48", *LARGER)), ("256 steps", ("48", "48, 1024 steps"))):
        hit = [k for k in bad if k in arms]
        if part in reading and hit:
            reading[part] = dict(reading[part], **{k: "OPEN" for k in ("as written first, ceiling 0.010", "within 0.005")}, better=[], unresolved=f"the step size of {', '.join(hit)} is not picked again by the same weights", **{"before this check": reading[part]})
    hit = [k for k in bad if k in ("48", "384")]
    if "holds beyond 256 steps" in reading and hit:                                          # the comparison of growth rests on these two picks and on no other (R000025/F73)
        reading["before this check, growth"] = {k: reading.pop(k) for k in ("384 still improves faster than 48", "holds beyond 256 steps")}
        reading["384 still improves faster than 48"], reading["holds beyond 256 steps"] = "OPEN", f"OPEN: the step size of {', '.join(hit)} is not picked again by the same weights"
    return reading


def growth_of(near, rows, planned):
    return [float(np.mean(near[planned // 2][i]) - np.mean(near[planned][i])) for i in rows]


def rebuilt(near):
    """(step size, growth in the order of seeds) from the published rows alone."""
    lr, at = pick([[True, l, s] for l, s, _, _ in near], [end for *_, end in near])
    return lr, [float(np.mean(near[i][2]) - np.mean(near[i][3])) for i in at[lr]]


def main():
    home, dev, loss, means, growth, about, grid, selection, t0 = conditions()[0]["home"], PO.Pool("develop"), {}, {}, {}, {}, {}, {}, time.time()
    near_pool = PO.Pool("near")
    near_digest = near_pool.digest
    for k, (w, tag) in ARMS.items():
        p = f"{RD.RUNS}/learn_wide_{w}_{tag}.json"
        if not os.path.exists(p):
            continue
        j = json.load(open(p))
        planned = 1024 if tag == "caplong" else 256
        if j["planned"] == planned and str(planned) not in j["curve"]:
            print(k, "still practises, left out", flush=True)
            continue
        d = RD.load(f"learn_wide_{w}_{tag}")
        lr, at, near = checked(j, d, planned)
        if j["width"] != w or j["pools"] != {"near": near_digest, "develop": dev.digest}:
            raise SystemExit(f"{tag}: another width or other pools")
        grid[k] = [[l, s, near[planned // 2][i], near[planned][i]] for i, (_, l, s) in enumerate(j["rows"])]      # the stored scores themselves: a rounded mean can pick another step size (R000022/F66)
        if rebuilt(grid[k]) != (lr, growth_of(near, at[lr], planned)):
            raise SystemExit(f"{tag}: picks cannot be recovered from what is published")
        c = F.Controller(w, write=True)
        F.FAST.update(on=True, again=True)                                                   # as when they were scored
        again = judge_rows(c, d["P"].cuda(), F.sight([True] * 32, c.nf, "cuda"), {"near": near_pool}, "wide")["near"]
        F.FAST["on"] = False
        selection[k] = same_pick(j["rows"], near[planned], again)
        run = lambda x: np.concatenate([judged(c.bind(y), home, dev, ["common"] * len(y), B, "size") for y in x[at[lr]].cuda().split(max(1, AT_ONCE // (1 if w < 192 else 4)))])
        loss[k], means[k] = run(d["P"]), run(d["mean"])
        growth[k] = growth_of(near, at[lr], planned)
        about[k] = dict(tag=tag, step_size=lr, numbers=j["params"], failed=int((loss[k].mean(1) > 0.9).sum()), practice_updates=j["target_steps"], wall_s=j["wall_s"], made_by=j["made_by"], practice=j["practice"], learned_by=j["learned_by"])
        print(k, about[k], round(float(loss[k].mean()), 4), "running mean", round(float(means[k].mean()), 4), round(time.time() - t0), "s", flush=True)
    if len({(x["practice"], x["learned_by"], x["made_by"]) for x in about.values()}) != 1:
        raise SystemExit("other practice problems, another engine or another learning program among the arms")
    x = {k: in_blocks(v) for k, v in loss.items()}
    out = {"last weights": with_selection(read(x, growth), selection), "selection": selection, "running means, for information": {"loss": {k: round(float(v.mean()), 4) for k, v in means.items()}, "gain over width 48": {k: cross(in_blocks(means["48"]) - in_blocks(v)) for k, v in means.items() if k != "48"}}}
    print(json.dumps(out, indent=1))
    RD.save("size", dict(cells=about, seeds=list(range(16)), loss={k: v.round(5).tolist() for k, v in loss.items()}, loss_mean={k: v.round(5).tolist() for k, v in means.items()}, growth=growth, near=grid, near_is="[step size, seed, the four scores on near at half of the practice, the four at its end]", reading=out, updates=F.MADE[0], complete=len(loss) == len(ARMS)))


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


G30 = {"deep": 0.5, "family": "wide", "planned": 512, "end": 0.0, "untrained": 0.5, "curved": 0.0, "write": False, "each": 2, "length": 16, "broad": [], "early": True, "guard": [0.3, 0.1], "along": 10.0, "start": 5e-3, "recipient_B": 8}


def arguments(a):
    """Positional ones in their order, named ones as numbers in any order."""
    return [x for x in a if "=" not in x], {k: float(v) for k, v in (x.split("=") for x in a if "=" in x)}


def labelled(w, d, m, P):
    """The record of an improver study against the constants of ledger G30, and its weights against the digests that the preparing process wrote down with step size and seed (R000022/F65).
    -> rows of the weights in the order of the record's rows."""
    wrong = {k: d.get(k) for k, v in G30.items() if d.get(k) != v}
    if wrong or d["width"] != w or "512" not in d["marks"]:
        raise SystemExit(f"width {w}: not the registered recipe {wrong}")
    if arguments(m["arguments"]) != arguments(f"icap{w} wide {w} 0.5 512 3e-3,1e-2 300 end=0 untrained=0.5 each=2".split()) or not m.get("process") or m["process"] != d.get("process"):
        raise SystemExit(f"width {w}: not prepared with the registered arguments, or the notes are of another process")      # one argument more starts from stored weights (R000024/F71)
    lab = [tuple(r) for r in m["rows"]]
    if P["a"] != 512 or len(set(lab)) != len(lab) or sorted(lab) != sorted(map(tuple, d["rows"])):
        raise SystemExit(f"width {w}: not finished, or other labels than the record")
    now = [mark(x) for x in P["P"]]
    if lab != [tuple(r) for r in d["rows"]] or now != m["marks"]["512"]:
        raise SystemExit(f"width {w}: other weights, or another order of them, than were labelled")
    for a in ("384", "512"):                                                                 # the scores that pick and those that are read belong to these very weights (R000023/F69)
        if m["seals"].get(a) != seals(d["rows"], m["marks"][a], d["marks"][a]):
            raise SystemExit(f"width {w}: the scores of step {a} are not those that were given to these improvers")
    return now


def identities(bench):
    """Ordered recipients [set][place] and the keys their practice and judging problems are drawn with."""
    return {"recipients": [[mark(r) for r in s] for s in bench.rec], "practice keys": [[str(bench.salt), s, i] for s in range(len(bench.rec)) for i in range(4)], "judging keys": [[str(bench.salt), s] for s in range(len(bench.rec))], "judged on": bench.dev.digest}


def same_bench(now, noted):
    """The bench that is rebuilt here is the one every preparing process had when it gave its scores."""
    want = {"salt": now["judging keys"][0][0], "judged on": now["judged on"], "recipients": now["recipients"]}
    if any(n != want for n in noted):
        raise SystemExit("an improver was picked on other recipients or problems than those shown here")


def new_keys(a, b):
    f = lambda x: {json.dumps(k) for n in ("practice keys", "judging keys") for k in x[n]}
    if f(a) & f(b):
        raise SystemExit("draw keys of the bench that picked are used again")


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
    weights = {w: RD.load(f"prepare_icap{w}") for w in IMPROVERS}
    notes = {w: json.load(open(f"{RD.RUNS}/prepare_icap{w}_marks.json")) for w in IMPROVERS}
    who = {w: labelled(w, d, notes[w], weights[w]) for w, d in recs.items()}
    if len({(d["made_by"], json.dumps(d["rows"])) for d in recs.values()}) != 1:
        raise SystemExit("different engines, or rows in another order")
    use = picked(recs)
    RD.save("size_improver_picks", {"picks": {w: [l, list(map(int, i))] for w, (l, i) in use.items()}, "made before": "anything of the second bench"})
    first = improvers(recs)
    print("conditional on the first bench", json.dumps(first), flush=True)
    practice, near, dev = PO.Pool("practice"), PO.Pool("near"), PO.Pool("develop")
    was, bench = Bench("wide", practice, near), Bench("wide", practice, dev, salt="search")
    apart(was.rec, bench.rec)
    ids = {"bench that picked": identities(was), "second bench": identities(bench)}
    new_keys(*ids.values())
    same_bench(ids["bench that picked"], [n["bench"] for n in notes.values()])
    x = {}
    for w, d in recs.items():
        c, P = editor(w), weights[w]
        if not np.allclose(networks(c.bind(P["P"].cuda()), 32, near, "wide"), d["marks"]["512"]["networks"], atol=1e-4):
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
                                  marks={w: d["marks"] for w, d in recs.items()}, weights=who, benches=ids, blocks={w: {k: v.round(5).tolist() for k, v in y.items()} for w, y in x.items()}, reading=out, updates=F.MADE[0], complete=True))


if __name__ == "__main__":
    improver_main() if "improver" in sys.argv else main()
