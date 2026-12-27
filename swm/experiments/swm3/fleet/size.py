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
python size.py"""
import json
import os
import time

import numpy as np
from scipy import stats
from why import AT_ONCE, B, conditions, judged
from why import blocks as in_blocks

from swm2.fleet import engine as F, pool as PO, records as RD

ARMS = {"12": (12, "cap12"), "24": (24, "cap24"), "48": (48, "cap48"), "96": (96, "cap96"), "192": (192, "cap192"), "384": (384, "cap384"), "48, 1024 steps": (48, "caplong")}
LARGER, MARGIN, CEILING = ("96", "192", "384"), 0.005, 0.010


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


def main():
    home, dev, loss, means, growth, about, t0 = conditions()[0]["home"], PO.Pool("develop"), {}, {}, {}, {}, time.time()
    for k, (w, tag) in ARMS.items():
        p = f"{RD.RUNS}/learn_wide_{w}_{tag}.json"
        if not os.path.exists(p):
            continue
        j, d = json.load(open(p)), RD.load(f"learn_wide_{w}_{tag}")
        if d["a"] != j["planned"] or j["planned"] != (1024 if tag == "caplong" else 256) or tuple(j["guard"]) != (0.3, 0.1) or j["form"] != "function" or not all(r[0] for r in j["rows"]):
            raise SystemExit(f"{tag}: not finished, or not the researchers of this comparison")
        near = {a: c["last"]["near"] if "last" in c else c["near"] for a, c in j["curve"].items()}
        lr, at = pick(j["rows"], near[str(j["planned"])])
        if [j["rows"][i][2] for i in at[lr]] != list(range(16)):
            raise SystemExit(f"{tag}: other seeds")
        c = F.Controller(w, write=True)
        run = lambda x: np.concatenate([judged(c.bind(y), home, dev, ["common"] * len(y), B, "size") for y in x[at[lr]].cuda().split(max(1, AT_ONCE // (1 if w < 192 else 4)))])
        loss[k], means[k] = run(d["P"]), run(d["mean"])
        growth[k] = [float(np.mean(near["128"][i]) - np.mean(near["256"][i])) for i in at[lr]] if "256" in near else None
        about[k] = dict(tag=tag, step_size=lr, numbers=j["params"], failed=int((loss[k].mean(1) > 0.9).sum()), practice_updates=j["target_steps"], wall_s=j["wall_s"], made_by=j["made_by"], practice=j["practice"], learned_by=j["learned_by"])
        print(k, about[k], round(float(loss[k].mean()), 4), "running mean", round(float(means[k].mean()), 4), round(time.time() - t0), "s", flush=True)
    if len({(x["practice"], x["learned_by"]) for x in about.values()}) != 1:
        raise SystemExit("other practice problems or another learning program among the arms")
    x = {k: in_blocks(v) for k, v in loss.items()}
    out = {"last weights": read(x, growth), "running means, for information": {"loss": {k: round(float(v.mean()), 4) for k, v in means.items()}, "gain over width 48": {k: cross(in_blocks(means["48"]) - in_blocks(v)) for k, v in means.items() if k != "48"}}}
    print(json.dumps(out, indent=1))
    RD.save("size", dict(cells=about, seeds=list(range(16)), loss={k: v.round(5).tolist() for k, v in loss.items()}, loss_mean={k: v.round(5).tolist() for k, v in means.items()}, growth=growth, reading=out, updates=F.MADE[0], complete=len(loss) == len(ARMS)))


if __name__ == "__main__":
    main()
