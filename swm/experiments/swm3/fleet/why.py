"""Why was seeing the training worth 0.023 in one unfamiliar condition and not in the other? (ledger G18, G21; design corrected after R000015) Development: pairs of frozen researchers (one saw
every training, the other none) on tables and kinds of functions of the development pool. Three explanations that exclude parts of each other, with rules written before the run:
 1 ingredients   the changed condition with one of its five changes taken back at a time. An ingredient CARRIES the worth if taking it back leaves less than half (interval).
 2 one number    whoever never saw a training gets the best constant factor on its step size for the condition (of FACTORS, picked on other problems, one for all pairs); the seeing one too.
                 ONE NUMBER EXPLAINS IT if what seeing is worth against the factored sightless is below half of the original worth (interval); refuted if above half.
 3 rescue        share of the worth that comes from problems where the sightless one ends above the start (loss > 1). RESCUE EXPLAINS IT if the worth on all other problems is below half.
Paired draws: all conditions go by one name, so a condition changes only what it names: same problems, rows, networks and start scales wherever the number of layers allows it. Six settings
each (two depths, three lengths), cell by cell matched: a change taken back takes the practised depths or lengths in the same places. Uncertainty: researchers and blocks of problems
together (``cross``), because all researchers meet the same problems. The factor multiplies the decoded step size, also where the coordinate is at its limit.
python why.py [BLIND_TAG SEEING_TAG STEP_SIZE [family=FAMILY_PRACTISED] [name=NAME] [only=CONDITION,..] [grid=1]]
Researchers that write their own update function are recognised by their record; the factor multiplies their whole update.
grid: nine AdamW step sizes on the same problems, too, for the comparison with the best of them in hindsight."""
import contextlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
from scipy import stats

from confirm2 import CONDITIONS as LOOK
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R

FACTORS = (0.06, 0.1, 0.18, 0.3, 0.55, 1.0, 1.8, 3.0)
B, BLOCKS, TUNE, TUNED_ON = 64, 16, 32, 16                                                   # problems per setting in judging, blocks they form, problems per setting and pairs that pick factors
AT_ONCE = 12
GRID = (1e-4, 3e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 2e-2, 5e-2)
DEPTHS, LENGTHS = {"home": (2, 3), "changed": (4, 5), "other": (1, 2)}, {"home": (32, 48, 64), "changed": (128, 160, 192), "other": (96, 160, 256)}


@contextlib.contextmanager
def rate(factor):
    """All step sizes that are decoded inside are ``factor`` times what the researcher wrote."""
    usual = F.decode

    def decode(z, lay, T):
        c = usual(z, lay, T)
        c["lr"] = c["lr"] + math.log(factor)                                                 # decoded as a natural logarithm
        return c
    F.decode = decode
    try:
        yield
    finally:
        F.decode = usual


def cross(D):
    """[researchers, blocks of problems] -> mean and 95% interval for other researchers AND other problems: crossed random effects, degrees of freedom of the smaller side."""
    D = np.asarray(D, float)
    s, k = D.shape
    m, r, c = D.mean(), D.mean(1), D.mean(0)
    e = ((D - r[:, None] - c[None] + m) ** 2).sum() / ((s - 1) * (k - 1))
    v = max(r.var(ddof=1) / s + c.var(ddof=1) / k - e / (s * k), r.var(ddof=1) / s, c.var(ddof=1) / k)
    h = stats.t.ppf(0.975, min(s, k) - 1) * v ** 0.5
    return [round(float(x), 4) for x in (m, m - h, m + h)]


def interval(d):
    """Over units alone."""
    d = np.asarray(d, float)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return [round(float(x), 4) for x in (d.mean(), d.mean() - h, d.mean() + h)]


def blocks(x):
    """[researchers, settings x problems] -> [researchers, BLOCKS]; a block has the same places in every setting, hence the same problems in every condition."""
    x = np.asarray(x, float)
    return x.reshape(len(x), -1, BLOCKS).mean(1)


def half(rest, whole):
    """Is what is left below or above half of the whole?"""
    d = cross(np.asarray(rest) - np.asarray(whole) / 2)
    return {"left": cross(rest), "whole": cross(whole), "left minus half of the whole": d, "reading": "below half" if d[2] < 0 else "above half" if d[1] > 0 else "open"}


def read(loss):
    """``loss``: {condition: {arm: [researchers, problems]}} -> the three answers, as far as the conditions are there."""
    A = {c: {k: np.array(v, float) for k, v in x.items()} for c, x in loss.items()}
    w = {c: x["never saw any"] - x["sees"] for c, x in A.items()}
    out = {"worth of seeing": {c: cross(blocks(v)) for c, v in w.items()}, "ingredients": {}, "one number": {}, "rescue": {}}
    for c in w:
        if c.startswith("without ") and "changed" in w:
            out["ingredients"][c] = half(blocks(w[c]), blocks(w["changed"]))
    for c, x in A.items():
        rest, bad = x["never saw any, factored"] - x["sees"], x["never saw any"] > 1
        out["one number"][c] = {**half(blocks(rest), blocks(w[c])), "both factored": cross(blocks(x["never saw any, factored"] - x["sees, factored"]))}
        out["rescue"][c] = {**half(blocks(w[c] * ~bad), blocks(w[c])), "problems where the sightless ends above the start": round(float(bad.mean()), 4), "... the seeing": round(float((x["sees"] > 1).mean()), 4)}
    return out


def conditions():
    """{name: (family, six settings)} and the names of the five changes."""
    home, new = dict(LOOK["home"]), dict(LOOK["changed"])
    cells = lambda d, t: [(l, n) for l in DEPTHS[d] for n in LENGTHS[t]]
    fam, parts = {c: (dict(LOOK[c]), cells(c, c)) for c in ("home", "changed", "other")}, [k for k in new if new[k] != home[k]]
    for k in parts:
        fam[f"without {k}"] = (dict(new, **{k: home[k]}), cells("home" if k == "layers" else "changed", "home" if k == "T" else "changed"))
    fam["noise and scaling alone"] = (dict(home, mb=new["mb"], scale=new["scale"]), cells("home", "home"))
    return fam, parts


def judged(who, cond, pool, streams, b, name, factor=1.0):
    """[rows, settings x problems]. Every condition goes by the name ``why``; the settings come from ``cond``."""
    F.FAMILY["why"], grid = cond
    with rate(factor):
        return RC.evaluate(who, pool, streams, "why", B=b, name=name, raw=True, grid=grid)[0].flatten(1).cpu().numpy()


def course(fam, judge, adamw, save, say=print, old=None):
    """All conditions, one after the other; those of ``old``, an unfinished record of the same comparison, are taken over. ``judge(arm, factor, condition, for picking?)`` -> [researchers, problems]."""
    loss, picked, curve, grid = ({c: v for c, v in (old or {}).get(k, {}).items() if c.split(": ")[0] in fam} for k in ("loss", "picked", "curve", "adamw"))
    for cond in fam:
        if cond in loss:
            continue
        for arm in ("sees", "never saw any"):
            curve[f"{cond}: {arm}"] = [float(judge(arm, f, cond, True).mean()) for f in FACTORS]
            picked[f"{cond}: {arm}"] = FACTORS[int(np.argmin(curve[f"{cond}: {arm}"]))]
        now = {}
        for arm in ("sees", "never saw any"):
            f = picked[f"{cond}: {arm}"]
            now[arm] = judge(arm, 1.0, cond, False).round(5).tolist()
            now[arm + ", factored"] = now[arm] if f == 1.0 else judge(arm, f, cond, False).round(5).tolist()
        loss[cond] = now
        if adamw:
            grid[cond] = {str(x): adamw(x, cond) for x in GRID}
        r = read(loss)
        say(cond, {k: round(float(np.mean(v)), 4) for k, v in now.items()}, "factors", [picked[f"{cond}: {a}"] for a in ("sees", "never saw any")], "worth", r["worth of seeing"][cond], "with one number", r["one number"][cond]["left"], "of the ingredient", r["ingredients"].get(cond, {}).get("reading"))
        save(dict(curve=curve, picked=picked, loss=loss, adamw=grid, complete=False))
    out = read(loss)
    if grid:
        best = {c: min((float(np.mean(v)), x) for x, v in g.items()) for c, g in grid.items()}
        out["lead over the best AdamW in hindsight"] = {c: dict(step_size=best[c][1], loss=round(best[c][0], 4), **{a: cross(blocks(np.array(grid[c][best[c][1]])[None] - np.array(x))) for a, x in loss[c].items()}) for c in loss}
    save(dict(curve=curve, picked=picked, loss=loss, adamw=grid, reading=out, complete=True))
    return out


if __name__ == "__main__":
    opt = dict(x.split("=", 1) for x in sys.argv if "=" in x)
    sys.argv = [x for x in sys.argv if "=" not in x]
    practised, name = opt.get("family", "wide"), opt.get("name", "why")
    blind, tag, lr = sys.argv[1:4] if len(sys.argv) > 3 else ("48_confblind", "48_conf", "1e-2")
    t0, (fam, parts) = time.time(), conditions()
    fam = {k: v for k, v in fam.items() if k in opt.get("only", ",".join(fam)).split(",")}
    who, forms = {}, {}
    for arm, t, sees in (("sees", tag, True), ("never saw any", blind, False)):
        j, d = json.load(open(f"{RD.RUNS}/learn_{practised}_{t}.json")), RD.load(f"learn_{practised}_{t}")
        rows = sorted((r[2], i) for i, r in enumerate(j["rows"]) if abs(r[1] - float(lr)) < 1e-9 and bool(r[0]) == sees)
        forms[arm] = F.Controller(j["width"], write=int(j.get("write") or 12) > 12)
        who[arm] = ([s for s, _ in rows], d["P"][[i for _, i in rows]].cuda())
    if who["sees"][0] != who["never saw any"][0]:
        raise SystemExit("not pairs of the same seeds")
    near, dev, at_once = PO.Pool("near"), PO.Pool("develop"), AT_ONCE if forms["sees"].out == 12 else AT_ONCE // 2
    if forms["sees"].out != forms["never saw any"].out:
        raise SystemExit("one writes an update function and the other does not")

    def judge(arm, factor, cond, picking):
        out, c = [], forms[arm]
        for x in who[arm][1][:TUNED_ON if picking else None].split(at_once):
            w = c.bind(x, F.sight([False] * len(x), c.nf, "cuda") if arm != "sees" else None)
            out.append(judged(w, fam[cond], near if picking else dev, ["common"] * len(x), TUNE if picking else B, "why pick" if picking else "why", factor))
        return np.concatenate(out)

    def adamw(x, cond):
        return judged(F.fixed(R.inverse(lr=x, wd=1e-4).cuda()[None].expand(2, -1)), fam[cond], dev, ["common"] * 2, B, "why")[0].round(5).tolist()
    about = dict(practised=practised, tags=[blind, tag], seeds=who["sees"][0], conditions={k: list(v) for k, v in fam.items()}, changed=parts, factors=FACTORS, blocks=BLOCKS)
    old = None
    if os.path.exists(p := f"{RD.RUNS}/{name}.json"):
        d, me = json.load(open(p)), json.loads(json.dumps(about))
        if not d.get("complete") and all(d.get(k) == me[k] for k in ("practised", "tags", "seeds", "factors", "blocks")) and all(me["conditions"].get(c) == d["conditions"][c] for c in d["loss"]) and bool(d["adamw"]) == bool(opt.get("grid")):
            old = d
            print("goes on after", list(d["loss"]), flush=True)
    print(json.dumps(course(fam, judge, adamw if opt.get("grid") else None, old=old, save=lambda x: RD.save(name, dict(about, **x, updates=F.MADE[0], wall_s=round(time.time() - t0))), say=lambda *a: print(*a, round(time.time() - t0), "s", flush=True)), indent=1), flush=True)
