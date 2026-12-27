"""Why was seeing the training worth 0.023 in one unfamiliar condition and not in the other? (ledger G18) Development: the 64 pairs of the first confirmation (one saw every training, the
other none), frozen, on tables and kinds of functions of the development pool. Three explanations that exclude parts of each other, with rules written before the run:
 1 ingredients   the changed condition with one of its five changes taken back at a time, and with noise and bad scaling alone. An ingredient CARRIES the worth if taking it back halves it
                 at least (interval of the loss of worth, over pairs, above half of the whole).
 2 one number    whoever never saw a training gets the best constant factor on its step size for the condition (of FACTORS, picked on other problems, for all pairs together); the seeing
                 one too. ONE NUMBER EXPLAINS IT if what seeing is worth against the factored sightless is below half of the original worth (interval over pairs); refuted if above half.
 3 rescue        share of the worth that comes from problems where the sightless one ends above the start (loss > 1). RESCUE EXPLAINS IT if the worth on all other problems is below half.
python why.py [BLIND_TAG SEEING_TAG STEP_SIZE [family=FAMILY_PRACTISED] [name=NAME] [only=CONDITION,..] [grid=1]]
grid: nine AdamW step sizes on the same problems, too, for the comparison with the best of them in hindsight."""
import json
import math
import sys
import time

import numpy as np
import torch
from scipy import stats

from confirm2 import CONDITIONS as LOOK
from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
from swm2.investigation import rule as R

FACTORS = (0.06, 0.1, 0.18, 0.3, 0.55, 1.0, 1.8, 3.0)
SETS, B, TUNE, TUNED_ON = 4, 64, 32, 16                                                      # problems per set in judging and in picking factors; pairs that pick factors
AT_ONCE = 12
GRID = (1e-4, 3e-4, 1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 2e-2, 5e-2)


class Scaled:
    """The same researcher with all its step sizes times ``factor`` (coordinate 0 of a rule is the natural logarithm of the step size / 2.6)."""

    def __init__(self, who, factor):
        self.who, self.d = who, math.log(factor) / 2.6
        self.early = getattr(who, "early", False)

    def __call__(self, f, h=None):
        r, h = self.who(f, h)
        return torch.cat([r[..., :1] + self.d, r[..., 1:]], -1), h


def interval(d):
    d = np.asarray(d, float)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return [round(float(x), 4) for x in (d.mean(), d.mean() - h, d.mean() + h)]


def half(rest, whole):
    """Is what is left below or above half of the whole? Paired over units."""
    m, lo, hi = interval(np.asarray(rest) - np.asarray(whole) / 2)
    return {"left": interval(rest), "whole": interval(whole), "left minus half of the whole": [m, lo, hi], "reading": "below half" if hi < 0 else "above half" if lo > 0 else "open"}


def read(loss):
    """``loss``: {condition: {arm: [pairs, problems]}} -> the three answers."""
    w = {c: np.array(x["never saw any"]) - np.array(x["sees"]) for c, x in loss.items()}
    out = {"worth of seeing": {c: interval(v.mean(1)) for c, v in w.items()}, "ingredients": {}, "one number": {}, "rescue": {}}
    for c in w:
        if c.startswith("without "):
            out["ingredients"][c] = half(w[c].mean(1), w["changed"].mean(1))
    for c, x in loss.items():
        rest = np.array(x["never saw any, factored"]) - np.array(x["sees"])
        out["one number"][c] = {**half(rest.mean(1), w[c].mean(1)), "both factored": interval((np.array(x["never saw any, factored"]) - np.array(x["sees, factored"])).mean(1))}
        bad = np.array(x["never saw any"]) > 1
        out["rescue"][c] = {**half((w[c] * ~bad).mean(1), w[c].mean(1)), "problems where the sightless ends above the start": round(float(bad.mean()), 4), "... the seeing": round(float((np.array(x["sees"]) > 1).mean()), 4)}
    return out


def conditions():
    """The families of the registered look, and the changed one with one change taken back."""
    fam = {c: dict(v) for c, v in LOOK.items()}
    home, new = fam["home"], fam["changed"]
    parts = [k for k in new if new[k] != home.get(k)]
    fam.update({f"without {k}": dict(new, **{k: home[k]}) for k in parts})
    fam["noise and scaling alone"] = dict(home, mb=new["mb"], scale=new["scale"])
    return fam, parts


if __name__ == "__main__":
    opt = dict(x.split("=", 1) for x in sys.argv if "=" in x)
    sys.argv = [x for x in sys.argv if "=" not in x]
    practised, name = opt.get("family", "wide"), opt.get("name", "why")
    blind, tag, lr = sys.argv[1:4] if len(sys.argv) > 3 else ("48_confblind", "48_conf", "1e-2")
    t0, made = time.time(), F.MADE[0]
    fam, parts = conditions()
    fam = {k: v for k, v in fam.items() if k in opt.get("only", ",".join(fam)).split(",")}
    F.FAMILY.update({"why " + k: v for k, v in fam.items()})
    who = {}
    for arm, t, sees in (("sees", tag, True), ("never saw any", blind, False)):
        j, d = json.load(open(f"{RD.RUNS}/learn_{practised}_{t}.json")), RD.load(f"learn_{practised}_{t}")
        rows = sorted((r[2], i) for i, r in enumerate(j["rows"]) if abs(r[1] - float(lr)) < 1e-9 and bool(r[0]) == sees)
        who[arm] = ([s for s, _ in rows], d["P"][[i for _, i in rows]].cuda())
    if who["sees"][0] != who["never saw any"][0]:
        raise SystemExit("not pairs of the same seeds")
    c, near, dev, n = F.Controller(48), PO.Pool("near"), PO.Pool("develop"), len(who["sees"][0])

    def judge(arm, factor, cond, pool, rows, b, name):
        th, out = who[arm][1][rows], []
        for x in th.split(AT_ONCE):
            w = c.bind(x, F.sight([False] * len(x), c.nf, "cuda") if arm != "sees" else None)
            out.append(RC.evaluate(Scaled(w, factor), pool, ["common"] * len(x), "why " + cond, SETS, b, name=name, raw=True)[0].flatten(1).cpu().numpy())
        return np.concatenate(out)
    loss, picked, curve, adamw = {}, {}, {}, {}
    for cond in fam:
        if opt.get("grid"):
            z = lambda x: F.fixed(R.inverse(lr=x, wd=1e-4).cuda()[None].expand(2, -1))
            adamw[cond] = {str(x): RC.evaluate(z(x), dev, ["common"] * 2, "why " + cond, SETS, B, name="why", raw=True)[0][0].flatten().cpu().numpy().round(5).tolist() for x in GRID}
        for arm in who:
            curve[f"{cond}: {arm}"] = [float(judge(arm, f, cond, near, slice(0, TUNED_ON), TUNE, "why pick").mean()) for f in FACTORS]
            picked[f"{cond}: {arm}"] = FACTORS[int(np.argmin(curve[f"{cond}: {arm}"]))]
        loss[cond] = {}
        for arm in who:
            for label, f in ((arm, 1.0), (arm + ", factored", picked[f"{cond}: {arm}"])):
                loss[cond][label] = loss[cond][arm] if f == 1.0 and label != arm else judge(arm, f, cond, dev, slice(0, n), B, "why").round(5).tolist()
        now = read({k: v for k, v in loss.items() if k == cond})
        print(cond, {k: round(float(np.mean(v)), 4) for k, v in loss[cond].items()}, "factors", [picked[f"{cond}: {a}"] for a in who], "worth", now["worth of seeing"][cond], "with one number", now["one number"][cond]["left"], round(time.time() - t0), "s", flush=True)
        RD.save(name, dict(practised=practised, tags=[blind, tag], adamw=adamw, seeds=who["sees"][0], families=fam, changed=parts, factors=FACTORS, curve=curve, picked=picked, loss=loss, updates=F.MADE[0] - made, complete=False))
    out = read(loss)
    if adamw:
        best = {c: min(((float(np.mean(v)), x) for x, v in g.items())) for c, g in adamw.items()}
        out["lead over the best AdamW in hindsight"] = {c: dict(step_size=best[c][1], loss=round(best[c][0], 4), **{a: interval(best[c][0] - np.mean(x, 1)) for a, x in loss[c].items()}) for c in loss}
    RD.save(name, dict(practised=practised, tags=[blind, tag], adamw=adamw, seeds=who["sees"][0], families=fam, changed=parts, factors=FACTORS, curve=curve, picked=picked, loss=loss, reading=out, updates=F.MADE[0] - made, complete=True, wall_s=round(time.time() - t0)))
    print(json.dumps(out, indent=1), flush=True)
