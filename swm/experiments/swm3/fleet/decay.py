"""Is what practice invented only a stronger pull of the weights to zero? (ledger G24.) Researchers that write their own function add about 0.6 gradient/sqrt(v) + 0.4 weight/rms(weights) to the
update (inside.py). People gave AdamW a decay of 1e-4 as opponent, and the 12 numbers one of at most 0.325. Here fixed rules get the same two terms with constant strengths:
 u = rule + a g/sqrt(v) + b P/rms(P) + c P       (added inside the update, so times the rule's step size, on weight matrices only, like the decay of the 12 numbers)
Bases: AdamW with nine step sizes, and the searched rule with its step sizes times 0.3, 0.55, 1, 1.8. Every base meets every strength of one term, and both terms together. Chosen on pool ``near``,
judged on pool ``develop``, on the very problems, start weights and minibatches on which why_written and why3 judged researchers. Three conditions. Development. In the two conditions with longer
trainings, a quarter of the problems picks and only the picked rules are judged on ``develop`` (since 20:03 UTC, before a number of theirs was seen: a seventh of the cost).
RULES, fixed before the run (home): THE TERMS EXPLAIN IT (called DECAY EXPLAINS IT until R000018/F54; the best rule may have the gradient term too, factorial.py separates them) if the best fixed rule with decay (chosen on near) wins back more than half of the lead that written functions (48_writeblind, never saw any)
have over the searched rule: interval of (lead won back minus half of the lead) above 0, crossed over researchers and blocks of problems; NOT if below 0; else open.
python decay.py            python decay.py search    (afterwards: a search over all 15 numbers, the opponent of the third look)"""
import contextlib
import json
import os
import sys
import time

import numpy as np
import torch
from why import B, GRID, conditions, cross, judged
from why import blocks as in_blocks

from swm2.fleet import engine as F, pool as PO, records as RD
from swm2.investigation import rule as R

PULL = (0.03, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2)
AT_ONCE = 16


def candidates(searched):
    """[(name of the family, 12 numbers, a, b, c)]. Families: base alone, with plain decay, with decay relative to the size of the weights, and with the gradient term as well."""
    base = [("AdamW", R.inverse(lr=x, wd=1e-4)) for x in GRID] + [("searched", torch.tensor(searched, dtype=torch.float32) + torch.eye(12)[0] * (np.log(f) / 2.6)) for f in (0.3, 0.55, 1.0, 1.8)]
    out = [(n, z, 0.0, 0.0, 0.0) for n, z in base]
    out += [(f"{n} + plain decay", z, 0.0, 0.0, 3 * x) for n, z in base for x in PULL]
    out += [(f"{n} + relative decay", z, 0.0, x, 0.0) for n, z in base for x in PULL]
    return out + [(f"{n} + gradient + relative decay", z, 0.6, x, 0.0) for n, z in base for x in PULL[1:6]]


def added(x, size, spread, g, mh, vh, a, P, scale, s):
    """In place of a written function: x holds the three strengths."""
    w = spread(x[..., 0]), spread(x[..., 1]), spread(x[..., 2])
    return w[0] * g / torch.sqrt(vh) + w[1] * P / (scale + 1e-3) + w[2] * P, s


class Terms:
    """Rules of 12 numbers with three more strengths [R, 15]; the terms act on weights and leave biases alone."""

    early = False

    def __init__(self, z):
        self.z = z

    def __call__(self, f, h=None):
        x = self.z.repeat_interleave(f.shape[0] // len(self.z), 0)[:, None].expand(-1, f.shape[1], -1)
        return torch.cat([x[..., :12], x[..., 12:] * f[..., 2:3]], -1), h                    # feature 2: is this tensor a weight matrix


@contextlib.contextmanager
def terms():
    """Inside, the numbers after the first twelve are strengths of the three terms, not weights of a written function."""
    usual, F.apply_written = F.apply_written, added
    try:
        yield
    finally:
        F.apply_written = usual


def losses(rules, cond, pool, name, b=B):
    z = torch.stack([torch.cat([z, torch.tensor([a, b, c])]) for _, z, a, b, c in rules]).cuda()
    with terms():
        return np.concatenate([judged(Terms(x), cond, pool, ["common"] * len(x), b, name) for x in z.split(AT_ONCE)])


def picked(rows, near):
    """{family: its best candidate on near}."""
    near, rows = np.asarray(near, float).mean(1), np.array(rows)
    return {f: int((i := np.flatnonzero(rows == f))[near[i].argmin()]) for f in dict.fromkeys(rows.tolist())}


def read(rows, near, dev, others):
    """``rows``: family of every candidate; near, dev: its losses [candidates, problems], not a number where a candidate was not judged; others: {name: [researchers, problems]}."""
    out, near, dev, rows = {}, np.asarray(near, float), np.asarray(dev, float), np.array(rows)
    pick = picked(rows, near)
    for f, k in pick.items():
        all_ = dev[rows == f].mean(1)
        out[f] = dict(candidate=k, near=round(float(near[k].mean()), 4), develop=round(float(dev[k].mean()), 4), best_in_hindsight=None if np.isnan(all_).any() else round(float(all_.min()), 4))
    plain = pick["searched"] if near[pick["searched"]].mean() < near[pick["AdamW"]].mean() else pick["AdamW"]
    pulled = min((pick[f] for f in pick if "decay" in f), key=lambda i: near[i].mean())
    out["chosen without decay"], out["chosen with decay"] = str(rows[plain]), str(rows[pulled])
    for k, x in others.items():
        x = np.asarray(x, float)
        lead, back = dev[plain][None] - x, (dev[plain] - dev[pulled])[None].repeat(len(x), 0)
        d = cross(in_blocks(back - lead / 2))
        out[f"against {k}"] = {"its lead over the best rule without decay": cross(in_blocks(lead)), "its lead over the best rule with decay": cross(in_blocks(lead - back)), "won back minus half of the lead": d,
                               "reading": "NO LEAD SHOWN, NOTHING TO EXPLAIN" if cross(in_blocks(lead))[1] <= 0 else "THE TERMS EXPLAIN IT" if d[1] > 0 else "THE TERMS DO NOT EXPLAIN IT" if d[2] < 0 else "OPEN"}
    return out


def standing(history, keep=8):
    """Everybody who was scored, best first, from ``history`` [(round, [entries], [losses])] alone: mean distance to the best ``keep`` of each round met, shrunk as if by one more round 0.01 behind
    them. The winner is the first who met more than one round. An offline reader needs nothing else (R000019/F58)."""
    met = {}
    for _, now, x in history:
        x = np.asarray(x, float)
        for i, v in zip(now, x - np.sort(x)[:keep].mean()):                                  # against the best of the round: the middle of all depends on how wild the new ones are
            met.setdefault(int(i), []).append(float(v))
    return sorted(met, key=lambda i: (sum(met[i]) + 0.01) / (len(met[i]) + 1)), met


def climb(start, score, rounds=28, width=48, keep=8, seed=0, say=lambda *a: None, history=None):
    """A search for the best fixed rule of 15 numbers. ``start``: [(12 numbers, a, b, c)], ``score(rules, round)`` -> [rules] losses on problems of that round's own. Every round meets the best so
    far again beside new ones, half of them one of the best with one to three numbers changed, the others number by number from two of the best, all with steps that shrink from round to round.
    Ranks: ``standing``. -> (rule, entries). ``history``: a list that receives every round's entries and losses, and after the last round all entries.
    (A first version moved all 15 numbers at once and found nothing better than its start in 14 rounds; ledger G26.)"""
    r, all_, history = np.random.default_rng(seed), [np.array([*z, a, b, c], float) for z, a, b, c in start], [] if history is None else history
    now, low, high = list(range(len(all_))), np.array([-1.25] * 12 + [-1.0] * 3), np.array([1.25] * 12 + [10.0] * 3)
    for k in range(rounds):
        history.append((k, list(now), np.asarray(score([all_[i] for i in now], k), float).tolist()))
        rank, met = standing(history, keep)
        top = rank[:keep]
        say(k, len(all_), [(i, len(met[i]), round(sum(met[i]) / len(met[i]), 4)) for i in top[:4]])
        if k == rounds - 1:
            break
        size, new = 0.35 * 0.1 ** (k / rounds), []
        for j in range(width - keep):
            a, b = r.choice(keep, 2, replace=False, p=np.arange(keep, 0, -1) / (keep * (keep + 1) / 2))
            v = all_[top[a]].copy()
            if j % 2:
                few = r.choice(15, r.integers(1, 4), replace=False)
                v[few] += r.normal(0, size, len(few)) * np.where(few < 12, 1.0, np.abs(v[few]) + 0.1)      # strengths change by shares of themselves
            else:
                v = np.where(r.random(15) < 0.5, v, all_[top[b]]) + r.normal(0, size / 10, 15) * np.where(np.arange(15) < 12, 1.0, np.abs(v) + 0.1)
            all_.append(np.clip(v, low, high))
            new.append(len(all_) - 1)
        now = [*top, *new]
    best = [i for i in rank if len(met[i]) > 1][0]
    history.append(("entries", [v.tolist() for v in all_], best))
    return all_[best], len(all_)


def search():
    """The best fixed rule with these terms, for condition home, on problems of pool ``near``; starts from the best half of 48 of each grid (above, factorial.py). Then judged like everything else
    on ``develop``. Stored for the third look."""
    t0, fam, near, dev, d, e = time.time(), conditions()[0], PO.Pool("near"), PO.Pool("develop"), json.load(open(f"{RD.RUNS}/decay.json")), json.load(open(f"{RD.RUNS}/factorial.json"))
    base = np.array(json.load(open(f"{RD.RUNS}/opponents_wide.json"))["universal"], float)
    first = [(d["rules"][i][1], *d["rules"][i][2:]) for i in np.array(d["loss"]["home"]["near"])[:, 0].argsort()[:24]]
    first += [(base + np.eye(12)[0] * (np.log(f) / 2.6), a, b, 0.0) for f, a, b in (e["rules"][i] for i in np.argsort(e["near"])[:24])]
    old = [d["rules"], e["rules"]]
    split = lambda v: ("", torch.tensor(v[:12], dtype=torch.float32), *map(float, v[12:]))
    history, p = [], f"{RD.RUNS}/fixed15.json"
    best, tries = climb(first, lambda x, k: losses([split(v) for v in x], fam["home"], near, f"climb2 {k}").mean(1), say=lambda *a: print(*a, round(time.time() - t0), "s", flush=True), history=history)
    RD.save("fixed15_search", dict(rounds=history[:-1], entries=history[-1][1], winner=history[-1][2], start={"decay.json": 24, "factorial.json": 24}, updates=F.MADE[0]))
    if os.path.exists(p):                                                                    # a repetition of a finished search: it must end with the same rule, and changes nothing
        same = json.load(open(p))["rule"] == best.tolist()
        print("the search repeated itself:", same, flush=True)
        raise SystemExit(0 if same else 1)
    out = {c: losses([split(best)], fam[c], dev, "why").round(5).tolist() for c in ("home", "changed", "other")}
    print({c: round(float(np.mean(v)), 4) for c, v in out.items()}, best.round(3).tolist(), "tries", tries + sum(map(len, old)))
    RD.save("fixed15", dict(rule=best.tolist(), tries=tries + sum(map(len, old)) + 393 + 568, develop=out, updates=F.MADE[0]))


if __name__ == "__main__" and "search" in sys.argv:
    search()
elif __name__ == "__main__":
    t0, fam, near, dev = time.time(), conditions()[0], PO.Pool("near"), PO.Pool("develop")
    rules = candidates(json.load(open(f"{RD.RUNS}/opponents_wide.json"))["universal"])
    rows, store, out, about = [r[0] for r in rules], {}, {}, json.loads(json.dumps([[n, z.tolist(), a, b, k] for n, z, a, b, k in rules]))
    if os.path.exists(p := f"{RD.RUNS}/decay.json") and (old := json.load(open(p)))["rules"] == about and old["made_by"] == RD.SOURCE:
        store = old["loss"]                                                                  # conditions that an interrupted run has finished
    for c in ("home", "changed", "other"):
        if c not in store:
            n = losses(rules, fam[c], near, "decay pick", B // 4).mean(1, keepdims=True)
            use, d = sorted({*picked(rows, n).values()}), np.full((len(rules), 6 * B), np.nan)
            d[use] = losses([rules[i] for i in use], fam[c], dev, "why").round(5)
            store[c] = {"near": n.round(6).tolist(), "develop": [None if np.isnan(x).any() else x.tolist() for x in d]}
        others = {}
        for name, arms in (("why_written", "written"), ("why", "12 numbers"), ("why_varied", "12 numbers, varied practice")):
            j = json.load(open(f"{RD.RUNS}/{name}.json"))
            if c in j["loss"] and list(j["conditions"][c][1]) == [list(x) for x in fam[c][1]]:
                others |= {f"{arms}, {a}": j["loss"][c][a] for a in ("sees", "never saw any")}
        for tag, arm in (("48_write", "sees"), ("48_writeblind", "never saw any")):             # the same researchers in parts.py, which has all three conditions
            p = f"{RD.RUNS}/parts_{tag}.json"
            if f"written, {arm}" not in others and os.path.exists(p) and c in (x := json.load(open(p)))["loss"] and "whole" in x["loss"][c]:
                others[f"written, {arm}"] = x["loss"][c]["whole"]
        out[c] = read(rows, store[c]["near"], [x or [np.nan] * 6 * B for x in store[c]["develop"]], others)
        print(c, json.dumps(out[c], indent=1), round(time.time() - t0), "s", flush=True)
        RD.save("decay", dict(rules=about, loss=store, reading=out, updates=F.MADE[0], complete=c == "other"))
