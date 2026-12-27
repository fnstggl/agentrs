"""Audit of the second registered look (review R000013/F38). The frozen analysis stays as it is; this adds what the frozen reader did not ask.
python audit_confirm2.py weights NAME     on the GPU: the frozen checkpoints, judged again on the PUBLIC development pools with the judging engine, against the curves that the training run
                                          stored: row by row the same numbers = this row is this seed, sees or not as said, and training and judging engine judge alike. Also: start weights
                                          drawn anew from the seeds give the stored curve before practice
python audit_confirm2.py replay NAME      on the GPU: the frozen researchers of 16 pairs, both arms, all conditions, judged again on their own problems of the spent bank and compared number by
                                          number with either arm of the record: exchanged arrays would show here and nowhere else (R000014). Identity only; no decision uses this bank again
python audit_confirm2.py records NAME     numpy and json: number of updates, conditions and arms no copies of each other, paired draws within a condition as far as the numbers can show"""
import hashlib
import json
import os
import sys

import numpy as np

import confirm as V
import confirm2 as W

UPDATES = W.UNITS * (W.EACH // 6) * (len(W.ARMS) + len(W.GRID)) * sum(t + 16 for s in W.SETS.values() for _, t in s)


class Failed(RuntimeError):
    pass


def need(ok, why):
    if not ok:
        raise Failed(why)


def digest(x):
    return hashlib.sha256(json.dumps(x).encode()).hexdigest()[:16]


def records(d, m):
    """Refuses copied work; what the record cannot show is said, not assumed."""
    need(d.get("manifest") == V.sealed(m), "judged under another manifest")
    need(d.get("updates") == UPDATES, f"{d.get('updates')} updates, {UPDATES} are the registered work")
    arrays = {f"{c}: {a}": d["loss"][c][a] for c in W.CONDITIONS for a in W.ARMS} | {f"{c}: grid {x}": d["grid"][c][i] for c in W.CONDITIONS for i, x in enumerate(W.GRID)}
    marks = {k: digest(v) for k, v in arrays.items()}
    # An untrained researcher writes exactly AdamW 0.001 (its output weights are zero), so this pair must be equal and no other may be. Changed after the look: the first version refused the
    # record for this pair, which it should have known.
    for c in W.CONDITIONS:
        need(marks[f"{c}: before practice"] == marks[f"{c}: grid 0.001"], f"{c}: an untrained researcher is AdamW 0.001 by construction, here it is not")
        arrays.pop(f"{c}: before practice")
    left = [marks[k] for k in arrays]
    need(len(marks) == 42 and len(set(left)) == len(left) == 39, "two arms or conditions have the same numbers: " + str(sorted(k for k in arrays if left.count(marks[k]) > 1)))
    units = [(k, digest(r)) for k, v in arrays.items() for r in v]
    need(len({u for _, u in units}) == len(units), "rows of one arm appear again in another arm, condition or unit")
    # networks of one unit and condition share problem, start weights and minibatches between arms: neighbouring step sizes must then agree problem by problem, and not across conditions
    r = lambda a, b: float(np.corrcoef(np.ravel(a), np.ravel(b))[0, 1])
    inside = {c: r(d["grid"][c][3], d["grid"][c][4]) for c in W.CONDITIONS}
    between = {f"{a} / {b}": r(d["grid"][a][3], d["grid"][b][3]) for a, b in (("home", "changed"), ("home", "other"), ("changed", "other"))}
    need(min(inside.values()) > max(between.values()), "problems agree no better within a condition than between conditions")
    # R000014/F38: pairs own their 480 problems, so row i of every arm must agree with row i of AdamW better than with the row of any other pair; exchanging rows of one arm alone shows here
    pairs = {}
    for c in W.CONDITIONS:
        z = lambda x: (lambda y: (y - y.mean(1, keepdims=True)) / y.std(1, keepdims=True))(np.array(x, float))
        known = z(d["grid"][c][3])
        for a in (*W.ARMS, *(f"grid {x}" for x in W.GRID)):
            k = (z(d["loss"][c][a] if a in W.ARMS else d["grid"][c][W.GRID.index(float(a[5:]))]) @ known.T) / known.shape[1]
            off = np.where(np.eye(len(k)) > 0, -9, k).max(1)
            need((k.argmax(1) == np.arange(len(k))).all(), f"{c}, {a}: rows {np.where(k.argmax(1) != np.arange(len(k)))[0][:5].tolist()} are on the problems of other pairs")
            if a != "grid 0.002":
                pairs[f"{c}: {a}"] = [round(float(np.diag(k).min()), 3), round(float(off.max()), 3)]
    return {"updates": d["updates"], "digests": marks, "every row is on its own pair's problems": {"weakest agreement with its own pair, strongest with another (AdamW 0.002, over all arms)": [min(x for x, _ in pairs.values()), max(y for _, y in pairs.values())], "arms": pairs}, "the same by construction": "before practice = AdamW 0.001, in every condition", "agreement of AdamW 0.002 and 0.003 per problem": inside, "the same step size in two conditions": between,
            "unavailable": ["traces of depth, length, width, scales and minibatches per arm: not stored by the look; that arms of a condition share them rests on the code (names, not places, choose the draws) and on the agreement above",
                            "who called the judging engine and on which machine, beyond the digests in the record"]}


def compare(new, old, what, tol=2e-5, distinct=True):
    """[row][problem set] against the stored curve; a permutation of the rows is noticed. ``distinct`` = False: researchers before practice all write nearly the same rule, there the numbers
    must agree but cannot say which row is which."""
    a, b = np.array(new, float), np.array(old, float)
    need(a.shape == b.shape, f"{what}: other shape")
    gap = np.abs(a - b).max(1)
    need((gap <= tol).all(), f"{what}: row {int(gap.argmax())} differs by {gap.max():.5f}")
    d = np.abs(a[:, None] - b[None]).max(2) + np.eye(len(a)) * 9
    need(d.min() > 2 * tol or not distinct, f"{what}: two rows cannot be told apart")
    return {"rows": len(a), "largest difference": float(gap.max()), "closest other row": float(d.min()), "a permutation would be noticed": bool(d.min() > 2 * tol)}


def weights(name):
    import torch

    import learn as LE
    from swm2.fleet import engine as F, pool as PO, records as RD
    m, out = json.load(open(os.path.join(V.MANIFESTS, f"confirm_{name}.json"))), {}
    F.FAST["on"] = True                                                                      # as in practice
    pools = {k: PO.Pool(k) for k in ("near", "develop")}
    for k in ("observing", "blind"):
        x, fam = m[k], m["family"]
        j, d = json.load(open(f"{RD.RUNS}/learn_{fam}_{x['tag']}.json")), RD.load(f"learn_{fam}_{x['tag']}")
        need(V.digest(f"{RD.RUNS}/learn_{fam}_{x['tag']}.pt") == x["checkpoint"], f"{k}: another checkpoint than frozen")
        need([r[2] for r in j["rows"]] == x["seeds"] == W.SEEDS and {r[0] for r in j["rows"]} == {x["sees"]}, f"{k}: seeds or sight")
        c, sees = F.Controller(x["width"]), F.sight([x["sees"]] * 64, F.Controller(x["width"]).nf, "cuda")
        end, start = LE.judge_rows(c, d["P"].cuda(), sees, pools, fam), LE.judge_rows(c, c.fresh(*[("learn", s) for s in x["seeds"]]), sees, pools, fam)
        out[k] = {f"{when}, {p}": compare(got[p], old[p], f"{k} {when} {p}", distinct=when == "after practice") for when, got, old in (("after practice", end, j["curve"][str(x["steps"])]["last"]), ("before practice", start, j["curve"]["0"])) for p in pools}
        out[k]["trained by"], out[k]["judged by"] = x["made_by"], RD.SOURCE
        print(k, json.dumps(out[k]), flush=True)
    RD.save(f"audit_weights_{name}", dict(out, engine_of_the_look=m["engine"], same_engine=m["engine"] == RD.SOURCE))


REPLAYED = (0, 20, 40, 60)                                                                   # first of four units each: the look's own batch shape


def identity(new, d, units):
    """``new``: {condition: {arm: [units, problems]}} against the record: every number must be that of the same arm, and the two arms must differ."""
    out = {}
    for c, x in new.items():
        for a, v in x.items():
            v, own, other = np.round(np.array(v, float), 5), *(np.array(d["loss"][c][k], float)[units] for k in (a, next(k for k in x if k != a)))
            need(v.shape == own.shape and np.array_equal(v, own), f"{c}, {a}: {int((v != own).sum())} of {v.size} numbers are not those of the record, largest difference {np.abs(v - own).max():.5f}")
            out[f"{c}: {a}"] = {"numbers": int(v.size), "equal to the record": 1.0, "equal to the other arm of the record": round(float((v == other).mean()), 4)}
            need(out[f"{c}: {a}"]["equal to the other arm of the record"] < 0.5, f"{c}: the two arms cannot be told apart")
    return out


def replay(name):
    import torch

    from swm2.fleet import banks as BK, engine as F, records as RD, recurse as RC
    m, d = json.load(open(os.path.join(V.MANIFESTS, f"confirm_{name}.json"))), json.load(open(f"{RD.RUNS}/confirm_{name}.json"))
    need(V.looks().get(W.BANK) == V.sealed(m) == d["manifest"], "not the look that spent this bank")
    P, fam, c = BK.Bank(W.BANK), m["family"], F.Controller(m["observing"]["width"])
    need(json.loads(json.dumps(P.about)) == m["bank"], "another bank than frozen")
    F.FAMILY.update({f"confirm2 {k}": v for k, v in W.CONDITIONS.items()})
    new, dark, made = {}, F.sight([False] * 4, c.nf, "cuda"), F.MADE[0]
    for k, arm, sight in (("observing", "sees", None), ("blind", "never saw any", dark)):
        need(V.part(m[k]["tag"], fam, m[k]["sees"]) == m[k], f"{k}: not the frozen checkpoint")
        th = RD.load(f"learn_{fam}_{m[k]['tag']}")["P"].cuda()
        for cond in W.CONDITIONS:
            x = [RC.evaluate(c.bind(th[i:i + 4], sight), P, [("confirm2", u) for u in range(i, i + 4)], f"confirm2 {cond}", B=W.EACH // len(W.SETS[cond]), name="confirm2", raw=True, grid=W.SETS[cond])[0] for i in REPLAYED]
            new.setdefault(cond, {})[arm] = torch.cat(x).flatten(1).cpu().numpy()
    units = [u for i in REPLAYED for u in range(i, i + 4)]
    out = dict(units=units, arms=identity(new, d, units), engine_of_the_look=m["engine"], engine_now=RD.SOURCE, note="identity of the arms only; no decision uses this bank again")
    RD.save(f"audit_replay_{name}", dict(out, updates=F.MADE[0] - made))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] in ("weights", "replay"):
        {"weights": weights, "replay": replay}[sys.argv[1]](sys.argv[2])
    else:
        r = records(json.load(open(f"{V.RUNS}/confirm_{sys.argv[2]}.json")), json.load(open(os.path.join(V.MANIFESTS, f"confirm_{sys.argv[2]}.json"))))
        json.dump(r, open(f"{V.RUNS}/audit_records_{sys.argv[2]}.json", "w"), indent=1)
        print(json.dumps({k: v for k, v in r.items() if k != "digests"}, indent=1))
