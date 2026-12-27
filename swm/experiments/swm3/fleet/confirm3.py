"""Third registered look (PREREG_CONFIRM3.md): researchers that WRITE THEIR OWN UPDATE FUNCTION. For every tensor and every 8 steps they write the weights of a small function with a memory;
what it computes from gradient, moments, memory and weights is theirs. 64 new seeds; for each seed three researchers with the same practice problems and number of steps:
  writes, sees           writes a function and saw every training          writes, never saw any   the same start, only time, horizon and kind of tensor were ever visible
  12 numbers, sees       the older form: 12 numbers of a fixed update rule
No further learning. Every seed owns 480 problems of ``bank_third`` and trains fresh networks on them under the three conditions of the second look (none of them practised but ``home``).
python confirm3.py freeze NAME FAMILY WRITES WRITES_BLIND NUMBERS     the manifest, to be committed before the look
python confirm3.py run NAME                                            refuses if anything differs from the manifest or the bank was looked at
python confirm3.py report NAME                                         numpy and json only"""
import hashlib
import json
import os
import sys

import numpy as np
from scipy import stats

import confirm as V
from confirm import Refused, digest, need, same, sealed  # noqa: F401
from confirm2 import CONDITIONS, SETS, plain

MARGIN, UNITS, EACH, BANK, SEEDS, GRID = V.MARGIN, 64, 480, "bank_third", list(range(4000, 4064)), V.GRID
FILES = ("confirm3.py", "confirm2.py", "confirm.py", "learn.py")
WHO = {"writes, sees": (True, 47), "writes, never saw any": (False, 47), "12 numbers, sees": (True, 12)}                  # sight, numbers written per tensor
ARMS = (*WHO, "searched rule")
# the claims, in fixed order: (condition, whose loss, minus whose). Five chances, so every interval of a claim covers 99%
CLAIMS = {"home: writing against 12 numbers": ("home", "12 numbers, sees", "writes, sees"), "home: writing against the searched rule": ("home", "searched rule", "writes, sees"),
          "changed: writing against 12 numbers": ("changed", "12 numbers, sees", "writes, sees"), "other: writing against 12 numbers": ("other", "12 numbers, sees", "writes, sees"),
          "changed: what seeing is worth to one that writes": ("changed", "writes, never saw any", "writes, sees")}


def test(d, chances=len(CLAIMS)):
    d = np.asarray(d, float)
    h = stats.t.ppf(1 - 0.025 / chances, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    m, lo, hi = d.mean(), d.mean() - h, d.mean() + h
    return dict(verdict="SUPPORTED" if lo > 0 and m >= MARGIN else "UNSUPPORTED" if hi < MARGIN else "INCONCLUSIVE", mean=round(m, 5), low=round(lo, 5), high=round(hi, 5), median=round(float(np.median(d)), 5), wins=int((d > 0).sum()), units=len(d))


def check_manifest(m):
    need(set(m["who"]) == set(WHO), "other researchers than registered")
    parts = [m["who"][k] for k in WHO]
    need(all(x["seeds"] == SEEDS for x in parts), "other seeds than registered")
    need(all(x[k] == v for x in parts for k, v in V.RECIPE.items()), "another recipe than registered")
    need(all((x["sees"], x["write"]) == WHO[k] for k, x in m["who"].items()), "a researcher has another part than its name says")
    need(len({x["checkpoint"] for x in parts}) == len({x["tag"] for x in parts}) == 3 and len({(x["made_by"], x["target_steps"]) for x in parts}) == 1, "the same researchers twice, or practised differently")
    need(sealed(m.get("rules")) == V.RULES, "other fixed rules than registered")
    k = m.get("bank") or {}
    need(k.get("kind") == BANK and k.get("units") == UNITS and k.get("each") == EACH and all(k.get(x) for x in ("digest", "plan", "origins", "tables and kinds")), "bank missing or not the registered one")
    need(set(m.get("files") or {}) == set(FILES) and m.get("engine"), "code not bound")
    need(m["conditions"] == plain(CONDITIONS) and m["sets"] == plain(SETS) and m["arms"] == list(ARMS) and m["grid"] == list(GRID) and m["claims"] == plain(CLAIMS), "other conditions, arms, step sizes or claims than registered")


def report(d, m):
    check_manifest(m)
    need(d["manifest"] == sealed(m), "judged under another manifest")
    ids, org = np.array(d["problems"]), np.array(d["origin"])
    need(ids.shape == (UNITS, EACH) and len(np.unique(ids)) == ids.size and same(ids) == m["bank"]["plan"], "problems missing, used twice or other than allotted")
    need(org.shape == ids.shape and same(org) == m["bank"]["origins"], "origins differ from the bank's")
    names = [*ARMS, *(f"grid {x}" for x in GRID)]
    need(set(d["loss"]) == set(CONDITIONS) and all(set(d["loss"][c]) == set(names) for c in CONDITIONS), "a condition or an arm is missing")
    need(set(d["draws"]) == set(CONDITIONS) and all(set(d["draws"][c]) == set(names) and len({json.dumps(x) for x in d["draws"][c].values()}) == 1 for c in CONDITIONS), "arms of a condition were judged on different problems, start weights or minibatches")
    need(len({json.dumps(d["draws"][c][names[0]]) for c in CONDITIONS}) == 3, "two conditions with the same draws")
    L = {c: {k: np.array(v, float) for k, v in d["loss"][c].items()} for c in CONDITIONS}
    need(all(v.shape == ids.shape and np.isfinite(v).all() for x in L.values() for v in x.values()), "numbers missing")
    marks = [hashlib.sha256(v.tobytes()).hexdigest() for x in L.values() for v in x.values()]
    need(len(set(marks)) == len(marks), "two arms or conditions have the same numbers")
    out = {"units": UNITS, "problems per unit and condition": EACH, "claims": {}, "conditions": {}}
    for k, (c, a, b) in CLAIMS.items():
        x = L[c][a] - L[c][b]
        out["claims"][k] = dict(test(x.mean(1)), **{"tables and kinds as units": test([x[org == o].mean() for o in np.unique(org)]), "every table and kind counts": int(sum(x[org == o].mean() > 0 for o in np.unique(org)))})
    for c in CONDITIONS:
        me, unit = L[c]["writes, sees"].mean(1), {k: v.mean(1) for k, v in L[c].items()}
        best = np.stack([unit[f"grid {x}"] for x in GRID])
        unit = {**{k: v for k, v in unit.items() if not k.startswith("grid")}, "best AdamW in hindsight, for each unit": best.min(0)}
        out["conditions"][c] = {"loss": {k: round(float(v.mean()), 4) for k, v in unit.items()}, "median": {k: round(float(np.median(v)), 4) for k, v in unit.items()}, "worst unit": {k: round(float(v.max()), 3) for k, v in unit.items()},
                                "units that end above 0.95": {k: int((v > 0.95).sum()) for k, v in unit.items()}, "lead of writing over": {k: test(v - me, 1) for k, v in unit.items() if k != "writes, sees"}}
    v = {k: x["verdict"] == "SUPPORTED" for k, x in out["claims"].items()}
    a, b, c, o, s = v.values()
    out["conclusion"] = ("NOT CONFIRMED: writing an update function is not shown to be better at home than 12 numbers" if not a else
                         "WRITING IS BETTER AT HOME" + (" also than the searched rule" if b else ", not shown against the searched rule") +
                         ("; it carries over to both unfamiliar conditions" if c and o else f"; it carries over to the condition '{'changed' if c else 'other'}' only" if c or o else "; not shown to carry over to unfamiliar conditions") +
                         ("; seeing is worth something to one that writes, in the changed condition" if s else "; what seeing is worth to one that writes is not shown"))
    return out


def part(tag, fam, sees):
    from swm2.fleet import records as RD
    j = json.load(open(f"{RD.RUNS}/learn_{fam}_{tag}.json"))
    return dict(V.part(tag, fam, sees), write=int(j.get("write", 12)))


def freeze(name, fam, *tags):
    from swm2.fleet import banks as BK, records as RD
    from swm2.investigation import rule as R
    p, o = os.path.join(V.MANIFESTS, f"confirm_{name}.json"), json.load(open(f"{RD.RUNS}/opponents_{fam}.json"))
    need(not os.path.exists(p), "already frozen")
    m = plain(dict(name=name, family=fam, who={k: part(t, fam, WHO[k][0]) for k, t in zip(WHO, tags)}, weights="last", bank=BK.Bank(BANK, "cpu").about, units=UNITS, each=EACH, arms=ARMS, grid=GRID, conditions=CONDITIONS, sets=SETS, claims=CLAIMS,
                   rules={"tuned AdamW": R.inverse(lr=o["adamw"], wd=1e-4).tolist(), "searched rule": list(o["universal"])}, tries=o["tries"], margin=MARGIN, engine=RD.SOURCE, files=code(), rows="only judging rows that are new"))
    check_manifest(m)
    json.dump(m, open(p, "w"), indent=1)
    print("frozen", p)


def code():
    return {f: digest(os.path.join(V.HERE, f)) for f in FILES}


def tracing(F, log):
    """Targets that write down what they drew: everything that decides problem, rows kept out, network, start weights and minibatches (R000013/F38)."""
    class Traced(F.Targets):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            h = hashlib.sha256(f"{self.layers} {self.T} {self.mb} {self.B} {self.keep}".encode())
            for x in (self.ix, self.n, self.cut_, self.hid, self.sc, self.off, *([] if self.act is None else [self.act])):
                h.update(x.contiguous().cpu().numpy().tobytes())
            log.append(h.hexdigest()[:16])
    return Traced


def run(name):
    import torch

    from swm2.fleet import banks as BK, engine as F, records as RD, recurse as RC
    from swm2.investigation import rule as R
    m, seen = json.load(open(os.path.join(V.MANIFESTS, f"confirm_{name}.json"))), V.looks()
    check_manifest(m)
    need(BANK not in seen, f"{BANK} is spent: it was looked at under manifest {seen.get(BANK)}")                # an interrupted look is spent too
    need(not os.path.exists(f"{RD.RUNS}/confirm_{name}.json"), "the look was already taken")
    need(m["engine"] == RD.SOURCE and m["files"] == code(), "the code changed after freezing")
    P, fam, arms = BK.Bank(BANK), m["family"], {}
    need(plain(P.about) == m["bank"], "other bank than frozen")
    for k, x in m["who"].items():
        need(part(x["tag"], fam, x["sees"]) == x, f"{k}: not the frozen checkpoint")
        c, th = F.Controller(x["width"], write=x["write"] > 12), RD.load(f"learn_{fam}_{x['tag']}")["P"].cuda()
        arms[k] = (lambda i, c=c, th=th, dark=None if x["sees"] else F.sight([False] * 4, c.nf, "cuda"): c.bind(th[i], dark))
    json.dump({**seen, BANK: sealed(m)}, open(os.path.join(V.MANIFESTS, "looks.json"), "w"), indent=1)
    F.FAMILY.update({f"confirm3 {k}": v for k, v in CONDITIONS.items()})
    fixed = lambda z: (lambda i: F.fixed(torch.as_tensor(np.asarray(z), dtype=torch.float32, device="cuda")[None].expand(4, -1)))
    arms.update({"searched rule": fixed(m["rules"]["searched rule"]), **{f"grid {x}": fixed(R.inverse(lr=x, wd=1e-4)) for x in GRID}})
    made, loss, draws, ids, log, usual = F.MADE[0], {k: {} for k in CONDITIONS}, {k: {} for k in CONDITIONS}, None, [], F.Targets
    F.Targets = tracing(F, log)
    try:
        for k in CONDITIONS:
            for a, w in arms.items():
                log.clear()
                x = [RC.evaluate(w(slice(i, i + 4)), P, [("confirm3", u) for u in range(i, i + 4)], f"confirm3 {k}", B=EACH // len(SETS[k]), name="confirm3", raw=True, grid=SETS[k]) for i in range(0, UNITS, 4)]
                l, j = (torch.cat([y[n] for y in x]).reshape(UNITS, -1).cpu().numpy() for n in (0, 1))
                ids = j if ids is None else ids
                need(np.array_equal(ids, j), f"{k}, {a}: other problems")
                loss[k][a], draws[k][a] = np.round(l.astype(float), 5).tolist(), list(log)
            print(k, "judged", flush=True)                                                   # no number before the reader has all
    finally:
        F.Targets = usual
    RD.save(f"confirm_{name}", {"manifest": sealed(m), "problems": ids.tolist(), "origin": P.origin[ids].tolist(), "names": P.names, "loss": loss, "draws": draws, "judged by": {"engine": RD.SOURCE, "file": digest(os.path.abspath(__file__))}, "updates": F.MADE[0] - made})
    print("stored; read it with: confirm3.py report", name)


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze(*sys.argv[2:])
    elif sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        r = report(json.load(open(f"{V.RUNS}/confirm_{sys.argv[2]}.json")), json.load(open(os.path.join(V.MANIFESTS, f"confirm_{sys.argv[2]}.json"))))
        r = json.loads(json.dumps(r, default=lambda x: x.item()))
        print(json.dumps(r, indent=1))
        json.dump(r, open(f"{V.RUNS}/verdict_confirm_{sys.argv[2]}.json", "w"), indent=1)
