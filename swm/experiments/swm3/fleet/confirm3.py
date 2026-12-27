"""Third registered look (PREREG_CONFIRM3.md): researchers that WRITE THEIR OWN UPDATE FUNCTION. For every tensor and every 8 steps they write the weights of a small function with a memory;
what it computes from gradient, moments, memory and weights is theirs. 64 new seeds; for each seed three researchers with the same practice problems and number of steps:
  writes, sees           writes a function and saw every training          writes, never saw any   the same start, only time, horizon and kind of tensor were ever visible
  12 numbers, sees       the older form: 12 numbers of a fixed update rule
  one factor, never saw any   the sightless one, all its step sizes times one constant per condition. The constants were picked in development on other researchers and problems (why.py) and
                              are in the manifest: is seeing worth more than one number that anybody can tune? (ledger G18, G21)
Beside every claim the same with bad endings capped: a loss worse than the start counts as the start (independent check of r2: most of the worth of seeing came from such endings).
Every judged batch is bound to its arm when it is scored: the very weights in their order, sight, factor, what was drawn, every rule that was applied, the losses (R000016/F48).
No further learning. Every seed owns 480 problems of ``bank_third`` and trains fresh networks on them under the three conditions of the second look (none of them practised but ``home``).
python confirm3.py tune FAMILY WRITES_BLIND                            the constant factors, on the development pair's sightless half: every number behind the pick is kept (R000016/F47)
python confirm3.py freeze NAME FAMILY WRITES WRITES_BLIND NUMBERS     the manifest, to be committed before the look
python confirm3.py run NAME                                            refuses if anything differs from the manifest or the bank was looked at
python confirm3.py replay NAME                                         a quarter of the look once more in another process; which quarter follows from the digest of the record
python confirm3.py report NAME                                         numpy and json only; refuses without the replay"""
import contextlib
import hashlib
import json
import os
import sys
import time

import numpy as np
from scipy import stats

import confirm as V
from confirm import Refused, digest, need, same, sealed  # noqa: F401
from confirm2 import CONDITIONS, SETS, plain

MARGIN, UNITS, EACH, BANK, SEEDS, GRID = V.MARGIN, 64, 480, "bank_third", list(range(4000, 4064)), V.GRID
FILES = ("confirm3.py", "confirm2.py", "confirm.py", "learn.py", "why.py", "decay.py")
WHO = {"writes, sees": (True, 47), "writes, never saw any": (False, 47), "12 numbers, sees": (True, 12)}                  # sight, numbers written per tensor
ONE = "one factor, never saw any"
RULE = "best fixed rule, 15 numbers"                                                          # the 12 and three more terms that practice pointed to (ledger G24): gradient, relative and plain decay
ARMS = (*WHO, ONE, "searched rule", RULE)
TUNER, NEAR = "48_writeblind", "59c2efb4b76b4a1c"                                                    # who picks the constant factors, and on which problems
RULE15 = "eca86cc35f56aee3"                                                                  # the rule that decay.py search ended with, and how many were tried
FACTORS, TUNERS, TUNE = (0.06, 0.1, 0.18, 0.3, 0.55, 1.0, 1.8, 3.0), 16, 32         # factors tried, researchers (seeds 0-15) and problems per setting (pool ``near``) that pick one
BATCH, CHALLENGE = 8, 2                                                                      # units judged at a time; batches that are done again
UPDATES = UNITS * (EACH // 6) * (len(ARMS) + len(GRID)) * sum(t + 16 for x in SETS.values() for _, t in x)
# the claims, in fixed order: (condition, whose loss, minus whose). Five chances, so every interval of a claim covers 99%
CLAIMS = {"home: writing against 12 numbers": ("home", "12 numbers, sees", "writes, sees"), "home: writing against the best fixed rule": ("home", RULE, "writes, sees"),
          "changed: writing against 12 numbers": ("changed", "12 numbers, sees", "writes, sees"), "other: writing against 12 numbers": ("other", "12 numbers, sees", "writes, sees"),
          "changed: seeing against the sightless one with its best constant factor": ("changed", ONE, "writes, sees")}


def test(d, chances=len(CLAIMS)):
    d = np.asarray(d, float)
    h = stats.t.ppf(1 - 0.025 / chances, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    m, lo, hi = d.mean(), d.mean() - h, d.mean() + h
    return dict(verdict="SUPPORTED" if lo > 0 and m >= MARGIN else "UNSUPPORTED" if hi < MARGIN else "INCONCLUSIVE", mean=round(m, 5), low=round(lo, 5), high=round(hi, 5), median=round(float(np.median(d)), 5), wins=int((d > 0).sum()), units=len(d))


def picks(t):
    """The constant factor of every condition from the numbers behind it: lowest mean over the 16 development researchers. Everything about where they come from is checked first."""
    w = t.get("who") or {}
    need((w.get("sees"), w.get("write")) == WHO["writes, never saw any"] and all(w.get(k) == v for k, v in V.RECIPE.items()) and w.get("seeds") == list(range(64)), "factors were not picked on the sightless development researchers that write, seeds 0 to 63 in order")
    need(len(w.get("rows") or ()) == 64 == len(set(w["rows"])) and w.get("checkpoint") and t.get("engine") and t.get("family") == "wide", "the researchers behind the factors are not bound")
    need(w["tag"] == TUNER and t.get("code") and set(t["code"]) == set(FILES), "factors picked by other researchers, or by unknown code")
    recognised(t.get("known") or {"again": [], "stored": []})
    need(t["pool"] == ["near", NEAR] and t["each"] == TUNE and t["factors"] == list(FACTORS) and t["conditions"] == plain(CONDITIONS) and t["sets"] == plain(SETS), "factors picked on other problems, settings or candidates")
    need(set(t["loss"]) == set(CONDITIONS), "a condition without a factor")
    out = {}
    for c in CONDITIONS:
        need([len(x) for x in t["loss"][c]] == [TUNERS] * len(FACTORS), "numbers behind a factor are missing")
        v = np.array(t["loss"][c], float)
        need(np.isfinite(v).all(), "numbers behind a factor are missing")
        out[c] = FACTORS[int(v.mean(1).argmin())]
    return out


def bind(entry):
    """One digest over everything that belongs to one judged batch."""
    return sealed({k: v for k, v in entry.items() if k != "seal"})


def lost(x):
    """Digest of the losses of a batch as they are stored."""
    return hashlib.sha256(json.dumps(np.round(np.asarray(x, float), 5).tolist()).encode()).hexdigest()[:16]


def challenge(d):
    """Which batches are done again: decided by the record itself, so nobody knows it before the look."""
    r = np.random.default_rng(int(sealed(d["bound"]), 16))
    return sorted(int(x) for x in r.choice(UNITS // BATCH, CHALLENGE, replace=False))


def attributed(d, m, L):
    """Every batch of every arm has the weights, the sight and the factor of that arm, the draws all arms share, and the losses that stand in the record."""
    n, twin = UNITS // BATCH, "writes, never saw any"
    for c in CONDITIONS:
        for a, b in d["bound"][c].items():
            w = m["who"].get(a if a != ONE else twin)
            need(len(b) == n and all(x["seal"] == bind(x) for x in b), f"{c}, {a}: batches missing or changed after scoring")
            for i, x in enumerate(b):
                need(x["units"] == list(range(i * BATCH, (i + 1) * BATCH)) and x["arm"] == a and x["condition"] == c, f"{c}, {a}: a batch of something else")
                need(x["weights"] == (w["rows"][i * BATCH:(i + 1) * BATCH] if w else [m["fixed"][a]] * BATCH), f"{c}, {a}: other weights than this arm has")
                need(x["sees"] == (w["sees"] if w else False) and x["factor"] == (m["factors"][c] if a == ONE else 1.0), f"{c}, {a}: other sight or factor than this arm has")
                need(len(x["draws"]) == 6 and x["rules"] and x["losses"] == lost(L[c][a][i * BATCH:(i + 1) * BATCH]), f"{c}, {a}: the losses are not those that were scored for this arm")
        draws = {a: [y for x in b for y in x["draws"]] for a, b in d["bound"][c].items()}
        need(len({json.dumps(x) for x in draws.values()}) == 1 and len(set(draws[ONE])) == 6 * n, f"{c}: arms of a condition were judged on different problems, start weights or minibatches, or draws are missing")
        rules = {a: tuple(x["rules"] for x in b) for a, b in d["bound"][c].items() if a != ONE or m["factors"][c] != 1.0}
        need(len(set(rules.values())) == len(rules), f"{c}: two arms applied the same rules")
    need(len({json.dumps([x["draws"] for x in d["bound"][c][ONE]]) for c in CONDITIONS}) == 3, "two conditions with the same draws")


def replayed(d, r):
    """The batches that the record itself asks for came out again, number by number, in another process."""
    need(r["updates"] == UPDATES * CHALLENGE * BATCH // UNITS, "another number of updates than the replayed batches need")
    need(r.get("record") == sealed(d["bound"]) and r["batches"] == challenge(d) and r["process"] != d["process"] and r["engine"] == d["judged by"]["engine"], "no replay of this record, or of other batches than it asks for")
    need(r["bound"] == {c: {a: [b[i] for i in r["batches"]] for a, b in x.items()} for c, x in d["bound"].items()}, "the replay came out differently")


def check_manifest(m, bank=True):
    need(m["family"] == "wide" and all(x.get("family") == "wide" for x in m["who"].values()), "practised on another family than registered")
    need(len({(x.get("practice"), x.get("learned_by")) for x in m["who"].values()}) == 1 and all(x["practice"] and x["learned_by"] == m["files"]["learn.py"] for x in m["who"].values()), "other practice problems or another way of learning between the arms, or unknown ones")
    need(set(m["who"]) == set(WHO), "other researchers than registered")
    parts = [m["who"][k] for k in WHO]
    need(all(x["seeds"] == SEEDS for x in parts), "other seeds than registered")
    need(all(x[k] == v for x in parts for k, v in V.RECIPE.items()), "another recipe than registered")
    need(all((x["sees"], x["write"]) == WHO[k] for k, x in m["who"].items()), "a researcher has another part than its name says")
    need(len({x["checkpoint"] for x in parts}) == len({x["tag"] for x in parts}) == 3 and len({(x["made_by"], x["target_steps"]) for x in parts}) == 1, "the same researchers twice, or practised differently")
    need(sealed(m.get("rules")) == V.RULES and sealed(m.get("rule15")) == RULE15, "other fixed rules than registered")
    k = m.get("bank") or {}
    need(not bank or k.get("kind") == BANK and k.get("units") == UNITS and k.get("each") == EACH and all(k.get(x) for x in ("digest", "plan", "origins", "tables and kinds")), "bank missing or not the registered one")
    f = m.get("factors") or {}
    need(f == picks(m.get("tuning") or {}), "other constant factors than the numbers behind them pick")
    need(TUNER not in {x["tag"] for x in parts}, "factors picked on the registered researchers")
    need(m["tuning"]["engine"] == m["engine"] and m["tuning"]["code"] == m["files"], "factors picked under other code than the look")
    need(all(len(x["rows"]) == UNITS == len(set(x["rows"])) for x in parts) and set(m.get("fixed") or {}) == {"searched rule", RULE, *(f"grid {x}" for x in GRID)}, "weights or fixed rules are not bound one by one")
    need(set(m.get("files") or {}) == set(FILES) and m.get("engine"), "code not bound")
    need(m["conditions"] == plain(CONDITIONS) and m["sets"] == plain(SETS) and m["arms"] == list(ARMS) and m["grid"] == list(GRID) and m["claims"] == plain(CLAIMS), "other conditions, arms, step sizes or claims than registered")


def report(d, m, again):
    check_manifest(m)
    need(d["manifest"] == sealed(m), "judged under another manifest")
    need(d["updates"] == UPDATES and d["judged by"] == {"engine": m["engine"], "file": m["files"]["confirm3.py"]}, "another number of updates than registered, or judged by other code")
    ids, org = np.array(d["problems"]), np.array(d["origin"])
    need(ids.shape == (UNITS, EACH) and len(np.unique(ids)) == ids.size and same(ids) == m["bank"]["plan"], "problems missing, used twice or other than allotted")
    need(org.shape == ids.shape and same(org) == m["bank"]["origins"], "origins differ from the bank's")
    names = [*ARMS, *(f"grid {x}" for x in GRID)]
    need(all(set(d[k]) == set(CONDITIONS) and all(set(d[k][c]) == set(names) for c in CONDITIONS) for k in ("loss", "bound")), "a condition or an arm is missing")
    L = {c: {k: np.array(v, float) for k, v in d["loss"][c].items()} for c in CONDITIONS}
    need(all(v.shape == ids.shape and np.isfinite(v).all() for x in L.values() for v in x.values()), "numbers missing")
    attributed(d, m, L)
    replayed(d, again)
    for c in CONDITIONS:
        need(np.array_equal(L[c][ONE], L[c]["writes, never saw any"]) == (m["factors"][c] == 1.0), f"{c}: the arm with one factor does not fit its factor")
    marks = [hashlib.sha256(v.tobytes()).hexdigest() for c, x in L.items() for k, v in x.items() if k != ONE or m["factors"][c] != 1.0]
    need(len(set(marks)) == len(marks), "two arms or conditions have the same numbers")
    out = {"units": UNITS, "problems per unit and condition": EACH, "claims": {}, "conditions": {}}
    for k, (c, a, b) in CLAIMS.items():
        x, y = L[c][a] - L[c][b], np.minimum(L[c][a], 1) - np.minimum(L[c][b], 1)
        out["claims"][k] = dict(test(x.mean(1)), **{"bad endings capped at the start": test(y.mean(1)), "tables and kinds as units": test([x[org == o].mean() for o in np.unique(org)]), "every table and kind counts": int(sum(x[org == o].mean() > 0 for o in np.unique(org)))})
    for c in CONDITIONS:
        me, unit = L[c]["writes, sees"].mean(1), {k: v.mean(1) for k, v in L[c].items()}
        best = np.stack([unit[f"grid {x}"] for x in GRID])
        unit = {**{k: v for k, v in unit.items() if not k.startswith("grid")}, "best AdamW in hindsight, for each unit": best.min(0)}
        out["conditions"][c] = {"loss": {k: round(float(v.mean()), 4) for k, v in unit.items()}, "median": {k: round(float(np.median(v)), 4) for k, v in unit.items()}, "worst unit": {k: round(float(v.max()), 3) for k, v in unit.items()},
                                "units that end above 0.95": {k: int((v > 0.95).sum()) for k, v in unit.items()}, "problems that end worse than they started": {k: round(float((v > 1).mean()), 4) for k, v in L[c].items() if not k.startswith("grid")},
                                "lead of writing over": {k: test(v - me, 1) for k, v in unit.items() if k != "writes, sees"}}
    v = {k: x["verdict"] == "SUPPORTED" for k, x in out["claims"].items()}
    a, b, c, o, s = v.values()
    out["conclusion"] = ("NOT CONFIRMED: writing an update function is not shown to be better at home than 12 numbers" if not a else
                         "WRITING IS BETTER AT HOME" + (" also than the best fixed rule" if b else ", not shown against the best fixed rule") +
                         ("; it carries over to both unfamiliar conditions" if c and o else f"; it carries over to the condition '{'changed' if c else 'other'}' only" if c or o else "; not shown to carry over to unfamiliar conditions") +
                         ("; in the changed condition seeing is worth more than one tuned number" if s else "; that seeing is worth more than one tuned number is not shown"))
    rest = [k for k, x in out["claims"].items() if x["verdict"] == "SUPPORTED" and not x["bad endings capped at the start"]["low"] > 0]
    out["conclusion"] += ". These claims rest on trainings that end worse than they started, and fall if such endings count as no gain: " + "; ".join(rest) if rest else ""
    return out


def part(tag, fam, sees):
    """One arm's researchers. Weights and record must be of the same, last step, and of the same researchers in the same order (R000017/F50)."""
    from learn import mark
    from swm2.fleet import records as RD
    j, w = json.load(open(f"{RD.RUNS}/learn_{fam}_{tag}.json")), RD.load(f"learn_{fam}_{tag}")
    rows = [mark(x) for x in w["P"]]
    need(w["a"] == j["planned"] == int(max(j["curve"], key=int)), f"{tag}: weights of step {w['a']}, planned {j['planned']}")
    need(j.get("form") != "terms", f"{tag}: writes strengths of given terms, not a function")
    need(j["family"] == fam, f"{tag}: practised on {j['family']}, not on {fam}")
    if "weights" in j:
        need(j["weights"] == {"step": w["a"], "rows": rows}, f"{tag}: weights and record are not of the same researchers")
    else:
        need(tag == TUNER, f"{tag}: the record does not say which weights it speaks of")
    return dict(V.part(tag, fam, sees), write=int(j.get("write", 12)), rows=rows, family=j["family"], practice=j.get("practice"), learned_by=j.get("learned_by"))


def known(tag, fam):
    """For researchers whose record is older than its digest of weights: their development losses, judged again, against those in the record: {again, stored} [researchers, 2 pools x 4 settings]."""
    from learn import judge_rows
    from swm2.fleet import engine as F, pool as PO, records as RD
    j, P = json.load(open(f"{RD.RUNS}/learn_{fam}_{tag}.json")), RD.load(f"learn_{fam}_{tag}")["P"].cuda()
    c, pools = F.Controller(j["width"], write=j["write"] > 12), {k: PO.Pool(k) for k in ("near", "develop")}
    need(all(pools[k].digest == j["pools"][k] for k in pools), "other development problems than in the record")
    flat = lambda d: np.concatenate([np.asarray(d[k], float).reshape(len(P), -1) for k in pools], 1).round(5).tolist()
    return {"again": flat(judge_rows(c, P, F.sight([r[0] for r in j["rows"]], c.nf, "cuda"), pools, fam)), "stored": flat(j["curve"][str(j["planned"])]["last"])}


def recognised(k):
    """Every researcher repeats its own stored losses (within 0.002, another version of the engine wrote them) and is closest to itself among all."""
    a, b = np.asarray(k["again"], float), np.asarray(k["stored"], float)
    need(a.shape == b.shape == (64, 8) and np.isfinite(a).all(), "development losses missing")
    d = np.abs(a[:, None] - b[None]).max(2)
    need(d.diagonal().max() < 0.002 and (d.argmin(1) == np.arange(64)).all(), "the weights are not those of the record, or in another order")


def constant(m):
    """{arm: rule} of the arms that look at nothing."""
    import torch

    from swm2.investigation import rule as R
    return {"searched rule": torch.tensor(m["rules"]["searched rule"], dtype=torch.float32), RULE: torch.tensor(m["rule15"]["rule"], dtype=torch.float32), **{f"grid {x}": R.inverse(lr=x, wd=1e-4).to(torch.float32) for x in GRID}}


def tune(fam, tag):
    """The numbers behind the constant factors, on development researchers and the pool ``near``."""
    from swm2.fleet import engine as F, pool as PO, records as RD, recurse as RC
    from learn import contents
    from why import rate
    who, near, files = part(tag, fam, False), PO.Pool("near"), code()
    need(who["write"] == 47 and who["seeds"] == list(range(64)) and near.digest == NEAR, "not the sightless development researchers that write, or other problems")
    old = known(tag, fam)
    recognised(old)
    print("every researcher recognised by its stored losses, largest difference", np.abs(np.subtract(old["again"], old["stored"])).max(), flush=True)
    c, P, loss = F.Controller(who["width"], write=True), RD.load(f"learn_{fam}_{tag}")["P"][:TUNERS].cuda(), {}
    F.FAMILY.update({f"confirm3 {k}": v for k, v in CONDITIONS.items()})
    for k in CONDITIONS:
        loss[k] = []
        for f in FACTORS:
            with rate(f):
                loss[k].append(np.concatenate([RC.evaluate(c.bind(x, F.sight([False] * len(x), c.nf, "cuda")), near, ["common"] * len(x), f"confirm3 {k}", B=TUNE, name="confirm3 tune", raw=True, grid=SETS[k])[0].flatten(1).mean(1).cpu().numpy()
                                               for x in P.split(TUNERS)]).round(6).tolist())
        print(k, dict(zip(FACTORS, np.mean(loss[k], 1).round(4).tolist())), flush=True)
    out = plain(dict(family=fam, who=who, pool=["near", near.digest], each=TUNE, factors=FACTORS, conditions=CONDITIONS, sets=SETS, loss=loss, engine=RD.SOURCE, code=files, known=old, contents=contents("near")))
    need(files == code(), "the code changed while the factors were picked")
    print(picks(out))
    RD.save(f"confirm3_factors_{fam}", dict(tuning=out, updates=F.MADE[0]))


def freeze(name, fam, *tags):
    from swm2.fleet import banks as BK, records as RD
    from swm2.investigation import rule as R
    p, o = os.path.join(V.MANIFESTS, f"confirm_{name}.json"), json.load(open(f"{RD.RUNS}/opponents_{fam}.json"))
    need(not os.path.exists(p), "already frozen")
    t = json.load(open(f"{RD.RUNS}/confirm3_factors_{fam}.json"))["tuning"]
    need(t["who"] == plain(part(t["who"]["tag"], fam, False)), "the researchers behind the factors are not those on disk")
    m = plain(dict(name=name, family=fam, who={k: part(t_, fam, WHO[k][0]) for k, t_ in zip(WHO, tags)}, weights="last", units=UNITS, each=EACH, arms=ARMS, grid=GRID, conditions=CONDITIONS, sets=SETS, claims=CLAIMS,
                   tuning=t, factors=picks(t), rules={"tuned AdamW": R.inverse(lr=o["adamw"], wd=1e-4).tolist(), "searched rule": list(o["universal"])}, tries=o["tries"], rule15={k: json.load(open(f"{RD.RUNS}/fixed15.json"))[k] for k in ("rule", "tries")}, margin=MARGIN, engine=RD.SOURCE, files=code(), rows="only judging rows that are new"))
    from learn import mark
    m["fixed"] = {k: mark(x) for k, x in constant(m).items()}
    preflight(m)
    m["bank"] = plain(BK.Bank(BANK, "cpu").about)
    check_manifest(m)
    json.dump(m, open(p, "w"), indent=1)
    print("frozen", p, m["factors"])


def preflight(m):
    """Everything that can be checked without the bank is checked before the bank is loaded (R000018/F53): code, settings, researchers on disk, the problems that picked the factors and the
    problems of practice, both computed from their tensors."""
    from learn import contents
    from swm2.fleet import records as RD
    need(m["engine"] == RD.SOURCE and m["files"] == code(), "the code changed after freezing")
    check_manifest(m, bank=False)
    for k, x in [*m["who"].items(), ("factors", m["tuning"]["who"])]:
        need(plain(part(x["tag"], m["family"], x["sees"])) == x, f"{k}: not the frozen checkpoint")
    try:
        need(contents("near") == m["tuning"]["contents"], "other problems picked the factors than are in the pool")
        need(contents("practice") == m["who"]["writes, sees"]["practice"], "other practice problems than are in the pool")
    except RuntimeError as e:
        raise Refused(str(e)) from None


def code():
    return {f: digest(os.path.join(V.HERE, f)) for f in FILES}


TAKEN = None                                                                                 # folder of the receipts; None: beside the banks themselves


def receipt(bank):
    from swm2.fleet import pool as PO
    return os.path.join(TAKEN or PO.DIR, f"{bank}.taken.json")


def take(m):
    """The one look at a bank, taken before the bank is loaded: a file beside the bank that is made only if it is not there, and is on the disk before anything goes on (R000019/F56). It does not
    depend on the name of the look, on the manifest or on where results are written, so of two runs at the same time one is refused, and a run that dies later has used the bank up."""
    p = receipt(BANK)
    try:
        f = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    except FileExistsError:
        raise Refused(f"{BANK} is spent: {open(p).read()}") from None
    with os.fdopen(f, "w") as f:
        json.dump({"bank": BANK, "manifest": sealed(m), "name": m["name"], "process": os.getpid(), "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, f)
        f.flush()
        os.fsync(f.fileno())
    d = os.open(os.path.dirname(p), os.O_RDONLY)
    os.fsync(d)
    os.close(d)
    json.dump({**V.looks(), BANK: sealed(m)}, open(os.path.join(V.MANIFESTS, "looks.json"), "w"), indent=1)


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


class Look:
    """The arms of the look, and one judged batch at a time with everything that belongs to it."""

    def __init__(self, m, checked=False):
        from swm2.fleet import banks as BK, engine as F, records as RD
        from decay import Terms
        checked or preflight(m)
        self.m, self.P, self.arms, fam = m, BK.Bank(BANK), {}, m["family"]
        need(plain(self.P.about) == m["bank"], "other bank than frozen")
        F.FAMILY.update({f"confirm3 {k}": v for k, v in CONDITIONS.items()})
        for k, x in m["who"].items():
            c, th = F.Controller(x["width"], write=x["write"] > 12), RD.load(f"learn_{fam}_{x['tag']}")["P"].cuda()
            self.arms[k] = (x["sees"], th, lambda w, c=c, dark=None if x["sees"] else F.sight([False] * BATCH, c.nf, "cuda"): c.bind(w, dark))
        self.arms[ONE] = self.arms["writes, never saw any"]
        for k, z in constant(m).items():
            self.arms[k] = (False, z.cuda()[None].expand(UNITS, -1), Terms if k == RULE else F.fixed)

    def __call__(self, cond, arm, i):
        """Batch ``i`` -> (losses, problems, what it is bound to)."""
        from decay import terms
        from learn import mark
        from swm2.fleet import engine as F, recurse as RC
        from why import rate
        (sees, W, who), u, factor, log, said = self.arms[arm], list(range(i * BATCH, (i + 1) * BATCH)), self.m["factors"][cond] if arm == ONE else 1.0, [], hashlib.sha256()
        w, usual = W[u], F.Targets
        F.Targets = tracing(F, log)
        try:
            with rate(factor), terms() if arm == RULE else contextlib.nullcontext(), heard(F, said) as listen:
                l, ids = RC.evaluate(listen(who(w)), self.P, [("confirm3", x) for x in u], f"confirm3 {cond}", B=EACH // len(SETS[cond]), name="confirm3", raw=True, grid=SETS[cond])
        finally:
            F.Targets = usual
        l = np.round(l.reshape(BATCH, -1).cpu().numpy().astype(float), 5)
        e = dict(condition=cond, arm=arm, units=u, weights=[mark(x) for x in w], sees=sees, factor=factor, draws=log, rules=said.hexdigest()[:16], losses=lost(l))
        return l, ids.reshape(BATCH, -1).cpu().numpy(), dict(e, seal=bind(e))


@contextlib.contextmanager
def heard(F, said):
    """Everything that is applied inside goes into the digest (R000017/F51): all numbers a researcher writes (12 or 47), as they leave it; the decoded step sizes; for every step what the written
    function adds and how far every network moves, after warm-up, cooling and scaling, each as one projection on a fixed random vector; and which kept state every network ended with."""
    import torch
    usual, moved, sums = {k: getattr(F, k) for k in ("decode", "step", "apply_written", "research")}, [], {}
    put = lambda x: said.update(x.detach().cpu().contiguous().numpy().tobytes())

    def on(x):
        """[networks]: projection of [networks, N]."""
        n = x.shape[1]
        if n not in sums:
            sums[n] = torch.randn(n, generator=torch.Generator().manual_seed(n), dtype=torch.float64).to(x.device)
        return x.to(torch.float64) @ sums[n]

    def decode(z, lay, T):
        c = usual["decode"](z, lay, T)
        put(c["lr"])
        return c

    def step(c, lay, P, *a, **k):
        r = usual["step"](c, lay, P, *a, **k)
        moved.append(on(r[0] - P))
        return r

    def apply_written(*a):
        o, s = usual["apply_written"](*a)
        moved.append(on(o))
        return o, s

    def research(who, tr, J=0, graph=True, fresh=1, seen=None, record=False):
        o, rec = usual["research"](who, tr, J, graph, fresh, seen, True)
        put(torch.stack(moved))
        put(rec["chosen"])
        moved.clear()
        return (o, rec) if record else o

    def listen(who):
        def f(x, h=None):
            z, h = who(x, h)
            put(z)
            return z, h
        f.early = who.early
        return f
    for k, f in dict(decode=decode, step=step, apply_written=apply_written, research=research).items():
        setattr(F, k, f)
    try:
        yield listen
    finally:
        for k, f in usual.items():
            setattr(F, k, f)


def run(name):
    from swm2.fleet import engine as F, records as RD
    m, seen = json.load(open(os.path.join(V.MANIFESTS, f"confirm_{name}.json"))), V.looks()
    check_manifest(m)
    need(BANK not in seen, f"{BANK} is spent: it was looked at under manifest {seen.get(BANK)}")                # an interrupted look is spent too
    need(not os.path.exists(f"{RD.RUNS}/confirm_{name}.json"), "the look was already taken")
    preflight(m)                                                                             # what is wrong without the bank does not use it up
    take(m)
    look, made = Look(m, checked=True), F.MADE[0]
    loss, bound, ids = {k: {} for k in CONDITIONS}, {k: {} for k in CONDITIONS}, None
    for k in CONDITIONS:
        for a in look.arms:
            x = [look(k, a, i) for i in range(UNITS // BATCH)]
            j = np.concatenate([y[1] for y in x])
            ids = j if ids is None else ids
            need(np.array_equal(ids, j), f"{k}, {a}: other problems")
            loss[k][a], bound[k][a] = np.concatenate([y[0] for y in x]).tolist(), [y[2] for y in x]
        print(k, "judged", flush=True)                                                       # no number before the reader has all
    RD.save(f"confirm_{name}", {"manifest": sealed(m), "problems": ids.tolist(), "origin": look.P.origin[ids].tolist(), "names": look.P.names, "loss": loss, "bound": bound, "judged by": {"engine": RD.SOURCE, "file": digest(os.path.abspath(__file__))},
                               "updates": F.MADE[0] - made})
    print("stored; next: confirm3.py replay", name)


def replay(name):
    from swm2.fleet import engine as F, records as RD
    m, d = (json.load(open(p)) for p in (os.path.join(V.MANIFESTS, f"confirm_{name}.json"), f"{RD.RUNS}/confirm_{name}.json"))
    check_manifest(m)
    need(os.path.exists(receipt(BANK)) and json.load(open(receipt(BANK)))["manifest"] == V.looks().get(BANK) == sealed(m) == d["manifest"], "not the look that spent this bank")
    look, made, b = Look(m), F.MADE[0], challenge(d)
    again = {k: {a: [look(k, a, i)[2] for i in b] for a in look.arms} for k in CONDITIONS}
    RD.save(f"confirm_{name}_replay", dict(record=sealed(d["bound"]), batches=b, bound=plain(again), engine=RD.SOURCE, updates=F.MADE[0] - made))
    print("done again: batches", b, "the same:", all(again[k][a] == [d["bound"][k][a][i] for i in b] for k in CONDITIONS for a in look.arms))


if __name__ == "__main__":
    if sys.argv[1] == "freeze":
        freeze(*sys.argv[2:])
    elif sys.argv[1] in ("run", "tune", "replay"):
        {"run": run, "tune": tune, "replay": replay}[sys.argv[1]](*sys.argv[2:])
    else:
        r = report(json.load(open(f"{V.RUNS}/confirm_{sys.argv[2]}.json")), json.load(open(os.path.join(V.MANIFESTS, f"confirm_{sys.argv[2]}.json"))), json.load(open(f"{V.RUNS}/confirm_{sys.argv[2]}_replay.json")))
        r = json.loads(json.dumps(r, default=lambda x: x.item()))
        print(json.dumps(r, indent=1))
        json.dump(r, open(f"{V.RUNS}/verdict_confirm_{sys.argv[2]}.json", "w"), indent=1)
