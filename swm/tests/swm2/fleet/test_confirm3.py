"""The third reader on made-up records, and the trace of draws on the engine: planted leads are found where they are, broken records are refused."""
import copy
import json
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet")
sys.path.insert(0, HERE)
import confirm3 as W  # noqa: E402

RULES = {"tuned AdamW": [0.0] * 12, "searched rule": [0.1] * 12}
FIFTEEN = {"rule": [0.2] * 15, "tries": 900}
A, Z, B, O = "writes, sees", "12 numbers, sees", "writes, never saw any", W.ONE


@pytest.fixture(autouse=True)
def rules(monkeypatch):
    monkeypatch.setattr(W.V, "RULES", W.sealed(RULES))
    monkeypatch.setattr(W, "RULE15", W.sealed(FIFTEEN))


_k = np.random.default_rng(5).uniform(0.75, 0.9, (64, 8)).round(5)
KNOWN = {"again": (_k + 0.0004).round(5).tolist(), "stored": _k.tolist()}


def made(form, seeing, failed=0, seed=0, tuned=0.0, blown=0.0):
    """``form``: {condition: what writing is worth}; ``seeing``: the same for seeing; ``failed``: units whose writing researcher does not work at all;
    ``tuned``: what one factor gives the sightless one in the changed condition; ``blown``: share of problems whose training blows up unless it was seen, and nothing else is won by seeing."""
    r, U, E = np.random.default_rng(seed), W.UNITS, W.EACH
    ids, org = np.random.default_rng(1).permutation(U * E + 500)[:U * E].reshape(U, E), np.arange(U * E).reshape(U, E) % 22
    who = {k: dict(tag=f"t{i}", **W.V.RECIPE, seeds=list(W.SEEDS), sees=s, write=w, made_by="x", target_steps=5, checkpoint=f"c{i}", rows=[f"{i}w{u}" for u in range(U)], family="wide", practice="pp", learned_by="f") for i, (k, (s, w)) in enumerate(W.WHO.items())}
    best = dict(home=5, changed=3, other=4)                                                  # places of the factors 1.0, 0.3, 0.55
    t = dict(family="wide", who=dict(tag=W.TUNER, **W.V.RECIPE, seeds=list(range(64)), sees=False, write=47, checkpoint="d", rows=[f"d{u}" for u in range(64)], made_by="x", target_steps=5), pool=["near", W.NEAR], each=W.TUNE, code=dict.fromkeys(W.FILES, "f"), known=KNOWN, contents="nn",
             factors=W.FACTORS, conditions=W.CONDITIONS, sets=W.SETS, engine="e", loss={c: [[0.9 + 0.01 * abs(i - best[c]) + 0.001 * j for j in range(W.TUNERS)] for i in range(len(W.FACTORS))] for c in W.CONDITIONS})
    bank = {"kind": W.BANK, "digest": "d", "plan": W.same(ids), "origins": W.same(org), "tables and kinds": 22, "units": U, "each": E}
    m = W.plain(dict(family="wide", rules=RULES, rule15=FIFTEEN, bank=bank, files=dict.fromkeys(W.FILES, "f"), engine="e", who=who, arms=W.ARMS, grid=W.GRID, conditions=W.CONDITIONS, sets=W.SETS, claims=W.CLAIMS, tuning=t, factors=W.picks(W.plain(t)), fixed={k: "rule " + k for k in ("searched rule", W.RULE, *(f"grid {x}" for x in W.GRID))}))
    loss, draws = {}, {}
    for c in W.CONDITIONS:
        base, unit = r.uniform(0.6, 0.95, (U, E)), lambda: r.normal(0, 0.006, (U, 1))
        n = lambda x: (base + x + unit() + r.normal(0, 0.03, (U, E))).round(5)
        loss[c] = {A: n(0), Z: n(form[c]), B: n(seeing[c]), "searched rule": n(form[c] + 0.022), W.RULE: n(form[c] + 0.012), **{f"grid {x}": n(0.05) for x in W.GRID}}
        if blown:
            loss[c][B] = np.where(r.random((U, E)) < blown, 1.5, loss[c][A] + r.normal(0, 0.001, (U, E))).round(5)
            loss[c][A] = np.where(loss[c][B] == 1.5, 1.2, loss[c][A]).round(5)
        loss[c][O] = loss[c][B] if c == "home" else (loss[c][B] - tuned * (c == "changed") + r.normal(0, 0.002, (U, E))).round(5)
        loss[c][A][:failed] = 1.0 + r.normal(0, 0.001, (failed, E)).round(5)
        loss[c] = {k: v.tolist() for k, v in loss[c].items()}
        draws[c] = {k: scored(m, c, k, loss[c][k]) for k in loss[c]}
    d = dict(manifest=W.sealed(m), problems=ids.tolist(), origin=org.tolist(), names=[str(i) for i in range(22)], loss=loss, bound=draws, updates=W.UPDATES, process="p1", **{"judged by": {"engine": "e", "file": "f"}})
    return d, m, again(d)


def scored(m, c, k, x):
    """What the look writes down for every batch of an arm."""
    w, n = m["who"].get(k if k != O else B), W.BATCH
    e = [dict(condition=c, arm=k, units=list(range(i, i + n)), weights=w["rows"][i:i + n] if w else [m["fixed"][k]] * n, sees=w["sees"] if w else False, factor=m["factors"][c] if k == O else 1.0,
              draws=[f"{c}{i}{j}" for j in range(6)], rules=f"{c} {k if k != O or m['factors'][c] != 1.0 else B} {i}", losses=W.lost(x[i:i + n])) for i in range(0, W.UNITS, n)]
    return [dict(y, seal=W.bind(y)) for y in e]


def again(d):
    return dict(record=W.sealed(d["bound"]), batches=W.challenge(d), bound={c: {a: [b[i] for i in W.challenge(d) if i < len(b)] for a, b in x.items()} for c, x in d["bound"].items()}, engine="e", process="p2", updates=W.UPDATES // 4)


SAME = dict.fromkeys(W.CONDITIONS, 0.02)


@pytest.mark.parametrize("form,seeing,says", [(SAME, SAME, "both unfamiliar conditions; in the changed condition seeing is worth more than one tuned number"), (dict(home=0.02, changed=0.02, other=0.0), dict.fromkeys(SAME, 0.0), "'changed' only; that seeing is worth more than one tuned number is not shown"),
                                              (dict(home=0.02, changed=0.0, other=0.0), SAME, "not shown to carry over"), (dict(home=0.0, changed=0.02, other=0.02), SAME, "NOT CONFIRMED")])
def test_the_sentence_follows_what_was_planted(form, seeing, says):
    r = W.report(*made(form, seeing))
    assert says in r["conclusion"], r["conclusion"]
    for c in W.CONDITIONS:
        assert abs(r["conditions"][c]["lead of writing over"][Z]["mean"] - form[c]) < 0.004


def test_seeing_gets_no_credit_for_what_one_number_does():
    r = W.report(*made(SAME, SAME, tuned=0.02))
    assert "more than one tuned number is not shown" in r["conclusion"] and r["conditions"]["changed"]["lead of writing over"][B]["verdict"] == "SUPPORTED"


def test_a_worth_that_only_prevents_bad_endings_is_said_to_do_so():
    """The independent check of r2: the mean was above 0 because trainings that ended worse than they started ended a little less badly."""
    r = W.report(*made(SAME, SAME, blown=0.1))
    x = r["claims"]["changed: seeing against the sightless one with its best constant factor"]
    assert x["verdict"] == "SUPPORTED" and not x["bad endings capped at the start"]["low"] > 0 and "rest on trainings that end worse" in r["conclusion"] and "changed: seeing" in r["conclusion"].split("no gain")[1]
    assert "rest on trainings" not in W.report(*made(SAME, SAME))["conclusion"]


def test_failed_researchers_count():
    """Two of 64 that do not work at all take the lead's support away: nobody is left out."""
    r = W.report(*made(SAME, SAME, failed=2))
    x = r["claims"]["home: writing against 12 numbers"]
    assert x["verdict"] != "SUPPORTED" and x["median"] > 0.015 and r["conditions"]["home"]["units that end above 0.95"][A] == 2


def test_five_chances_are_paid_for():
    said = [W.test(np.random.default_rng(s).normal(0.0, 0.02, 64))["low"] > 0 for s in range(2000)]
    assert np.mean(said) < 0.012


def swap(d, a, b, *what):
    for k in what:
        d[k]["changed"][a], d[k]["changed"][b] = d[k]["changed"][b], d[k]["changed"][a]


def batch(d, a, i, f):
    """A batch changed and sealed anew, as somebody would who writes the record himself."""
    x = d["bound"]["changed"][a][i]
    f(x)
    x["seal"] = W.bind(x)


BROKEN = {"no factor for a condition": lambda d, m: m["factors"].pop("other"), "a factor that was not applied": lambda d, m: d["loss"]["changed"].__setitem__(O, copy.deepcopy(d["loss"]["changed"][B])),
          "a factor nobody registered": lambda d, m: m["factors"].__setitem__("home", 0.3), "losses of two arms exchanged": lambda d, m: swap(d, A, O, "loss"), "two arms exchanged with all that is bound to them": lambda d, m: swap(d, A, O, "loss", "bound"),
          "researchers in another order": lambda d, m: batch(d, A, 0, lambda x: x["weights"].reverse()), "one placeholder for the draws of all arms": lambda d, m: [batch(d, a, i, lambda x: x.update(draws=["x"] * 6)) for a in d["bound"]["changed"] for i in range(W.UNITS // W.BATCH)],
          "draws cut short": lambda d, m: [batch(d, a, 3, lambda x: x["draws"].pop()) for a in d["bound"]["changed"]], "a bill of zero": lambda d, m: d.__setitem__("updates", 0), "judged by another engine": lambda d, m: d["judged by"].__setitem__("engine", "z"),
          "the seeing one judged in the dark": lambda d, m: batch(d, A, 2, lambda x: x.update(sees=False)), "a batch changed after scoring": lambda d, m: d["bound"]["changed"][A][1].__setitem__("rules", "z"), "two arms with the same rules": lambda d, m: [batch(d, O, i, lambda x: x.update(rules=d["bound"]["changed"][B][i]["rules"])) for i in range(W.UNITS // W.BATCH)],
          "a batch missing": lambda d, m: d["bound"]["changed"][A].pop(), "seeds of an earlier look": lambda d, m: [x.__setitem__("seeds", list(range(3000, 3064))) for x in m["who"].values()], "the control observed": lambda d, m: m["who"][B].__setitem__("sees", True), "the older form writes too": lambda d, m: m["who"][Z].__setitem__("write", 47),
          "the control is the researcher": lambda d, m: m["who"][B].__setitem__("checkpoint", "c0"), "one practised less": lambda d, m: m["who"][Z].__setitem__("target_steps", 4), "a spent bank": lambda d, m: m["bank"].__setitem__("kind", "bank_second"),
          "an easier condition": lambda d, m: m["conditions"]["other"].__setitem__("scale", 0.5), "another claim": lambda d, m: m["claims"].popitem(), "another rule": lambda d, m: m["rules"].__setitem__("searched rule", [0.2] * 12), "a condition missing": lambda d, m: d["loss"].pop("other"),
          "one arm on other start weights": lambda d, m: batch(d, B, 1, lambda x: x["draws"].__setitem__(1, "x")), "one arm not traced": lambda d, m: d["bound"]["changed"].pop("grid 0.01"), "two conditions with the same draws": lambda d, m: d["bound"].__setitem__("other", {a: [dict(y, seal=W.bind(y)) for y in (dict(x, draws=z["draws"]) for x, z in zip(b, d["bound"]["changed"][a]))] for a, b in d["bound"]["other"].items()}),
          "problems exchanged between units": lambda d, m: d["problems"].reverse(), "a number missing": lambda d, m: d["loss"]["changed"][A][3].__setitem__(4, float("nan")), "numbers of one arm for another": lambda d, m: d["loss"]["changed"].__setitem__(B, d["loss"]["changed"][Z]),
          "a shorter grid": lambda d, m: d["loss"]["home"].pop("grid 0.05"), "other origins": lambda d, m: d["origin"][0].reverse()}
GOOD = {}


@pytest.mark.parametrize("what", list(BROKEN))
def test_broken_records_are_refused(what):
    GOOD.setdefault("x", made(SAME, SAME))
    d, m = json.loads(json.dumps(GOOD["x"][:2]))
    BROKEN[what](d, m)
    d["manifest"] = W.sealed(m)
    with pytest.raises(W.Refused):
        W.report(d, m, again(d))                                                             # refused for what is wrong with it, not for a replay that no longer fits


def test_another_manifest_and_a_spent_bank_are_refused(tmp_path, monkeypatch):
    d, m, g = GOOD.setdefault("x", made(SAME, SAME))
    with pytest.raises(W.Refused, match="another manifest"):
        W.report(dict(d, manifest="z"), m, g)
    monkeypatch.setattr(W.V, "MANIFESTS", str(tmp_path))
    json.dump(m, open(tmp_path / "confirm_z.json", "w"))
    json.dump({W.BANK: "earlier"}, open(tmp_path / "looks.json", "w"))
    with pytest.raises(W.Refused, match="spent"):
        W.run("z")


def test_the_trace_sees_problem_start_and_minibatches_and_not_the_researcher():
    from swm2.fleet import engine as F, pool as PO, recurse as RC
    from swm2.investigation import rule as R
    pool, usual = PO.Pool("practice", "cpu", torch.float64), F.Targets

    def trace(lr, streams=(("a", 0), ("a", 1)), name="t"):
        log = []
        F.Targets = W.tracing(F, log)
        try:
            RC.evaluate(F.fixed(R.inverse(lr=lr).to(torch.float64)[None].expand(2, -1)), pool, list(streams), "short", 2, 4, name=name)
        finally:
            F.Targets = usual
        return log
    a = trace(1e-3)
    assert len(a) == len(set(a)) == 2 and a == trace(1e-2)
    assert not set(a) & set(trace(1e-3, streams=(("a", 0), ("a", 2)))) and not set(a) & set(trace(1e-3, name="u")) and F.Targets is usual


FACTORS_FROM = {"12 numbers instead of 47": lambda t: t["who"].update(write=12), "researchers that see": lambda t: t["who"].update(sees=True), "other seeds": lambda t: t["who"].update(seeds=list(range(1, 65))),
                "seeds in another order": lambda t: t["who"]["seeds"].reverse(), "another recipe": lambda t: t["who"].update(steps=7), "one researcher twice": lambda t: t["who"]["rows"].__setitem__(1, t["who"]["rows"][0]),
                "another pool": lambda t: t.update(pool=["bank_third", "p"]), "other candidates": lambda t: t["factors"].pop(), "a condition missing": lambda t: t["loss"].pop("other"), "a researcher missing": lambda t: t["loss"]["changed"][0].pop(),
                "numbers that pick another factor": lambda t: t["loss"]["changed"].reverse(), "another family": lambda t: t.update(family="narrow"), "a checkpoint nobody knows": lambda t: t["who"].pop("checkpoint"),
                "older problems under the same name": lambda t: t.update(pool=["near", "stale"]), "another development tag": lambda t: t["who"].update(tag="48_other"), "other code": lambda t: t["code"].update({"confirm3.py": "z"}), "another engine": lambda t: t.update(engine="z"),
                "weights that do not repeat their losses": lambda t: t["known"]["again"][5].__setitem__(2, 0.5), "weights in another order": lambda t: t["known"]["again"].reverse(), "weights never judged again": lambda t: t.pop("known")}


@pytest.mark.parametrize("what", list(FACTORS_FROM))
def test_factors_stand_or_fall_with_the_numbers_behind_them(what):
    """R000016/F47: a complete record of the wrong researchers passed, and so did a factor that its own curve contradicts."""
    _, m, _ = GOOD.setdefault("x", made(SAME, SAME))
    m = json.loads(json.dumps(m))
    W.check_manifest(m)
    FACTORS_FROM[what](m["tuning"])
    with pytest.raises(W.Refused):
        W.check_manifest(m)


REPLAY = {"none": lambda r: r.clear(), "of another record": lambda r: r.update(record="z"), "of batches somebody liked": lambda r: r.update(batches=[0, 1, 2, 3]), "in the same process": lambda r: r.update(process="p1"),
          "with other losses": lambda r: r["bound"]["home"][A][0].update(losses="z"), "by another engine": lambda r: r.update(engine="z"), "without an arm": lambda r: r["bound"]["other"].pop(O), "without a bill": lambda r: r.update(updates=0)}


@pytest.mark.parametrize("what", list(REPLAY))
def test_no_reading_without_the_replay_the_record_asks_for(what):
    d, m, g = GOOD.setdefault("x", made(SAME, SAME))
    g = json.loads(json.dumps(g))
    REPLAY[what](g)
    with pytest.raises((W.Refused, KeyError)):
        W.report(d, m, g)


def test_weights_and_record_of_different_steps_or_orders_are_refused(tmp_path, monkeypatch):
    """R000017/F50: a run that dies between its two files leaves a finished record beside older weights."""
    from learn import mark

    from swm2.fleet import records as RD
    monkeypatch.setattr(RD, "RUNS", str(tmp_path))
    monkeypatch.setattr(W.V, "part", lambda tag, fam, sees: dict(tag=tag))
    P = torch.randn(4, 7)

    def write(a=256, weights=P, digests=True, tag="t", family="wide"):
        torch.save({"a": a, "P": weights}, tmp_path / f"learn_wide_{tag}.pt")
        json.dump({"planned": 256, "write": 47, "family": family, "curve": {"0": 0, "128": 0, "256": 0}, **({"weights": {"step": 256, "rows": [mark(x) for x in P]}} if digests else {})}, open(tmp_path / f"learn_wide_{tag}.json", "w"))
        return W.part(tag, "wide", True)
    assert write()["rows"] == [mark(x) for x in P]
    for bad in (dict(a=128), dict(weights=P.flip(0)), dict(weights=P + 1e-6), dict(digests=False), dict(family="varied")):
        with pytest.raises(W.Refused):
            write(**bad)
    write(digests=False, tag=W.TUNER)                                                        # the one older record; its weights are recognised by their losses instead


def test_the_trace_of_rules_hears_all_that_is_applied():
    """R000017/F51: a change in the very last chunk that touches only what the written function adds, while an earlier state wins, leaves every loss as it was and must still be heard."""
    import hashlib

    from swm2.fleet import engine as F, pool as PO, recurse as RC
    pool, c = PO.Pool("practice", "cpu", torch.float64), F.Controller(8, device="cpu", dtype=torch.float64, write=True)
    P, usual = c.fresh(0, 1), (F.decode, F.step, F.apply_written, F.research)

    def go(change, blow=True):
        said, w, n, got = hashlib.sha256(), c.bind(P), [0], []

        def who(x, h=None):
            z, h = w(x, h)
            n[0], z = n[0] + 1, z.clone()
            if n[0] >= 6 and blow:
                z[..., 0] = 1.25                                                             # the last chunk of 48 updates takes the largest steps there are: an earlier state is kept
            if n[0] == 6:
                z[..., 12 + 20 + 4 + 8] += change                                            # offset of what is added to the update
            return z, h
        who.early = w.early
        with W.heard(F, said) as listen:
            o, i = RC.evaluate(listen(who), pool, [("a", 0), ("a", 1)], "short", B=2, name="t", raw=True, grid=[(1, 32)])
        return o, said.hexdigest()
    a, b, x = go(0.0), go(0.0), go(0.01)
    assert torch.equal(a[0], b[0]) and a[1] == b[1]
    assert torch.equal(a[0], x[0]) and a[1] != x[1]
    assert (F.decode, F.step, F.apply_written, F.research) == usual
    plain = RC.evaluate(c.bind(P), pool, [("a", 0), ("a", 1)], "short", B=2, name="t", raw=True, grid=[(1, 32)])[0]
    assert torch.equal(plain, go(0.0, blow=False)[0])                                        # listening changes nothing


class Touched(Exception):
    pass


BEFORE = {"nothing": lambda m, e: None, "arms that practised on varied trainings": lambda m, e: [x.update(family="varied") for x in m["who"].values()], "a checkpoint exchanged after freezing": lambda m, e: e.update(disk="z"),
          "another pool under the old label": lambda m, e: e.update(near="z"), "a pool that contradicts its label": lambda m, e: e.update(broken=True), "other practice problems": lambda m, e: e.update(practice="z"),
          "one arm with other practice problems": lambda m, e: m["who"][A].update(practice="z"), "learned by another program": lambda m, e: [x.update(learned_by="z") for x in m["who"].values()], "code changed": lambda m, e: e.update(code="z")}


@pytest.mark.parametrize("what", list(BEFORE))
def test_nothing_touches_the_bank_before_all_other_inputs_are_checked(what, monkeypatch):
    """R000018/F53: the bank is replaced by something that cannot be constructed; only intact inputs get that far."""
    import learn

    from swm2.fleet import banks as BK, records as RD
    m, e = json.loads(json.dumps(GOOD.setdefault("x", made(SAME, SAME))[1])), dict(near="nn", practice="pp", disk="", broken=False, code="f")
    frozen = {x["tag"]: x for x in json.loads(json.dumps([*m["who"].values(), m["tuning"]["who"]]))}
    BEFORE[what](m, e)
    if what.startswith(("arms that", "one arm", "learned by")):
        frozen = {x["tag"]: x for x in [*m["who"].values(), m["tuning"]["who"]]}

    def contents(kind):
        if e["broken"]:
            raise RuntimeError("other problems than its digest says")
        return e[kind]

    def bank(*a):
        raise Touched
    monkeypatch.setattr(learn, "contents", contents)
    monkeypatch.setattr(BK, "Bank", bank)
    monkeypatch.setattr(RD, "SOURCE", "e")
    monkeypatch.setattr(W, "code", lambda: dict.fromkeys(W.FILES, e["code"]))
    monkeypatch.setattr(W, "part", lambda tag, fam, sees: dict(frozen[tag], **({"checkpoint": e["disk"]} if e["disk"] else {})))
    with pytest.raises(Touched if what == "nothing" else W.Refused):
        W.Look(m)


def test_a_pool_is_read_and_not_believed(tmp_path, monkeypatch):
    import hashlib

    from learn import contents

    from swm2.fleet import pool as PO
    monkeypatch.setattr(PO, "DIR", str(tmp_path))
    r = np.random.default_rng(0)
    d = {"X": r.normal(size=(5, 8, 3)).astype(np.float32), "y": r.integers(0, 3, (5, 8)), "Xq": r.normal(size=(5, 6, 3)).astype(np.float32), "yq": r.integers(0, 3, (5, 6)), "n": np.full(5, 8), "k": np.full(5, 3)}
    d["Xq"][0, :2], d["yq"][0, :2] = d["X"][0, :2], d["y"][0, :2]
    d = {k: torch.as_tensor(v) for k, v in d.items()} | {"origin": torch.zeros(5, dtype=torch.long), "names": ["t"]}
    d["digest"] = hashlib.sha256(b"".join(d[k].numpy().tobytes() for k in ("X", "y", "Xq", "yq", "n", "k"))).hexdigest()[:16]
    d["novel"] = torch.as_tensor(PO.novelty(d))
    assert d["novel"].tolist() == [4, 6, 6, 6, 6]
    torch.save(d, tmp_path / "near.pt")
    good = contents("near")
    for k, v in {"yq": d["yq"].flip(0), "novel": d["novel"] + 1}.items():
        torch.save({**d, k: v}, tmp_path / "near.pt")
        with pytest.raises(RuntimeError):
            contents("near")
    torch.save({**d, "origin": d["origin"] + 1}, tmp_path / "near.pt")                       # not covered by the label, but by the digest of everything
    assert contents("near") != good


def _launch(folder, runs, barrier, touched, says, die):
    """One launch of the look in a process of its own, with a bank that only notes that it was touched."""
    from swm2.fleet import banks as BK, records as RD
    W.V.MANIFESTS, W.TAKEN, RD.RUNS = folder, folder, runs
    looks = W.V.looks

    def read():
        x = looks()
        if barrier is not None and not waited:
            waited.append(1)
            barrier.wait(30)                                                                 # everybody has read that the bank is free before anybody goes on
        return x
    waited = []

    def bank(*a):
        with touched.get_lock():
            touched.value += 1
        if die:
            os._exit(9)
        raise Touched
    W.V.looks, BK.Bank = read, bank
    W.preflight = lambda m: W.need(m["name"] != "bad", "refused before the bank")
    W.check_manifest = lambda m, bank=True: None
    try:
        W.run(runs.split("/")[-1])
        says.put("ran")
    except Touched:
        says.put("touched")
    except W.Refused as e:
        says.put(str(e)[:40])


def test_of_two_launches_at_the_same_time_one_gets_the_bank_and_a_dead_one_has_used_it_up(tmp_path):
    """R000019/F56: both have read that nothing is spent; other names, other places for results. Then: killed while it opens the bank, started again. A failed preflight uses nothing up."""
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    for sub in ("race", "dead"):
        (tmp_path / sub).mkdir()
        for n in ("a", "b", "bad"):
            (tmp_path / sub / n).mkdir()
            json.dump({"name": n}, open(tmp_path / sub / f"confirm_{n}.json", "w"))
    json.dump({"bank_older": "x"}, open(tmp_path / "race" / "looks.json", "w"))

    def go(sub, names, barrier=None, die=False):
        touched, says, f = ctx.Value("i", 0), ctx.Queue(), str(tmp_path / sub)
        ps = [ctx.Process(target=_launch, args=(f, f"{f}/{n}", barrier, touched, says, die)) for n in names]
        [p.start() for p in ps]
        [p.join(60) for p in ps]
        return touched.value, sorted(says.get(timeout=5) for p in ps if p.exitcode == 0), [p.exitcode for p in ps]
    assert go("race", ["bad"])[0] == 0 and not os.path.exists(tmp_path / "race" / f"{W.BANK}.taken.json")
    n, said, _ = go("race", ["a", "b"], ctx.Barrier(2))
    assert n == 1 and said[1] == "touched" and "spent" in said[0]
    looks = json.load(open(tmp_path / "race" / "looks.json"))
    assert set(looks) == {"bank_older", W.BANK} and looks[W.BANK] == json.load(open(tmp_path / "race" / f"{W.BANK}.taken.json"))["manifest"]
    assert go("dead", ["a"], die=True)[0::2] == (1, [9])
    os.remove(tmp_path / "dead" / "looks.json")                                              # even if the list in the repository were lost
    n, said, _ = go("dead", ["b"])
    assert n == 0 and "spent" in said[0]

