"""The reader of the lineage records on made-up records whose truth is known, and on broken ones."""
import copy
import importlib.util
import json
import os

import numpy as np
import pytest

P = os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet", "verify_lineages.py")
spec = importlib.util.spec_from_file_location("verify_lineages", P)
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)
ARMS, L, Q = V.NEED, 8, 16
G, NET = "as improver", "as trainer of networks"
EVOLVED, SELF = "EVOLVED AGAINST FROZEN EDITOR", "SELF-EDITED AGAINST EQUALLY PRACTISED EDITOR"


def record(first=0, evolved=0.0, practised=0.0, memory=0.0, noise=0.004, seed=0, grow=0.0, idle=False, jump=0.0, shock=None, cost=(100, 100, 100), nets=0.1):
    """``evolved``: what the weights of I1, I2 add to the worth of what they edit in generations 2 and 3; ``practised``: the same for the ordinarily practised editor;
    ``memory``: what a state handed over adds; ``grow``: what every edit adds to the recipient's worth; ``idle``: live and frozen editor do the very same;
    ``jump``: what the first edit adds once and for all; ``nets``: how much of a gain shows in the networks that a descendant trains; ``shock``: added to the live editor in one group of lineages (they share a practice schedule)."""
    r = np.random.default_rng([seed, first])
    evolved = evolved + (shock[first // L] if shock else 0)
    base = r.uniform(0.7, 1.0, (L, 4, Q))
    ids = np.repeat((np.arange(L * Q) + first * Q).reshape(L, 1, Q), 4, 1)
    tag = lambda *k: "-".join(map(str, (first, *k)))
    who, I0, rules = [[tag("R0", l, i) for i in range(4)] for l in range(L)], [tag("I0", l) for l in range(L)], {"worth adamw": "a", "worth searched": "s", "networks adamw": "an", "networks searched": "sn"}
    d = dict(name=f"t{first // L}", complete=True, generations=3, family="wide", arms=list(ARMS), lineages=list(range(first, first + L)), pool=[V.BANK, "digest"], plan="plan", grid=[[1, 32]], M=16, MR=16, deep=0.5, guard=[0.3, 0.1], recipient_B=8, start=5e-3, along=10.0, end=0.0, untrained=0.25, curved=0.0, each=1, length=16, inputs={"practice": "x", "recipients": "y"}, draws="z", early=True,
             prepared="p", prepared_digest="q", lr=1e-3, rules=rules, rules_for_this_recipe=True, recipe="opponents_line_wide_x", search="checked", source="c", judged_updates=[Q], prepared_updates=1000.0, prepared_total=64000, searched_updates=4800, updates_start=dict(R0=L * 4 * Q * Q, I0=L * (5000 + Q * Q), padding=0, made=L * 5 * Q * Q + L * 5000), R0={"loss": base.tolist(), "problems": ids.tolist(), "who": who},
             I0={"updates_worth": [5000] * L, "as_improver": (base * 0.95).tolist(), "networks": np.full((L, Q), 0.8).tolist(), "who": I0, "developed": [[f"{x}d{i}" for i in range(4)] for x in I0], "applied_all": [[f"{x}r{i}" for i in range(4)] for x in I0]}, gens=[])
    now, mem = {a: I0 for a in V.LINES}, None
    for g in range(1, 4):
        x = {k: [] for k in ("as_improver", "networks", "recipient", "editor", "who", "memory_in", "memory_out", "edit_all", "edit_rules", "applied", "applied_all", "developed")}
        for l in range(L):
            done = {}
            for a in ARMS:
                rec = now[a][l] if a in now else now["live"][l]
                ed = "rule " + rules[V.FIXED[a]] if a in V.FIXED else now["live"][l] if a in ("live", "live_mem") else now[V.PRACTISED[a]][l] if a in V.PRACTISED else I0[l]
                m = mem[l] if mem and a.endswith("_mem") else "none"
                cause = (rec, I0[l] if idle and a == "live" else ed, m)
                if cause not in done:
                    gain = 0.05 + jump + grow * g + evolved * (g > 1 and cause[1] == now["live"][l]) + practised * (g > 1 and a in V.PRACTISED) + memory * (m != "none") + r.normal(0, noise)
                    done[cause] = (gain, tag("D", g, l, len(done)))
                gain, name = done[cause]
                for k, v in dict(as_improver=(base[l] * (1 - gain)).tolist(), networks=[0.8 - nets * gain] * Q, recipient=rec, editor=ed, who=name, memory_in=m, memory_out="m" + name, edit_all="e" + name,
                                 edit_rules=[[gain] * 12] * 2, applied=[[[gain] * 12] * 2] * 4, applied_all=[name + "r" + str(i) for i in range(4)], developed=[name + "d" + str(i) for i in range(4)]).items():
                    x[k].append(v)
        n = L * len(ARMS)
        d["gens"].append(dict(x, steps=16, target_steps=cost[g - 1] * n, updates_edit=[cost[g - 1]] * n, updates_worth=[5000] * n, updates_networks=[Q * Q] * n, updates_made=(cost[g - 1] + 5000 + Q * Q) * n, wall_s=1.0 + g))
        at = lambda k, a: [x[k][l * len(ARMS) + ARMS.index(a)] for l in range(L)]
        now, mem = {a: at("who", a) for a in now}, at("memory_out", "live")
    return d


@pytest.fixture
def put(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "RUNS", str(tmp_path))
    monkeypatch.setattr(V, "EACH", Q)

    monkeypatch.setattr(V, "ROSTER", str(tmp_path / "roster.json"))

    def f(n=6, change=lambda i, d: d, after=lambda i, d: d, **kw):
        """``change`` before the roster is written (it is part of the plan), ``after``: a record that differs from what was planned or replayed."""
        D = [change(i, record(first=8 * i, **kw)) for i in range(n)]
        json.dump({"manifest": {k: D[0][k] for k in (*V.MANIFEST, "rules_for_this_recipe", "recipe", "search")}, "lineages": {str(l): {"I0": d["I0"]["who"][i], "R0": d["R0"]["who"][i], "problems": V.same(d["R0"]["problems"][i][0])} for d in D for i, l in enumerate(d["lineages"])}, "trial": ["never a recipient"]}, open(tmp_path / "roster.json", "w"))
        for i, d in enumerate(D):
            for g in range(4):
                x = json.loads(json.dumps({k: d[k] for k in ("updates_start", "R0", "I0")} if g == 0 else {k: v for k, v in d["gens"][g - 1].items() if k != "wall_s"}))
                up = "start" if g < 2 else V.content({k: d["gens"][g - 2][k] for k in ("who", "memory_out")})
                u = d["updates_start"]["made"] if g == 0 else x["updates_made"]
                f.receipt("run", i, g, "a", lineages=d["lineages"], finished=True, updates_made=u)
                f.receipt("replay", i, g, "r", lineages=d["lineages"], finished=True, updates_made=u, source=d["source"], parent=up, same={k: True for k in x}, content=V.content(x))
            d["attempts"] = ["a"] * 4
            json.dump(after(i, copy.deepcopy(d)), open(tmp_path / f"lineages_t{i}.json", "w"))
        return [f"t{i}" for i in range(n)]

    def receipt(kind, i, g, attempt, **kw):
        json.dump(dict(kind=kind, name=f"t{i}", generation=g, attempt=attempt, **kw), open(tmp_path / f"attempt_{kind}_t{i}_{g}_{attempt}.json", "w"))
    f.path, f.receipt = tmp_path, receipt
    return f


def test_finds_a_planted_effect_and_its_size(put):
    r = V.report(put(evolved=0.02, grow=0.01))
    c = r[G]["claims"]
    assert c[EVOLVED]["verdict"] == c[SELF]["verdict"] == "SUPPORTED" and abs(c[EVOLVED]["mean"] - 0.02) < 0.003 and c[EVOLVED]["units"] == 48
    assert r[G]["conclusion"].startswith("RECURSIVE IMPROVEMENT") and "other practice schedules too" in r[G]["conclusion"]


def test_no_effect_is_not_reported_as_one(put):
    """The whole registered course: the check after 24 lineages, and all 48 where it says go on."""
    v = []
    for s in range(20):
        try:
            v.append(V.report(put(n=3, seed=s, noise=0.012)))
        except V.Refused as e:
            assert "GO ON" in str(e)
            v.append(V.report(put(seed=s, noise=0.012)))
    n = [r["lineages"] for r in v]
    assert 24 in n and 48 in n and sum(r[o]["claims"][EVOLVED]["verdict"] == "SUPPORTED" for r in v for o in (G, NET)) <= 2


def test_more_practice_alone_is_not_called_recursion(put):
    r = V.report(put(evolved=0.02, practised=0.02, grow=0.01))
    assert r[G]["claims"][EVOLVED]["verdict"] == "SUPPORTED" and r[G]["claims"][SELF]["verdict"] != "SUPPORTED" and "MORE PRACTICE" in r[G]["conclusion"]


def test_a_line_that_gets_worse_is_not_called_improvement(put):
    """The audit's example: every edit harms, the evolved editor only harms less."""
    r = V.report(put(evolved=0.012, grow=-0.02))
    assert r[G]["claims"][EVOLVED]["verdict"] == "SUPPORTED" and r[G]["conclusion"].startswith("NO RECURSIVE IMPROVEMENT")


def test_memory_alone_gives_the_editor_no_credit(put):
    c = V.report(put(n=3, memory=0.03))[G]["claims"]
    assert c["memory alone, frozen ancestor"]["verdict"] == "SUPPORTED" and c[EVOLVED]["verdict"] != "SUPPORTED"


def test_editors_that_act_alike_are_a_null_and_not_an_error(put):
    r = V.report(put(n=3, idle=True))
    assert r[G]["claims"][EVOLVED]["mean"] == 0 and r[G]["claims"][EVOLVED]["verdict"] == "UNSUPPORTED"
    assert r["pairs where live and frozen editor made the same descendant (count as zero effect)"] == 48


def test_every_broken_record_is_refused():
    d = record(evolved=0.02)
    V.read(d)
    out = V.damage(d)
    assert len(out) >= 18 and all(x.startswith("refused") for x in out.values()), out


@pytest.mark.parametrize("what", ["one file six times", "a file missing", "development bank", "other settings", "other source", "problems shared by two files", "relabelled copy of a file", "losses of the first editor changed", "start not replayed", "later generation came out differently"])
def test_only_the_registered_set_gets_a_verdict(put, what):
    def after(i, d):
        if what == "development bank":
            d["pool"] = ["bank_trial", "digest"]
        if i == 3 and what == "other settings":
            d["M"] = 24
        if i == 3 and what == "other source":
            d["source"] = "d"
        if i == 3 and what == "problems shared by two files":
            d["R0"]["problems"] = record(first=0)["R0"]["problems"]
        if i == 1 and what == "relabelled copy of a file":                                   # R000008/F25: other numbers and problems, the same lineages
            new, d = d, record(first=0)
            d.update(lineages=new["lineages"], name=new["name"])
            d["R0"]["problems"] = new["R0"]["problems"]
        if what == "losses of the first editor changed":                                     # R000008/F24
            d["I0"]["as_improver"] = (np.array(d["R0"]["loss"]) * 1.1).tolist()
        return d
    names = put(after=after)
    names = [names[0]] * 6 if what == "one file six times" else names[:5] if what == "a file missing" else names
    if what == "start not replayed":
        os.remove(put.path / "attempt_replay_t4_0_r.json")
    if what == "later generation came out differently":
        x = json.load(open(put.path / "attempt_replay_t3_3_r.json"))
        x["same"]["who"] = False
        json.dump(x, open(put.path / "attempt_replay_t3_3_r.json", "w"))
    with pytest.raises(V.Refused):
        V.report(names)


def test_a_gain_that_decays_is_not_called_sustained(put):
    """R000008/F24: I1 is much better than I0, everything after it goes down, the evolved editor only harms less."""
    r = V.report(put(evolved=0.012, grow=-0.02, jump=0.12))
    assert r[G]["claims"]["I3 against I0"]["verdict"] == "SUPPORTED" and r[G]["conclusion"].startswith("GAIN NOT SUSTAINED")


def test_a_shock_shared_by_a_group_is_not_48_units_for_other_schedules(put):
    """R000008/F25: three groups +0.03, three groups -0.01."""
    r = V.report(put(shock=[0.03, 0.03, 0.03, -0.01, -0.01, -0.01], grow=0.02))
    c = r[G]["claims"][EVOLVED]
    assert c["verdict"] == "SUPPORTED" and not c["over groups"]["holds"] and c["over groups"]["low"] < 0 and c["over groups"]["units"] == 6
    assert "Shown only for the practice schedules drawn here" in r[G]["conclusion"]


def test_the_order_of_the_files_does_not_matter(put):
    n = put(evolved=0.01, noise=0.02)
    assert V.report(n) == V.report(n[::-1])


def test_development_gives_numbers_without_a_verdict(put):
    r = V.report(put(n=1, evolved=0.02), registered=False)
    assert r[G]["conclusion"].startswith("DEVELOPMENT") and not any("verdict" in x for x in r[G]["claims"].values())


def test_losses_changed_after_the_replay_are_refused_and_the_clean_null_is_not(put):
    """R000009/F27: only the live editor's losses of generations 2 and 3 are made 3% lower; nothing else in the record betrays it."""
    def better(i, d):
        for g in (1, 2):
            for l in range(L):
                k = l * len(ARMS)
                d["gens"][g]["as_improver"][k] = (np.array(d["gens"][g]["as_improver"][k]) * 0.97).tolist()
        return d
    assert V.report(put(n=3, noise=0))[G]["conclusion"].startswith("ENDED")
    names = put(noise=0, after=better)
    assert V.report(names, registered=False)[G]["claims"][EVOLVED]["mean"] > 0.02                 # what it would have shown
    with pytest.raises(V.Refused, match="replay"):
        V.report(names)


@pytest.mark.parametrize("g", [0, 1, 2, 3])
@pytest.mark.parametrize("how", ["missing", "of another file", "other source", "other parent", "fields left out"])
def test_every_generation_needs_its_own_complete_replay(put, g, how):
    names, p = put(), put.path / f"attempt_replay_t2_{g}_r.json"
    x = json.load(open(p))
    if how == "missing":
        os.remove(p)
    else:
        y = json.load(open(put.path / f"attempt_replay_t3_{g}_r.json"))
        x = y if how == "of another file" else dict(x, **{"other source": {"source": "z"}, "other parent": {"parent": "z"}, "fields left out": {"same": {"who": True}}}[how])
        json.dump(x, open(p, "w"))
    with pytest.raises(V.Refused, match="replay|came out|receipt"):
        V.report(names)


@pytest.mark.parametrize("share", [0, 0.5])
@pytest.mark.parametrize("g", [0, 3])
def test_a_replay_whose_updates_are_left_out_is_refused(put, g, share):
    """R000011/F34: parent, content and comparison all agree, only the count of the replay is smaller."""
    names, p = put(), put.path / f"attempt_replay_t2_{g}_r.json"
    x = json.load(open(p))
    json.dump(dict(x, updates_made=int(x["updates_made"] * share)), open(p, "w"))
    with pytest.raises(V.Refused, match="add up"):
        V.report(names)


def test_every_try_is_charged_once(put):
    names = put(evolved=0.02, grow=0.01)
    one, x = V.report(names), json.load(open(put.path / "attempt_replay_t2_2_r.json"))
    u, bill = x["updates_made"], one["updates"]["research"]
    x = {k: v for k, v in x.items() if k not in ("kind", "name", "generation", "attempt")}
    put.receipt("replay", 2, 2, "s", **x)                                                    # a second valid replay costs as much again and is no further evidence
    two = V.report(names)
    assert two["updates"]["research"]["replays"] == bill["replays"] + u and two[G]["claims"] == one[G]["claims"] and two[G]["conclusion"] == one[G]["conclusion"]
    put.receipt("run", 2, 2, "b", lineages=x["lineages"], finished=False, updates_made=None)     # killed: in full
    put.receipt("run", 2, 3, "c", lineages=x["lineages"], finished=False, updates_made=11)       # stopped after 11 updates
    r = V.report(names)["updates"]["research"]
    assert r["interrupted tries"] == u + 11 and r["total"] == bill["total"] + 2 * u + 11
    put.receipt("run", 2, 2, "d", lineages=x["lineages"], finished=True, updates_made=u)         # finished twice, one of the two stored: a choice
    with pytest.raises(V.Refused, match="exactly one stored try"):
        V.report(names)
    os.remove(put.path / "attempt_run_t2_2_d.json")
    put.receipt("replay", 2, 2, "e", **dict(x, same={**x["same"], "who": False}))                # not outvoted by the two that agreed
    with pytest.raises(V.Refused, match="came out differently"):
        V.report(names)


def test_usefulness_for_other_schedules_needs_its_own_interval(put, monkeypatch):
    """R000009/F27: everything else holds over groups; the lead over the line of the best rule is +0.03 in three groups and -0.01 in three."""
    r = V.report(put(evolved=0.02, grow=0.01, noise=0.001))
    assert r[G]["conclusion"].endswith("(groups as units)")
    real, D = V.test, np.repeat([0.03, 0.03, 0.03, -0.01, -0.01, -0.01], 8) + np.tile([1e-4, -1e-4], 24)
    n = []

    def test(d, group=None, margin=V.MARGIN):
        n.append(1)
        return real(D if len(n) == 7 else d, group, margin)                                  # the seventh contrast of the report: live line against the rule's line
    monkeypatch.setattr(V, "test", test)
    r = V.report(["t0", "t1", "t2", "t3", "t4", "t5"])
    use = r[G]["claims"]["live line against a line edited by the searched rule for ever, last generation"]
    assert use["verdict"] == "SUPPORTED" and use["over groups"]["low"] < 0 and r[G]["conclusion"].startswith("RECURSIVE IMPROVEMENT, also") and "Shown only for the practice schedules" in r[G]["conclusion"]


def test_the_bill_counts_what_each_arm_needed(put):
    """R000010/F31: prefixes generation by generation as they were, shared search, and everything that was made."""
    r = V.report(put(cost=(100, 100, 400), evolved=0.02, grow=0.01))["updates"]
    b, n = r["per lineage and arm"], 48 * len(ARMS)
    assert b["live"] == {"deployment": 600, "to make": 1600} and b["lineS"]["to make"] == 1000 + 600 + 100 and b["practised"]["deployment"] == 600 + 200
    q = r["research"]
    assert q["generations, all arms, with judging"] == n * (600 + 3 * (5000 + Q * Q)) and q["replays"] == q["start"] + q["generations, all arms, with judging"] and q["interrupted tries"] == 0 and q["total"] == sum(v for k, v in q.items() if k != "total")


@pytest.mark.parametrize("what", ["all arms halved", "judging left out", "start left out"])
def test_a_bill_that_does_not_add_up_is_refused(put, what):
    def less(i, d):
        if what == "start left out":
            d["updates_start"]["made"] = 0
        for x in d["gens"]:
            if what == "all arms halved":
                x["updates_edit"] = [v // 2 for v in x["updates_edit"]]
            if what == "judging left out":
                x["updates_made"] = x["target_steps"]
        return d
    with pytest.raises(V.Refused, match="add up"):
        V.report(put(change=less))


def test_one_helpful_generation_is_a_net_gain_and_not_repeated_improvement(put):
    """R000010/F30: worth 0.05, 0.04, 0.07, 0.06; only the edit of generation 2 helps."""
    r = V.report(put(evolved=0.04, grow=-0.01, noise=0))
    assert r[G]["claims"]["live edit against no edit, generations 2 and 3"]["mean"] == pytest.approx(0.01, abs=1e-6)
    assert r[G]["conclusion"].startswith("NET GAIN") and r[G]["each generation"]["generation 3"]["edit against no edit"]["mean"] < 0 < r[G]["each generation"]["generation 2"]["edit against no edit"]["mean"]
    assert V.report(put(evolved=0.02, grow=0.01))[G]["conclusion"].startswith("RECURSIVE IMPROVEMENT")


def test_an_open_comparison_is_not_called_equal(put, monkeypatch):
    names, real, n = put(evolved=0.02, grow=0.01), V.test, []
    wide = np.tile([0.06, -0.05], 24)

    def test(d, group=None, margin=V.MARGIN):
        n.append(1)
        return real(wide if len(n) == 7 else d, group, margin)
    monkeypatch.setattr(V, "test", test)
    r = V.report(names)
    assert r[G]["claims"]["live line against a line edited by the searched rule for ever, last generation"]["verdict"] == "INCONCLUSIVE" and "stays open" in r[G]["conclusion"]


def test_unequal_updates_between_arms_are_refused(put):
    def more(i, d):
        d["gens"][1]["updates_edit"][0] = 200
        return d
    with pytest.raises(V.Refused, match="updates"):
        V.report(put(change=more))


def test_recipients_of_the_trials_are_refused(put):
    """R000012/F35, once more by the reader."""
    names, p = put(evolved=0.02, grow=0.01), put.path / "roster.json"
    V.report(names)
    ro = json.load(open(p))
    json.dump(dict(ro, trial=[ro["lineages"]["9"]["R0"][3]]), open(p, "w"))
    with pytest.raises(V.Refused, match="used before"):
        V.report(names)


@pytest.mark.parametrize("k", [dict(rules_for_this_recipe=False), dict(recipe="opponents_line_wide_y"), dict(recipe=None)])
def test_rules_of_another_recipe_are_refused(put, k):
    """R000013/F40, once more by the reader: in one file only, and in all files with the roster."""
    with pytest.raises(V.Refused, match="other settings|another recipe"):
        V.report(put(after=lambda i, d: {**d, **k} if i == 4 else d))
    if k.get("recipe") != "opponents_line_wide_y":
        with pytest.raises(V.Refused, match="another recipe"):
            V.report(put(change=lambda i, d: {**d, **k}))


def test_each_outcome_has_its_own_sentence_and_its_own_opponents(put):
    r = V.report(put(evolved=0.02, grow=0.01, nets=0.0))                                     # better improvers that train networks no better
    assert r[G]["conclusion"].startswith("RECURSIVE IMPROVEMENT") and r[NET]["conclusion"].startswith("NO RECURSIVE")
    r = V.report(put(evolved=0.02, grow=0.01, nets=0.8))
    assert r[NET]["conclusion"].startswith("RECURSIVE IMPROVEMENT") and abs(r[NET]["claims"][EVOLVED]["mean"] - 0.02) < 0.003

    def better(which):
        def f(i, d):                                                                         # the rule searched for ``which`` leaves networks 0.05 better than anybody else's
            for x in d["gens"]:
                for l in range(L):
                    who = x["who"][l * len(ARMS) + ARMS.index("searched" + which)]           # in generation 1 the rule's own line has the same descendant
                    for i in range(l * len(ARMS), (l + 1) * len(ARMS)):
                        if x["who"][i] == who:
                            x["networks"][i] = [0.5] * Q
            return d
        return f
    N = V.report(put(evolved=0.02, grow=0.01, nets=0.8, change=better("N")))
    assert N[NET]["claims"]["live against searched"]["mean"] < -0.1 < 0 < N[G]["claims"]["live against searched"]["mean"]
    old = V.report(put(evolved=0.02, grow=0.01, nets=0.8, change=better("")))
    assert old[NET]["claims"]["live against searched"]["mean"] > 0


def test_intervals_allow_for_two_chances():
    d = np.random.default_rng(0).normal(0, 1, 48)
    from scipy import stats
    lo, hi = V.interval(d)
    assert (hi - lo) / 2 == pytest.approx(stats.t.ppf(0.9875, 47) * d.std(ddof=1) / np.sqrt(48))


@pytest.mark.parametrize("k", [dict(search="another"), dict(search=None)])
def test_rules_of_a_search_that_the_roster_did_not_check_are_refused(put, k):
    """R000015/F46: the digest of the checked search is part of the roster."""
    with pytest.raises(V.Refused, match="another search"):
        V.report(put(after=lambda i, d: {**d, **k} if i == 4 else d))
    if k["search"] is None:
        with pytest.raises(V.Refused, match="another search"):
            V.report(put(change=lambda i, d: {**d, **k}))


def test_the_check_after_half_can_end_an_experiment_but_shows_nothing_else(put):
    """Amendment 13: no lead at all ends it after 24 lineages; a real one goes on, and the refusal contains no number of the result."""
    r = V.report(put(n=3))
    assert all(r[o]["conclusion"].startswith("ENDED AFTER 24") and "NO RECURSIVE IMPROVEMENT SHOWN" in r[o]["conclusion"] for o in (G, NET)) and r["lineages"] == 24
    with pytest.raises(V.Refused, match="GO ON") as e:
        V.report(put(n=3, evolved=0.02, grow=0.01))
    assert "0.0" not in str(e.value)
    assert V.report(put(evolved=0.02, grow=0.01))["lineages"] == 48


def test_an_experiment_that_should_have_ended_gets_no_second_half(put):
    with pytest.raises(V.Refused, match="ended this experiment"):
        V.report(put(noise=0.001))
    for n in (2, 4, 5):
        with pytest.raises(V.Refused, match="0-47"):
            V.report(put(n=n))


def test_how_often_the_check_ends_an_experiment():
    r, W = np.random.default_rng(0), lambda lead, sd: {"live": r.normal(lead, sd, (24, 1)) * np.ones((1, 3)), "frozen0": np.zeros((24, 3))}
    ends = lambda a, b, n=2000: np.mean([V.futile({"x": W(*a), "y": W(*b)}) for _ in range(n)])
    assert ends((0.005, 0.003), (0.0, 0.003)) < 0.01                                          # a true lead of the margin in one outcome is hardly ever given up
    assert ends((0.0, 0.0025), (0.0, 0.006)) > 0.7                                            # no lead: mostly over after half, at the spread of the trial lineages
