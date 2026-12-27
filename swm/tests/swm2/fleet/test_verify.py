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
EVOLVED, SELF = "EVOLVED AGAINST FROZEN EDITOR", "SELF-EDITED AGAINST EQUALLY PRACTISED EDITOR"


def record(first=0, evolved=0.0, practised=0.0, memory=0.0, noise=0.004, seed=0, grow=0.0, idle=False, jump=0.0, shock=None):
    """``evolved``: what the weights of I1, I2 add to the worth of what they edit in generations 2 and 3; ``practised``: the same for the ordinarily practised editor;
    ``memory``: what a state handed over adds; ``grow``: what every edit adds to the recipient's worth; ``idle``: live and frozen editor do the very same;
    ``jump``: what the first edit adds once and for all; ``shock``: added to the live editor in one group of lineages (they share a practice schedule)."""
    r = np.random.default_rng([seed, first])
    evolved = evolved + (shock[first // L] if shock else 0)
    base = r.uniform(0.7, 1.0, (L, 4, Q))
    ids = np.repeat((np.arange(L * Q) + first * Q).reshape(L, 1, Q), 4, 1)
    tag = lambda *k: "-".join(map(str, (first, *k)))
    who, I0, rules = [[tag("R0", l, i) for i in range(4)] for l in range(L)], [tag("I0", l) for l in range(L)], {"adamw": "a", "searched": "s"}
    d = dict(name=f"t{first // L}", complete=True, generations=3, family="wide", arms=list(ARMS), lineages=list(range(first, first + L)), pool=[V.BANK, "digest"], plan="plan", grid=[[1, 32]], M=16, MR=16, deep=0.5, guard=[0.3, 0.1], recipient_B=8, start=5e-3, along=10.0, end=0.0, untrained=0.25, curved=0.0, early=True,
             prepared="p", prepared_digest="q", lr=1e-3, rules=rules, source="c", judged_updates=[Q], prepared_updates=1000.0, searched_updates=4800, R0={"loss": base.tolist(), "problems": ids.tolist(), "who": who},
             I0={"as_improver": (base * 0.95).tolist(), "networks": np.full((L, Q), 0.8).tolist(), "who": I0, "developed": [[f"{x}d{i}" for i in range(4)] for x in I0], "applied_all": [[f"{x}r{i}" for i in range(4)] for x in I0]}, gens=[])
    now, mem = {a: I0 for a in ("live", "line0", "lineS")}, None
    for g in range(1, 4):
        x = {k: [] for k in ("as_improver", "networks", "recipient", "editor", "who", "memory_in", "memory_out", "edit_all", "edit_rules", "applied", "applied_all", "developed")}
        for l in range(L):
            done = {}
            for a in ARMS:
                rec = now[a][l] if a in now else now["live"][l]
                ed = "rule " + rules[V.FIXED[a]] if a in V.FIXED else now["live"][l] if a in ("live", "live_mem") else now["lineS"][l] if a == "practised" else I0[l]
                m = mem[l] if mem and a.endswith("_mem") else "none"
                cause = (rec, I0[l] if idle and a == "live" else ed, m)
                if cause not in done:
                    gain = 0.05 + jump + grow * g + evolved * (g > 1 and cause[1] == now["live"][l]) + practised * (g > 1 and a == "practised") + memory * (m != "none") + r.normal(0, noise)
                    done[cause] = (gain, tag("D", g, l, len(done)))
                gain, name = done[cause]
                for k, v in dict(as_improver=(base[l] * (1 - gain)).tolist(), networks=[0.8 - gain / 10] * Q, recipient=rec, editor=ed, who=name, memory_in=m, memory_out="m" + name, edit_all="e" + name,
                                 edit_rules=[[gain] * 12] * 2, applied=[[[gain] * 12] * 2] * 4, applied_all=[name + "r" + str(i) for i in range(4)], developed=[name + "d" + str(i) for i in range(4)]).items():
                    x[k].append(v)
        n = L * len(ARMS)
        d["gens"].append(dict(x, steps=16, target_steps=100 * n, updates_edit=[100] * n, updates_worth=[70] * n, updates_networks=[Q * Q] * n, wall_s=1.0 + g))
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
        json.dump({"manifest": {k: D[0][k] for k in V.MANIFEST}, "lineages": {str(l): {"I0": d["I0"]["who"][i], "R0": d["R0"]["who"][i], "problems": V.same(d["R0"]["problems"][i][0])} for d in D for i, l in enumerate(d["lineages"])}}, open(tmp_path / "roster.json", "w"))
        for i, d in enumerate(D):
            for g in range(4):
                x = json.loads(json.dumps({k: d[k] for k in ("R0", "I0")} if g == 0 else {k: v for k, v in d["gens"][g - 1].items() if k != "wall_s"}))
                up = "start" if g < 2 else V.content({k: d["gens"][g - 2][k] for k in ("who", "memory_out")})
                json.dump(dict(name=f"t{i}", generation=g, lineages=d["lineages"], source=d["source"], parent=up, same={k: True for k in x}, content=V.content(x)), open(tmp_path / f"replay_t{i}_{g}.json", "w"))
            json.dump(after(i, copy.deepcopy(d)), open(tmp_path / f"lineages_t{i}.json", "w"))
        return [f"t{i}" for i in range(n)]
    f.path = tmp_path
    return f


def test_finds_a_planted_effect_and_its_size(put):
    r = V.report(put(evolved=0.02, grow=0.01))
    c = r["claims"]
    assert c[EVOLVED]["verdict"] == c[SELF]["verdict"] == "SUPPORTED" and abs(c[EVOLVED]["mean"] - 0.02) < 0.003 and c[EVOLVED]["units"] == 48
    assert r["conclusion"].startswith("RECURSIVE IMPROVEMENT") and "other practice schedules too" in r["conclusion"]


def test_no_effect_is_not_reported_as_one(put):
    v = [V.report(put(seed=s))["claims"][EVOLVED]["verdict"] for s in range(20)]
    assert v.count("SUPPORTED") <= 2


def test_more_practice_alone_is_not_called_recursion(put):
    r = V.report(put(evolved=0.02, practised=0.02, grow=0.01))
    assert r["claims"][EVOLVED]["verdict"] == "SUPPORTED" and r["claims"][SELF]["verdict"] != "SUPPORTED" and "MORE PRACTICE" in r["conclusion"]


def test_a_line_that_gets_worse_is_not_called_improvement(put):
    """The audit's example: every edit harms, the evolved editor only harms less."""
    r = V.report(put(evolved=0.012, grow=-0.02))
    assert r["claims"][EVOLVED]["verdict"] == "SUPPORTED" and r["conclusion"].startswith("NO RECURSIVE IMPROVEMENT")


def test_memory_alone_gives_the_editor_no_credit(put):
    c = V.report(put(memory=0.03))["claims"]
    assert c["memory alone, frozen ancestor"]["verdict"] == "SUPPORTED" and c[EVOLVED]["verdict"] != "SUPPORTED"


def test_editors_that_act_alike_are_a_null_and_not_an_error(put):
    r = V.report(put(idle=True))
    assert r["claims"][EVOLVED]["mean"] == 0 and r["claims"][EVOLVED]["verdict"] == "UNSUPPORTED"
    assert r["pairs where live and frozen editor made the same descendant (count as zero effect)"] == 96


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
        os.remove(put.path / "replay_t4_0.json")
    if what == "later generation came out differently":
        x = json.load(open(put.path / "replay_t3_3.json"))
        x["same"]["who"] = False
        json.dump(x, open(put.path / "replay_t3_3.json", "w"))
    with pytest.raises(V.Refused):
        V.report(names)


def test_a_gain_that_decays_is_not_called_sustained(put):
    """R000008/F24: I1 is much better than I0, everything after it goes down, the evolved editor only harms less."""
    r = V.report(put(evolved=0.012, grow=-0.02, jump=0.12))
    assert r["claims"]["I3 against I0 as improver"]["verdict"] == "SUPPORTED" and r["conclusion"].startswith("GAIN NOT SUSTAINED")


def test_a_shock_shared_by_a_group_is_not_48_units_for_other_schedules(put):
    """R000008/F25: three groups +0.03, three groups -0.01."""
    r = V.report(put(shock=[0.03, 0.03, 0.03, -0.01, -0.01, -0.01], grow=0.02))
    c = r["claims"][EVOLVED]
    assert c["verdict"] == "SUPPORTED" and not c["over groups"]["holds"] and c["over groups"]["low"] < 0 and c["over groups"]["units"] == 6
    assert "Shown only for the practice schedules drawn here" in r["conclusion"]


def test_the_order_of_the_files_does_not_matter(put):
    n = put(evolved=0.01, noise=0.02)
    assert V.report(n) == V.report(n[::-1])


def test_development_gives_numbers_without_a_verdict(put):
    r = V.report(put(n=1, evolved=0.02), registered=False)
    assert r["conclusion"].startswith("DEVELOPMENT") and not any("verdict" in x for x in r["claims"].values())


def test_losses_changed_after_the_replay_are_refused_and_the_clean_null_is_not(put):
    """R000009/F27: only the live editor's losses of generations 2 and 3 are made 3% lower; nothing else in the record betrays it."""
    def better(i, d):
        for g in (1, 2):
            for l in range(L):
                k = l * len(ARMS)
                d["gens"][g]["as_improver"][k] = (np.array(d["gens"][g]["as_improver"][k]) * 0.97).tolist()
        return d
    assert not V.report(put(noise=0))["conclusion"].startswith("RECURSIVE")
    names = put(noise=0, after=better)
    assert V.report(names, registered=False)["claims"][EVOLVED]["mean"] > 0.02                 # what it would have shown
    with pytest.raises(V.Refused, match="replay"):
        V.report(names)


@pytest.mark.parametrize("g", [0, 1, 2, 3])
@pytest.mark.parametrize("how", ["missing", "of another file", "other source", "other parent", "fields left out"])
def test_every_generation_needs_its_own_complete_replay(put, g, how):
    names, p = put(), put.path / f"replay_t2_{g}.json"
    x = json.load(open(p))
    if how == "missing":
        os.remove(p)
    else:
        y = json.load(open(put.path / f"replay_t3_{g}.json"))
        x = y if how == "of another file" else dict(x, **{"other source": {"source": "z"}, "other parent": {"parent": "z"}, "fields left out": {"same": {"who": True}}}[how])
        json.dump(x, open(p, "w"))
    with pytest.raises(V.Refused, match="replay|came out"):
        V.report(names)


def test_usefulness_for_other_schedules_needs_its_own_interval(put, monkeypatch):
    """R000009/F27: everything else holds over groups; the lead over the line of the best rule is +0.03 in three groups and -0.01 in three."""
    r = V.report(put(evolved=0.02, grow=0.01, noise=0.001))
    assert r["conclusion"].endswith("(groups as units)")
    real, D = V.test, np.repeat([0.03, 0.03, 0.03, -0.01, -0.01, -0.01], 8) + np.tile([1e-4, -1e-4], 24)
    n = []

    def test(d, group=None, margin=V.MARGIN):
        n.append(1)
        return real(D if len(n) == 8 else d, group, margin)                                  # the eighth contrast of the report: live line against the rule's line
    monkeypatch.setattr(V, "test", test)
    r = V.report(["t0", "t1", "t2", "t3", "t4", "t5"])
    use = r["claims"]["live line against a line edited by the searched rule for ever, last generation"]
    assert use["verdict"] == "SUPPORTED" and use["over groups"]["low"] < 0 and r["conclusion"].startswith("RECURSIVE IMPROVEMENT, also") and "Shown only for the practice schedules" in r["conclusion"]


def test_the_bill_counts_what_each_arm_needed(put):
    b = V.report(put())["updates per lineage"]
    assert b["live"]["to make"] == 1000 + 300 and b["lineS"]["to make"] == 1000 + 300 + 100 and b["practised"]["to make"] == 1000 + 300 + 100 + 200


def test_unequal_updates_between_arms_are_refused(put):
    def more(i, d):
        d["gens"][1]["updates_edit"][0] = 200
        return d
    with pytest.raises(V.Refused, match="updates"):
        V.report(put(change=more))
