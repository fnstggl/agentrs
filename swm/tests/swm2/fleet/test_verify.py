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


def record(first=0, evolved=0.0, practised=0.0, memory=0.0, noise=0.004, seed=0, grow=0.0, idle=False):
    """``evolved``: what the weights of I1, I2 add to the worth of what they edit in generations 2 and 3; ``practised``: the same for the ordinarily practised editor;
    ``memory``: what a state handed over adds; ``grow``: what every edit adds to the recipient's worth; ``idle``: live and frozen editor do the very same."""
    r = np.random.default_rng([seed, first])
    base = r.uniform(0.7, 1.0, (L, 4, Q))
    ids = np.repeat((np.arange(L * Q) + first * Q).reshape(L, 1, Q), 4, 1)
    tag = lambda *k: "-".join(map(str, (first, *k)))
    who, I0, rules = [[tag("R0", l, i) for i in range(4)] for l in range(L)], [tag("I0", l) for l in range(L)], {"adamw": "a", "searched": "s"}
    d = dict(name="x", complete=True, generations=3, family="wide", arms=list(ARMS), lineages=list(range(first, first + L)), pool=[V.BANK, "digest"], M=16, MR=16, deep=0.5, guard=[0.3, 0.1], recipient_B=8, start=5e-3, along=10.0,
             prepared="p", prepared_digest="q", lr=1e-3, rules=rules, source="c", R0={"loss": base.tolist(), "problems": ids.tolist(), "who": who},
             I0={"as_improver": (base * 0.95).tolist(), "networks": np.full((L, Q), 0.8).tolist(), "who": I0}, gens=[])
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
                    gain = 0.05 + grow * g + evolved * (g > 1 and cause[1] == now["live"][l]) + practised * (g > 1 and a == "practised") + memory * (m != "none") + r.normal(0, noise)
                    done[cause] = (gain, tag("D", g, l, len(done)))
                gain, name = done[cause]
                for k, v in dict(as_improver=(base[l] * (1 - gain)).tolist(), networks=[0.8 - gain / 10] * Q, recipient=rec, editor=ed, who=name, memory_in=m, memory_out="m" + name, edit_all="e" + name,
                                 edit_rules=[[gain] * 12] * 2, applied=[[[gain] * 12] * 2] * 4, applied_all=[name + "r" + str(i) for i in range(4)], developed=[name + "d" + str(i) for i in range(4)]).items():
                    x[k].append(v)
        d["gens"].append(dict(x, steps=16, target_steps=1))
        at = lambda k, a: [x[k][l * len(ARMS) + ARMS.index(a)] for l in range(L)]
        now, mem = {a: at("who", a) for a in now}, at("memory_out", "live")
    return d


@pytest.fixture
def put(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "RUNS", str(tmp_path))
    monkeypatch.setattr(V, "EACH", Q)

    def f(n=6, change=lambda i, d: d, **kw):
        for i in range(n):
            json.dump(change(i, record(first=8 * i, **kw)), open(tmp_path / f"lineages_t{i}.json", "w"))
        return [f"t{i}" for i in range(n)]
    return f


def test_finds_a_planted_effect_and_its_size(put):
    r = V.report(put(evolved=0.02, grow=0.01))
    c = r["claims"]
    assert c[EVOLVED]["verdict"] == c[SELF]["verdict"] == "SUPPORTED" and abs(c[EVOLVED]["mean"] - 0.02) < 0.003 and c[EVOLVED]["units"] == 48
    assert r["conclusion"].startswith("RECURSIVE IMPROVEMENT")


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


@pytest.mark.parametrize("what", ["one file six times", "a file missing", "development bank", "other settings", "other source", "problems shared by two files"])
def test_only_the_registered_set_gets_a_verdict(put, what):
    def change(i, d):
        if what == "development bank":
            d["pool"] = ["bank_trial", "digest"]
        if i == 3 and what == "other settings":
            d["M"] = 24
        if i == 3 and what == "other source":
            d["source"] = "d"
        if i == 3 and what == "problems shared by two files":
            d["R0"]["problems"] = record(first=0)["R0"]["problems"]
        return d
    names = put(change=change)
    names = [names[0]] * 6 if what == "one file six times" else names[:5] if what == "a file missing" else names
    with pytest.raises(V.Refused):
        V.report(names)


def test_development_gives_numbers_without_a_verdict(put):
    r = V.report(put(n=1, evolved=0.02), registered=False)
    assert r["conclusion"].startswith("DEVELOPMENT") and not any("verdict" in x for x in r["claims"].values())
