"""The reader of the lineage records on made-up records whose truth is known, and on broken ones."""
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


def record(first=0, evolved=0.0, memory=0.0, noise=0.004, seed=0):
    """``evolved``: what evolved weights add to the worth in generations 2 and 3; ``memory``: what the live memory adds to anybody who has it."""
    r, A = np.random.default_rng([seed, first]), len(ARMS)
    base = r.uniform(0.7, 1.0, (L, 4, Q))
    ids = np.repeat(r.integers(0, 10 ** 6, (L, 1, Q)), 4, 1)
    tag = lambda *k: "-".join(map(str, (first, *k)))
    who = [[tag("R0", l, i) for i in range(4)] for l in range(L)]
    I0 = [tag("I0", l) for l in range(L)]
    d = dict(name="x", complete=True, arms=list(ARMS), lineages=list(range(first, first + L)), pool=["unseen", ""], M=16, MR=16, R0={"loss": base.tolist(), "problems": ids.tolist(), "who": who},
             I0={"as_improver": (base * 0.95).tolist(), "networks": np.full((L, Q), 0.8).tolist(), "who": I0}, gens=[])
    parent = I0
    for g in range(1, 4):
        W, E, AP, N, x = [], [], [], [], dict(steps=16, changed=[True] * (L * A), recipient=[], editor=[], who=[], developed=[])
        for l in range(L):
            z0, zl, own = r.normal(size=(2, 12)), r.normal(size=(2, 12)), r.normal(0, noise, len(ARMS) + 1)
            for i, a in enumerate(ARMS):
                ev, me, froz = a in ("live", "live_nomem") and g > 1, a in ("live", "frozen0_mem") and g > 1, a in ("frozen0", "renamed0")
                gain = 0.05 + evolved * ev + memory * me + own[ARMS.index("frozen0") if froz or g == 1 and a in ("live", "live_nomem", "frozen0_mem") else i]
                W.append(base[l] * (1 - gain))
                N.append(np.full(Q, 0.8 - gain / 10))
                z = z0 if a in ("frozen0", "renamed0", "live", "live_nomem", "frozen0_mem") else z0 + i
                z = z + (zl if ev else 0) + (0.1 if me else 0)
                E.append(z)
                AP.append(np.tile(z, (4, 1, 1)))
                line = a in ("line0", "lineS")
                x["recipient"].append(tag(a, g - 1, l) if line and g > 1 else parent[l])
                x["editor"].append(parent[l] if a in ("live", "live_nomem") else I0[l])
                same = "frozen0" if froz or (g == 1 and a in ("live", "live_nomem", "frozen0_mem")) else a
                x["who"].append(tag(same, g, l))
                x["developed"].append([tag("made", same, g, l, j) for j in range(4)])
        d["gens"].append(dict(x, as_improver=np.array(W).tolist(), networks=np.array(N).tolist(), edit_rules=np.array(E).tolist(), applied=np.array(AP).tolist()))
        parent = [x["who"][l * A + ARMS.index("live")] for l in range(L)]
    return d


def put(tmp_path, monkeypatch, **kw):
    monkeypatch.setattr(V, "RUNS", str(tmp_path))
    for i in range(2):
        json.dump(record(first=8 * i, **kw), open(tmp_path / f"lineages_t{i}.json", "w"))
    return V.report(["t0", "t1"])["claims"]


K, M = "EVOLVED AGAINST FROZEN EDITOR at equal memory", "live editor with its memory against frozen ancestor without"


def test_finds_a_planted_effect_and_its_size(tmp_path, monkeypatch):
    c = put(tmp_path, monkeypatch, evolved=0.02)
    assert c[K]["verdict"] == "SUPPORTED" and abs(c[K]["mean"] - 0.02) < 0.004 and c[K]["units"] == 16


def test_no_effect_is_not_reported_as_one(tmp_path, monkeypatch):
    v = [put(tmp_path, monkeypatch, seed=s)[K]["verdict"] for s in range(20)]
    assert v.count("SUPPORTED") <= 2


def test_memory_alone_gives_the_editor_no_credit(tmp_path, monkeypatch):
    c = put(tmp_path, monkeypatch, memory=0.03)
    assert c[M]["verdict"] == "SUPPORTED" and c[K]["verdict"] != "SUPPORTED"


def test_every_broken_record_is_refused():
    out = V.damage(record(evolved=0.02))
    assert len(out) >= 12 and all(x.startswith("refused") for x in out.values()), out
    V.read(record(evolved=0.02))


def test_two_lineages_with_the_same_problems_are_not_two_units():
    d = record()
    d["R0"]["problems"][1] = d["R0"]["problems"][0]
    with pytest.raises(V.Refused):
        V.read(d)
