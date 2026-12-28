"""R000028/F72 and F75: a record counts only if a finished job vouches for it, and one result cannot stand for two units."""
import hashlib
import json
import os
import sys

import numpy as np
import pytest

from swm2.investigation import evidence as V

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "experiments", "swm3", "handoff"))


def put(d, name, x):
    json.dump(x, open(d / f"{name}.json", "w"))
    return hashlib.sha256(open(d / f"{name}.json", "rb").read()).hexdigest()


def result(seed, r=None, **more):
    r = r or np.random.default_rng(seed)
    return {"made_by": "new", "seed": seed, "cpu_s": float(r.random()), "exam": {a: np.round(r.normal(size=40), 4).tolist() for a in "abcd"}, **more}


@pytest.fixture
def place(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "SETTLED", str(tmp_path / "settled.json"))
    d = tmp_path / "runs"
    d.mkdir()
    return d


def test_the_rule_is_on_by_default():
    assert V.ACCOUNTED is True


def test_only_records_a_finished_job_vouches_for_count(place):
    k = put(place, "thing_1", result(1))
    with pytest.raises(V.Missing):                                                           # nobody says so
        V.load(str(place), "thing_1")
    put(place, "done_thing.1", {"job": "thing.1", "source": "new"})
    with pytest.raises(V.Missing):                                                           # the marker is silent: that was taken for an older marker before
        V.load(str(place), "thing_1")
    put(place, "done_thing.1", {"job": "thing.1", "source": "new", "wrote": {"thing_2": k}})
    with pytest.raises(V.Missing):                                                           # the marker of another attempt
        V.load(str(place), "thing_1")
    put(place, "done_thing.1", {"job": "thing.1", "source": "new", "wrote": {"thing_1": "0" * 64}})
    with pytest.raises(V.Contaminated):                                                      # an older complete record under a new marker
        V.load(str(place), "thing_1")
    put(place, "done_thing.1", {"job": "thing.1", "source": "new", "wrote": {"thing_1": k}})
    assert V.load(str(place), "thing_1")["seed"] == 1


def test_an_earlier_record_counts_only_as_it_was_settled(place):
    import settle
    put(place, "old_1", result(1, made_by="old"))
    put(place, "half_1", result(2, made_by="new"))
    assert settle.settle(str(place), {})[0] == {}                                            # no finished job of that code at all
    put(place, "done_old.1", {"job": "old.1", "source": "old"})
    put(place, "done_new.7", {"job": "new.7", "source": "new", "wrote": {}})                 # code of the new rule that names nothing: its records are not settled by hand
    new, out = settle.settle(str(place), {})
    assert set(new) == {"old_1"} and set(out) == {"half_1"}
    os.utime(place / "old_1.json", (os.path.getmtime(place / "done_old.1.json") + 60,) * 2)
    assert settle.settle(str(place), {})[0] == {}                                            # changed after the last finished job of its code
    json.dump(new, open(V.SETTLED, "w"))
    assert V.load(str(place), "old_1")["seed"] == 1
    put(place, "old_1", result(3, made_by="old"))
    with pytest.raises(V.Contaminated):
        V.load(str(place), "old_1")
    assert "old_1" in settle.settle(str(place), new)[1]


def test_one_result_cannot_stand_for_two_units(place, monkeypatch):
    monkeypatch.setattr(V, "ACCOUNTED", False)
    fixed = {f"plan {i}": np.round(np.random.default_rng(99 + i).normal(size=40), 4).tolist() for i in range(7)}
    for s in (1, 2):                                                                         # fixed opponents on common problems are the same for both and do no harm
        put(place, f"thing_{s}", result(s, fixed=fixed))
    assert [V.load(str(place), f"thing_{s}")["seed"] for s in (1, 2)] == [1, 2]
    put(place, "thing_2", {**result(1, fixed=fixed), "seed": 2, "cpu_s": 9.0, "made_by": "other"})   # the first under another tag, with another bill
    with pytest.raises(V.Contaminated):
        [V.load(str(place), f"thing_{s}") for s in (1, 2)]
    put(place, "thing_2", result(2, fixed=fixed))
    assert [V.load(str(place), f"thing_{s}")["seed"] for s in (1, 2)] == [1, 2]              # repaired: no false alarm from what was read before
    put(place, "priors_waves_1", result(5))
    put(place, "priors_rings_1", result(5))
    with pytest.raises(V.Contaminated):                                                      # one domain under two names
        [V.load(str(place), f"priors_{k}_1") for k in ("waves", "rings")]


def disguised(a, b):
    """The measurements of ``a`` under the labels, digests and bills of ``b``"""
    if isinstance(b, dict) and isinstance(a, dict):
        return {k: disguised(a[k], v) if k in a else v for k, v in b.items()}
    if isinstance(b, list) and isinstance(a, list):
        measured = len(a) >= 8 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in a)
        return a if measured or len(a) != len(b) else [disguised(p, q) for p, q in zip(a, b)]
    return b


def families_decided():
    """One decided claim of every family (text before the colon) with the records it reads"""
    out, real = {}, V.load
    for n, f in V.MANIFEST.items():
        k = n.split(":")[0]
        if k in out:
            continue
        read = []
        V.load = lambda runs, name: (read.append(name), real(runs, name))[1]
        try:
            f(V.RUNS)
            out[k] = n, list(dict.fromkeys(read))
        except (V.Missing, V.Contaminated):
            pass
        finally:
            V.load = real
    return out


def test_every_family_notices_a_unit_with_borrowed_measurements(tmp_path, monkeypatch):
    """On the real records, where they are at hand: two units of the same arm; the second gets the measurements of the first and keeps its own name, seed, digests and bills."""
    import re
    if not os.path.isdir(V.RUNS) or not os.path.exists(V.SETTLED):
        pytest.skip("the private records are not here")
    silent, seen, decided = [], 0, families_decided()                                        # read under the rule: networks still in training do not count
    monkeypatch.setattr(V, "ACCOUNTED", False)
    for k, (n, names) in decided.items():
        groups = {}
        for q in names:
            if not q.startswith(("replay_", "done_")):
                groups.setdefault(re.sub(r"\d+", "#", q), []).append(q)
        pair = next((g[:2] for g in groups.values() if len(g) > 1 and V.results_in(json.load(open(os.path.join(V.RUNS, g[0] + ".json"))))), None)
        if pair is None:
            silent.append((k, "no pair of units with measurements"))
            continue
        d = tmp_path / k.replace(" ", "_").replace(",", "")
        d.mkdir()
        for q in os.listdir(V.RUNS):
            if q.endswith((".json", ".jsonl")) and (not q.startswith("done_") or q.startswith(("done_main.", "done_spec.main."))):      # the markers of the writers say when they were trained
                os.symlink(os.path.join(V.RUNS, q), d / q)
        whole = V.MANIFEST[n](str(d))[0]                                                      # control: the untouched copy is accepted, so a refusal below is owed to the borrowed unit
        assert whole in ("SUPPORTED", "UNSUPPORTED", "INCONCLUSIVE")
        a, b = [json.load(open(os.path.join(V.RUNS, q + ".json"))) for q in pair]
        os.unlink(d / f"{pair[1]}.json")
        json.dump(disguised(a, b), open(d / f"{pair[1]}.json", "w"))
        seen += 1
        try:
            r = V.MANIFEST[n](str(d))
            silent.append((k, pair, r[0]))
        except V.Contaminated as e:
            print(k, "|", pair, "|", e)
    assert seen >= 10 and not silent, silent
