"""A search for fixed rules serves only the recipe it was made for, and its winners are reproduced: R000013/F40, R000014/F42."""
import copy
import importlib.util
import json
import os

import numpy as np
import pytest

P = os.environ.get("MATCH_PY") or os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet", "match.py")
spec = importlib.util.spec_from_file_location("match", P)
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


def prep(first=200, n=8, **k):
    return {**dict(family="wide", width=48, write=False, early=True, planned=256, end=0.0, along=10.0, curved=0.0, untrained=0.5, each=8, length=16, guard=[0.3, 0.1], recipient_B=8, deep=0.5, rows=[[0.01, first + i] for i in range(n)]), **k}


WANT, rng = A.recipe(prep(), 0.01, 64, 0.5, "e"), lambda: np.random.default_rng(5)


def search(want=WANT, noise=0.002):
    """A search with made-up gains: AdamW 3 is best for worth, candidate 17 for networks, everything measured with noise."""
    r, n = np.random.default_rng(1), np.random.default_rng(2)
    given = [r.uniform(-1, 1, 12).tolist() for _ in range(18)]
    true = {"worth": lambda k: 0.01 if k == 3 else 0.0, "networks": lambda k: 0.02 if k == 17 else 0.012 * (k == 5)}
    Z, met, gain, win = A.select(rng(), given, lambda Z, who, which: {w: np.array([[true[w](k) + n.normal(0, noise) for _ in which] for k in who]) for w in A.WANTED})
    at, flat = {w: [0] * len(Z) for w in A.WANTED}, {w: [] for w in A.WANTED}
    for k, _ in met:
        for w in A.WANTED:
            flat[w].append(gain[w][k][at[w][k]])
            at[w][k] += 1
    return json.loads(json.dumps(dict(recipe=want, given=given, rules=[list(z) for z in Z], met=met, gains=flat, winners=win, editors=[["p", 200 + i] for i in range(16)], cost=[2 * sum(k == i for k, _ in met) for i in range(len(Z))], preparations={"p": "weights"}, updates_before=0, target_steps=480)))


GOOD = search()


def test_a_replayed_search_gives_the_same_rules():
    got = A.fits(GOOD, WANT, rng())
    assert GOOD["winners"] == {"worth": {"adamw": 3, "searched": 3}, "networks": {"adamw": 5, "searched": 17}} and got["networks"]["searched"] == GOOD["rules"][17] and got["worth"]["adamw"] == GOOD["rules"][3]
    assert len(GOOD["met"]) == 240 and len({e for _, e in GOOD["met"]}) == 16
    assert A.recipe(prep(first=0), 0.01, 64, 0.5, "e") == WANT                               # the editors differ, the recipe does not


@pytest.mark.parametrize("made", [A.recipe(prep(each=1), 0.01, 64, 0.5, "e"), A.recipe(prep(length=32), 0.01, 64, 0.5, "e"), A.recipe(prep(), 0.01, 32, 0.5, "e"), A.recipe(prep(), 0.003, 64, 0.5, "e"), A.recipe(prep(), 0.01, 64, 0.25, "e"),
                                  A.recipe(prep(), 0.01, 64, 0.5, "older engine"), A.recipe(prep(planned=512), 0.01, 64, 0.5, "e"), A.recipe(prep(deep=0.25), 0.01, 64, 0.5, "e"), A.recipe(prep(broad=[[8, 4]]), 0.01, 64, 0.5, "e"), None])
def test_a_search_for_another_recipe_is_refused(made):
    with pytest.raises(A.Mismatch, match="another recipe"):
        A.fits(dict(GOOD, recipe=made), WANT, rng())
    assert made is None or A.name(made) != A.name(WANT)


def forty_by_six(s):
    s["met"], s["gains"] = [[k, e] for k in range(40) for e in range(6)], {w: [0.0] * 240 for w in A.WANTED}


BROKEN = {"forty candidates on six editors": (forty_by_six, "never met"), "a winner's numbers replaced by zeros": (lambda s: s["rules"].__setitem__(17, [0.0] * 12), "other rules"), "another winner": (lambda s: s["winners"]["networks"].__setitem__("searched", 16), "other winners"),
          "a gain changed so that another wins": (lambda s: [s["gains"]["networks"].__setitem__(i, -1.0) for i, (k, _) in enumerate(s["met"]) if k == 17 and i > 160], "other winners"), "one seed under two names": (lambda s: s["editors"].__setitem__(9, ["q", 200]), "16 different"),
          "seeds of lineages": (lambda s: s.__setitem__("editors", [["p", i] for i in range(16)]), "16 different"), "a pair missing": (lambda s: (s["met"].pop(), [g.pop() for g in s["gains"].values()]), "240"), "a pair twice": (lambda s: s["met"].__setitem__(5, s["met"][4]), "240"),
          "a variation nobody made": (lambda s: s["rules"].__setitem__(44, [0.1] * 12), "other rules"), "cheaper than it was": (lambda s: s["cost"].__setitem__(3, 1), "bill")}


@pytest.mark.parametrize("what", list(BROKEN))
def test_a_broken_search_is_refused(what):
    s, (f, why) = copy.deepcopy(GOOD), BROKEN[what]
    f(s)
    with pytest.raises(A.Mismatch, match=why):
        A.fits(s, WANT, rng())


def test_the_editors_of_a_search():
    assert len(A.rows([prep(200), prep(208)], 0.01)) == 16
    for bad, why in (([prep(200)], "8 different"), ([prep(200), prep(200)], "twice"), ([prep(0), prep(208)], "lineages")):
        with pytest.raises(A.Mismatch, match=why):
            A.rows(bad, 0.01)
    with pytest.raises(A.Mismatch, match="does not say"):
        A.recipe({k: v for k, v in prep().items() if k != "deep"}, 0.01, 64, 0.5, "e")


def test_a_registered_bank_never_borrows_rules():
    def store(**files):
        def load(n):
            if n not in files:
                raise FileNotFoundError(n)
            return files[n]
        return load
    old = dict(adamw=[5.0], searched=[6.0])
    rules, s, own = A.rules_for(store(**{A.name(WANT): GOOD, "opponents_line_wide": old}), WANT, "bank_lineage", rng())
    assert own and s is GOOD and rules == A.rules_of(GOOD)
    none = store(opponents_line_wide=old)
    assert A.rules_for(none, WANT, "bank_trial", rng()) == ({w: old for w in A.WANTED}, old, False)      # and the record says so
    for bank in ("bank_lineage", "bank_weak"):
        with pytest.raises(A.Mismatch, match="no search"):
            A.rules_for(none, WANT, bank, rng())
    with pytest.raises(A.Mismatch, match="another recipe"):                                   # a file under the right name with other contents
        A.rules_for(store(**{A.name(WANT): dict(GOOD, recipe=A.recipe(prep(each=1), 0.01, 64, 0.5, "e"))}), WANT, "bank_trial", rng())


def facts(s, **k):
    """What other files say about the good search."""
    return {"given": GOOD["given"], "preparations": {"p": ([[0.01, 200 + i] for i in range(16)], "weights")},
            "receipts": [dict(finished=False, updates_made=30, pairs=0, content=None), dict(finished=True, updates_made=480, pairs=240, content=A.content(GOOD))], **k}


def test_the_bill_is_that_of_the_receipts():
    assert A.matches(GOOD, facts(GOOD)) == 510                                               # the interrupted try counts
    killed = facts(GOOD)
    killed["receipts"][0]["updates_made"] = None
    assert A.matches(GOOD, killed) == 960                                                    # killed without a word: in full
    assert A.content(dict(GOOD, process="x", process_updates=3, made_by="y")) == A.content(GOOD)
    _, s, own = A.rules_for(lambda n: GOOD, WANT, "bank_lineage", rng(), facts)
    assert own and s["target_steps"] == 510 and GOOD["target_steps"] == 480


def free(s):
    s["cost"], s["target_steps"] = [0] * len(s["cost"]), s["updates_before"]


def halved(s):
    s["cost"], s["target_steps"] = [c // 2 for c in s["cost"]], 240


def relabelled(s):
    s["editors"], s["preparations"] = [["q", e] for _, e in s["editors"]], {"q": "weights"}


LIES = {"nothing cost anything": (free, "cost different amounts, or nothing"), "everything cost half": (halved, "something else"), "editors under another preparation": (relabelled, "no editor"),
        "other weights": (lambda s: s["preparations"].update(p="others"), "no editor")}


@pytest.mark.parametrize("what", list(LIES))
def test_a_consistent_lie_passes_the_replay_and_is_refused_by_the_facts(what):
    """R000015/F46: the selection replays, the bill adds up, and still it is not what happened."""
    s, (f, why) = copy.deepcopy(GOOD), LIES[what]
    f(s)
    A.fits(s, WANT, rng())
    with pytest.raises(A.Mismatch, match=why):
        A.matches(s, facts(s))


def test_another_initial_grid_is_refused_even_if_all_else_replays():
    other = facts(GOOD, given=[*GOOD["given"][:4], [0.1] * 12, *GOOD["given"][5:]])
    with pytest.raises(A.Mismatch, match="initial grid"):
        A.matches(GOOD, other)


@pytest.mark.parametrize("receipts", [[], [dict(finished=True, updates_made=480, pairs=240, content="0")], [dict(finished=False, updates_made=480, pairs=240, content=None)],
                                      [dict(finished=True, updates_made=480, pairs=200, content=A.content(GOOD))], 2 * [dict(finished=True, updates_made=480, pairs=240, content=A.content(GOOD))]])
def test_a_search_without_exactly_its_receipt_is_refused(receipts):
    with pytest.raises(A.Mismatch, match="finished receipts"):
        A.matches(GOOD, facts(GOOD, receipts=receipts))
