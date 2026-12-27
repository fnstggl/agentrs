"""A search for fixed rules serves only the recipe it was made for: R000013/F40."""
import importlib.util
import os

import pytest

P = os.path.join(os.path.dirname(__file__), "..", "..", "..", "experiments", "swm3", "fleet", "match.py")
spec = importlib.util.spec_from_file_location("match", P)
A = importlib.util.module_from_spec(spec)
spec.loader.exec_module(A)


def prep(first=200, n=8, **k):
    return {**dict(family="wide", width=48, write=False, early=True, planned=256, end=0.0, along=10.0, curved=0.0, untrained=0.5, each=8, length=16, guard=[0.3, 0.1], recipient_B=8, rows=[[0.01, first + i] for i in range(n)]), **k}


def search(want, **k):
    return {**dict(recipe=want, pairs=240, editors=[["p", i] for i in range(16)], gains=[[0.0] * 6 for _ in range(40)], adamw=[0.0], searched=[1.0]), **k}


WANT = A.recipe(prep(), 0.01, 64, 0.5, "e")


def test_the_matching_search_is_taken():
    assert A.fits(search(WANT), WANT) == {"adamw": [0.0], "searched": [1.0]}
    assert A.recipe(prep(first=0, n=8), 0.01, 64, 0.5, "e") == WANT                          # the editors differ, the recipe does not
    assert A.name(WANT) != A.name(A.recipe(prep(each=1), 0.01, 64, 0.5, "e"))


@pytest.mark.parametrize("made", [A.recipe(prep(each=1), 0.01, 64, 0.5, "e"), A.recipe(prep(length=32), 0.01, 64, 0.5, "e"), A.recipe(prep(), 0.01, 32, 0.5, "e"), A.recipe(prep(), 0.003, 64, 0.5, "e"), A.recipe(prep(), 0.01, 64, 0.25, "e"),
                                  A.recipe(prep(), 0.01, 64, 0.5, "older engine"), A.recipe(prep(planned=512), 0.01, 64, 0.5, "e"), None])
def test_a_search_for_another_recipe_is_refused(made):
    with pytest.raises(A.Mismatch, match="another recipe"):
        A.fits(search(made), WANT)


@pytest.mark.parametrize("k", [dict(pairs=239), dict(editors=[["p", i % 8] for i in range(16)]), dict(gains=[[0.0] * 5 for _ in range(40)])])
def test_an_incomplete_search_is_refused(k):
    with pytest.raises(A.Mismatch, match="not complete"):
        A.fits(search(WANT, **k), WANT)


def test_the_editors_of_a_search():
    assert len(A.rows([prep(200), prep(208)], 0.01)) == 16
    for bad, why in (([prep(200)], "8 different"), ([prep(200), prep(200)], "twice"), ([prep(0), prep(208)], "lineages"), ([prep(200), prep(208)], None)):
        if why:
            with pytest.raises(A.Mismatch, match=why):
                A.rows(bad, 0.01)
    with pytest.raises(A.Mismatch, match="does not say"):
        A.recipe({k: v for k, v in prep().items() if k != "each"}, 0.01, 64, 0.5, "e")


def test_a_registered_bank_never_borrows_rules():
    def store(**files):
        def load(n):
            if n not in files:
                raise FileNotFoundError(n)
            return files[n]
        return load
    old = dict(adamw=[5.0], searched=[6.0])
    own = store(**{A.name(WANT): search(WANT), "opponents_line_wide": old})
    assert A.rules_for(own, WANT, "bank_lineage") == ({"adamw": [0.0], "searched": [1.0]}, search(WANT), True)
    none = store(opponents_line_wide=old)
    assert A.rules_for(none, WANT, "bank_trial") == ({"adamw": [5.0], "searched": [6.0]}, old, False)      # and the record says so
    for bank in ("bank_lineage", "bank_weak"):
        with pytest.raises(A.Mismatch, match="no search"):
            A.rules_for(none, WANT, bank)
    with pytest.raises(A.Mismatch, match="another recipe"):                                   # a file under the right name with other contents
        A.rules_for(store(**{A.name(WANT): search(A.recipe(prep(each=1), 0.01, 64, 0.5, "e"))}), WANT, "bank_trial")
