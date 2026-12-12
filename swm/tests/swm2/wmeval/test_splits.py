import numpy as np
import pytest

from swm2.wmeval import splits
from swm2.wmeval.context import unit_of

from .synth import Builder, connectivity_world, fetch, provenance_world


def test_train_test_refuses_shared_episodes_and_tasks():
    a = connectivity_world(10, source="a")
    b = connectivity_world(10, seed=3, source="b")
    with pytest.raises(splits.LeakageError):
        splits.train_test(a.episodes, a.episodes[5:])
    splits.train_test(a.episodes, b.episodes)  # different episodes: fine without the task requirement
    with pytest.raises(splits.LeakageError):
        splits.train_test(a.episodes, b.episodes, by_task=True)  # the two worlds share task names
    tr, te = splits.train_test(a.episodes[:5], a.episodes[5:])
    assert not {s.uid for s in splits.steps(tr)} & {s.uid for s in splits.steps(te)}


def test_kfold_by_task_is_a_partition_with_disjoint_tasks():
    w = connectivity_world(40)
    folds = splits.kfold_by_task(w.episodes, 5)
    seen = []
    for tr, te in folds:
        assert not {e.task for e in tr} & {e.task for e in te}
        assert len(tr) + len(te) == len(w.episodes)
        seen += [e.episode for e in te]
    assert sorted(seen) == sorted(e.episode for e in w.episodes)  # every episode is tested exactly once


def test_prefixes_are_time_ordered_prefixes():
    w = connectivity_world(10)
    got = splits.prefixes(w.episodes, (1, 2, 5, 10, 20))
    assert [k for k, _ in got] == [1, 2, 5, 10]
    assert all([e.order for e in p] == list(range(k)) for k, p in got)


def test_unseen_combo_masks():
    tr = Builder("tr").episode()
    tr.add(*fetch("get", "svc/v1/a", params={"q": "x"}))
    te = Builder("te").episode()
    te.add(*fetch("get", "svc/v1/a", params={"q": "other value"}))  # same key, same arg names -> seen
    te.add(*fetch("get", "svc/v1/a", params={"q": "x", "limit": 1}))  # same key, new arg pattern
    te.add(*fetch("get", "svc/v1/b", params={"q": "x"}))  # new key
    m = splits.unseen_combo_masks(tr.steps(), te.steps())
    assert m["unseen_combo"].tolist() == [False, True, True]
    assert m["unseen_key"].tolist() == [False, False, True]
    assert m["seen_key_new_pattern"].tolist() == [False, True, False]
    seen = {splits.combo(s) for s in tr.steps()}
    assert all(splits.combo(s) not in seen for s, f in zip(te.steps(), m["unseen_combo"]) if f)


def test_unseen_entity_mask():
    tr = Builder("tr").episode()
    tr.add(*fetch("get", "svc/v1/items"), obs={"items": [{"id": "it_1"}, {"id": "it_2"}]})
    tr.add(*fetch("get", "svc/v1/items/{id}", ("it_1",)))
    te = Builder("te").episode()
    te.add(*fetch("get", "svc/v1/items/{id}", ("it_1",)))  # id used in training
    te.add(*fetch("get", "svc/v1/items/{id}", ("it_2",)))  # id only seen in a training observation
    te.add(*fetch("get", "svc/v1/items/{id}", ("it_99",)))  # new id, seen operation
    te.add(*fetch("get", "svc/v1/other/{id}", ("it_98",)))  # new id but unseen operation
    te.add(*fetch("get", "svc/v1/items"))  # no id at all
    assert splits.unseen_entity_mask(tr.steps(), te.steps()).tolist() == [False, False, True, False, False]


def test_context_dependent_mask_selects_mixed_outcome_operations():
    w = connectivity_world(20)
    m = splits.context_dependent_mask(w.steps(), w.steps())
    for s, f in zip(w.steps(), m):
        assert f == s.action.startswith("get_foo")  # foo has both outcomes, bar only one


def test_flip_connectivity_is_a_copy_and_flips_only_the_unit():
    w = provenance_world(5)
    before = [(s.status, s.obs, s.episode) for s in w.steps()]
    unit = unit_of("get_shop/v1/alpha")
    flipped, flags = splits.flip_connectivity(w.episodes, unit)
    assert [(s.status, s.obs, s.episode) for s in w.steps()] == before  # inputs untouched
    n = 0
    for e, fl, orig in zip(flipped, flags, w.episodes):
        assert e.episode != orig.episode
        for s, hit, o in zip(e.steps, fl, orig.steps):
            assert hit == (unit_of(s.action) == unit)
            if hit:
                n += 1
                assert s.status == "err" and "No shop account is connected" in s.obs and s.synthetic
            else:
                assert (s.status, s.obs) == (o.status, o.obs)
    assert n > 0
    splits.assert_no_leakage(w.episodes, flipped)
