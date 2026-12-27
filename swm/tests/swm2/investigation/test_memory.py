import numpy as np

from swm2.investigation import builder as U
from swm2.investigation import memory as Y


def test_alike_ignores_names_order_and_sign_but_not_the_computation():
    a = ("gate", ("mul", 0, 1), 2)
    assert Y.alike(a, ("gate", ("mul", 2, 0), 1)) and not Y.alike(a, ("gate", ("near", 0, 1), 2)) and not Y.alike(a, ("mul", 0, 1))
    assert all(Y.alike(t, t, 0.999) for t in (a, ("mul", 0, ("mul", 1, 2)), ("ratio", 0, ("mul", 1, 2))))
    assert Y.strip(("gate", ("mul", 4, 1), 5)) == (a, [4, 1, 5])


def test_memory_finds_the_mechanisms_from_its_own_solutions_and_survives_a_restart(tmp_path):
    m = [("gate", ("mul", 0, 1), 2), ("mul", 0, ("mul", 1, 2))]                             # no first step of the second one gains anything by itself
    mem = Y.Memory()
    Y.learn(mem, ("a",), 16, m, n=128, noise=0.1, share=1.0)
    lib = mem.library()
    greedy = Y.learn(Y.Memory(), ("a",), 16, m, n=128, noise=0.1, share=1.0, deep=False).library()
    assert any(Y.alike(m[0], s) for s in greedy) and not any(Y.alike(m[1], s) for s in greedy)       # the known limit of looking one step ahead
    assert all(any(Y.alike(t, s) for s in lib) for t in m)
    mem.save(tmp_path / "m.json")
    assert Y.Memory.load(tmp_path / "m.json").library() == lib


def test_tasks_hold_only_the_announced_mechanisms_and_new_combinations():
    m = Y.mechanisms(3)
    assert len(m) == 4 and not any(Y.alike(a, b, 0.8) for i, a in enumerate(m) for b in m[:i])
    one, two = Y.tasks(("b",), 8, 32, m, "single"), Y.tasks(("b",), 8, 32, m, "nest2")
    assert all(len(t) == 1 for t in one.truth) and all(len(set(t)) == 2 for t in two.truth)


def test_the_independent_rows_do_not_influence_what_is_stored():
    m = Y.mechanisms(4)
    a, b = Y.tasks(("c",), 6, 64, m, "single"), Y.tasks(("c",), 6, 64, m, "single")
    b.y[:, b.n:] = 7.0
    assert Y.acquire(Y.Memory(), a, U.loo(0.1)).items == Y.acquire(Y.Memory(), b, U.loo(0.1)).items


def test_looking_two_abstractions_ahead_finds_a_nested_combination_that_one_step_cannot():
    m = [("gate", ("mul", 0, 1), 2), ("mul", 0, ("mul", 1, 2))]
    a, b = Y.tasks(("d",), 6, 64, m, "nest2", noise=0.1, library=m), Y.tasks(("d",), 6, 64, m, "nest2", noise=0.1, library=m)
    U.grow(a, U.loo(0.2), 4), U.grow_ahead(b, U.loo(0.2), 4)
    assert np.median(np.log(b.loss())) < np.median(np.log(a.loss())) - 0.5
    for i in range(b.B):
        for j in range(U.D, b.m[i]):
            assert np.allclose(U.apply(b.trees[i][j], b.Z[i, :U.D], b.n), b.Z[i, j], atol=1e-8)
    c = Y.tasks(("d",), 6, 64, m, "nest2", noise=0.1, library=m)
    c.y[:, c.n:] = 3.0
    U.grow_ahead(c, U.loo(0.2), 4)
    assert c.names == b.names                                                                # independent rows play no part
