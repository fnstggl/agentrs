"""The learner's own parts (moves.py): moves that change nothing are found where they exist, whatever they are, and not where there are none; the parts follow from them; sizes are estimated soundly."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "experiments", "swm3", "investigation"))
import moving as MV  # noqa: E402
import priors as Q  # noqa: E402

from swm2.investigation import moves as V  # noqa: E402
from swm2.investigation import prior as P  # noqa: E402


@pytest.fixture(scope="module")
def exact():
    """Covariances of true functions, no learning in between"""
    return {k: [P.true_covariance(Q.functions(k, 500 + i, ("test",), 150)).cov for i in range(2)] for k in ("waves", "plaids", "spirals", "petals")}


def test_the_moves_of_each_world_are_found_and_not_confused(exact):
    for kinds, true, other in ((("waves", "plaids"), MV.FLAT, MV.TURNED), (("spirals", "petals"), MV.TURNED, MV.FLAT)):
        u = V.pair(*V.moves(sum([exact[k] for k in kinds], [])))
        assert MV.angle(u, true) < 15 and MV.angle(u, other) > 60


def test_commuting_and_not():
    shift_a, shift_b, turn, zoom = np.eye(6)[0], np.eye(6)[3], MV.TURNED[:, 0], MV.TURNED[:, 1]
    assert V.bracket(shift_a, shift_b) == 0 and V.bracket(turn, zoom) < 1e-12 and V.bracket(shift_a, turn) > 0.3 and V.bracket(shift_a, zoom) > 0.3
    U = np.stack([turn / np.sqrt(2), shift_a, shift_b, zoom / np.sqrt(2), np.eye(6)[1] - np.eye(6)[5], np.eye(6)[2] + np.eye(6)[4]], 1)
    u = V.pair(np.array([0.0, 0.01, 0.02, 0.9, 0.9, 0.9]), U)                                 # as in Claude's guess: a turn and both shifts change nothing; the two that go together are taken
    assert MV.angle(u, MV.FLAT) < 5


def test_parts_of_two_shifts_are_waves_and_of_turn_and_zoom_are_spirals():
    x = np.random.default_rng(3).normal(size=(2, 2000)) * 0.9
    f = V.slopes(x)[0]
    for U, plane in ((MV.FLAT, lambda w: x.T @ w), (MV.TURNED, None)):
        Z, at = V.characters(U)
        assert len(Z) > 15
        low = np.hypot(*at.T) < 2.5
        if plane is not None:
            for z, w in zip(Z[low], at[low]):
                I = np.linalg.qr(np.stack([np.cos(plane(w)), np.sin(plane(w))], 1))[0]
                g = f @ z
                assert ((I.T @ g) ** 2).sum() / (g ** 2).sum() > 0.93
        else:                                                                                # around the origin only whole numbers of turns are possible; nobody said so
            turns = at[low][:, 0] * 1.3 * np.sqrt(2)                                         # the unit: typical length of a turn among the points
            off = np.abs(turns - np.round(turns))
            assert (off < 0.12).mean() > 0.9 and set(np.round(turns)) >= {0.0, 1.0, 2.0, 3.0}              # beyond four turns the coefficients cannot carry them


def test_sizes_never_get_less_likely_and_find_what_is_there():
    Z, at = V.characters(MV.FLAT)
    r, J = np.random.default_rng(5), len(Z)
    L = V.List(Z, np.zeros((0, P.M, P.M)), np.full(J, 1 / J))
    E = []
    for _ in range(12):                                                                      # functions made of part 7 alone
        f = V.slopes(r.normal(size=(2, 48)))[0]
        y = 3 * f @ Z[7] @ r.normal(size=2) + 0.2 * r.normal(size=48)
        E.append((f, np.eye(48) + 100.0, y))
    R = L.rows(E)

    def worth(w, pull=0.03):
        n = 12 * 48
        V_ = [b + f @ (L.cov(w) - 1e-6 * np.eye(P.M)) @ f.T for f, b, _ in E]
        s2 = sum(y @ np.linalg.solve(v, y) for v, (_, _, y) in zip(V_, E)) / n
        return n * np.log(s2) + sum(np.linalg.slogdet(v)[1] for v in V_) + 2 * pull * (w - np.log(w)).sum() / 2 * 1.0
    w = [L.sizes(R, 0.03, rounds=k) for k in (1, 3, 10, 40)]
    v = [worth(q) for q in w]
    assert all(b <= a + 1e-6 for a, b in zip(v, v[1:]))
    assert int(w[-1].argmax()) == 7 and w[-1][7] > 5 * np.delete(w[-1], 7).max()


def test_foresight_prefers_the_truth():
    C = P.true_covariance(Q.functions("plaids", 7, ("test",), 200)).cov
    E = P.experience(Q.rows_of(Q.tasks("plaids", 7, ("test",), 16, 48)), P.Guess(C))
    assert V.foreseen(C, E).mean() < V.foreseen(np.eye(P.M) * 3.0, E).mean() - 0.3


def test_parts_are_left_alone_when_foresight_says_so():
    """A life whose tasks are noise next to a linear part: no moves worth anything; the list must still be sound"""
    r, tasks, Cs = np.random.default_rng(1), {}, []
    for i in range(6):
        n = f"kind{i % 3} {i}"
        tasks[n] = [(r.normal(size=(P.D, 48)), r.normal(size=48)) for _ in range(20)]
        A = r.normal(size=(P.M, 4))
        Cs.append(A @ A.T / 4)
    L = V.Life(np.stack(Cs), list(tasks), tasks, most=3)
    C = L.meet(tasks["kind0 0"][:2], None)
    assert np.isfinite(C).all() and np.linalg.eigvalsh(C)[0] > 0 and L.share in V.SHARES
