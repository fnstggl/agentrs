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
        u = V.together(V.moves(sum([exact[k] for k in kinds], []))[1][:, :2])
        assert MV.angle(u, true) < 15 and MV.angle(u, other) > 60


def test_commuting_and_not():
    shift_a, shift_b, turn, zoom = np.eye(6)[0], np.eye(6)[3], MV.TURNED[:, 0], MV.TURNED[:, 1]
    assert V.bracket(shift_a, shift_b) == 0 and V.bracket(turn, zoom) < 1e-12 and V.bracket(shift_a, turn) > 0.3 and V.bracket(shift_a, zoom) > 0.3
    r = np.random.default_rng(0)
    for _ in range(5):
        u = V.together(r.normal(size=(6, 2)))
        assert V.bracket(u[:, 0], u[:, 1]) < 0.03
    assert MV.angle(V.together(MV.TURNED), MV.TURNED) < 1 and MV.angle(V.together(np.stack([shift_a, shift_b], 1)), MV.FLAT) < 1


def test_old_tasks_name_the_geometry_of_their_world():
    """... whatever the learner expected: it reads them here with Claude's guess, which is made for shifts"""
    for kinds, right, wrong in ((("waves", "plaids"), MV.FLAT, MV.TURNED), (("spirals", "petals"), MV.TURNED, MV.FLAT)):
        E = [P.experience([t for k in kinds for i in range(6) for t in Q.rows_of(Q.tasks(k, 900 + i, (part,), n, 48))]) for part, n in (("a", 3), ("b", 6))]
        assert V.credit(right, *E) < V.credit(wrong, *E) - 0.01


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
    L = V.Life(np.stack(Cs), list(tasks), tasks, most=3, look=False)
    C = L.meet(tasks["kind0 0"][:2], None)
    assert np.isfinite(C).all() and np.linalg.eigvalsh(C)[0] > 0 and L.share in V.SHARES


def test_the_stated_truth_is_the_truth():
    """Along the moves given as the truth of a world its domains keep their covariance; along the moves of the other worlds they do not (root mean square change over pairs of points, equal steps)"""
    r = np.random.default_rng(0)
    X, I = r.normal(size=(2, 3000)) * 0.8, r.integers(0, 3000, (2, 3000))
    for world, kind, wrong in (("flat", "plaids", MV.TURNED), ("turned", "spirals", MV.FLAT), ("turned", "petals", MV.FLAT), ("bent", "bentplaids", MV.FLAT), ("bent", "bentplaids", MV.TURNED)):
        x = X[:, np.hypot(*X) > 0.5] if world == "turned" else X                               # the middle is a special point of the turned world: a step there goes through many periods
        i = I[:, (I < x.shape[1]).all(0)]
        i = i[:, np.hypot(*(x[:, i[0]] - x[:, i[1]])) < 1]
        fs = Q.functions(kind, 3, ("truth",), 400)
        values = lambda z: np.stack([f(z[0], z[1]) for f in fs])
        a = values(x)

        def change(U):
            out = []
            for u in U.T:
                step = np.einsum("m,mdn->dn", u, V.fields(x))
                b = values(x + step * 0.1 / np.sqrt((step ** 2).sum(0).mean()))
                out.append(((b[:, i[0]] * b[:, i[1]]).mean(0) - (a[:, i[0]] * a[:, i[1]]).mean(0)).std())
            return float(np.sqrt(np.mean(np.square(out))))
        right, other = change(MV.truth(world, 3)), change(wrong)
        assert right < 0.6 * other, (world, kind, right, other)
