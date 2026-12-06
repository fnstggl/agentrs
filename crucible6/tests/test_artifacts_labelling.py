"""Artifact support and canonical labelling (INTERFACE_CONTRACTS_v2 6.1, 6.2)."""
import numpy as np
import pytest

from crucible6.artifacts.labelling import components_bfs, degree, label, labels_of, support


def _field(rng, H, W, p_bond, p_mark=0.0):
    B = (rng.random((H, W, 2)) < p_bond).astype(np.int32) * rng.integers(1, 5, (H, W, 2)).astype(np.int32)
    B[:, -1, 0] = 0
    B[-1, :, 1] = 0
    mark = (rng.random((H, W)) < p_mark).astype(np.int32) * 2
    return {"cell_bond": B, "cell_mark": mark, "cell_heat": np.zeros((H, W), np.int32)}


@pytest.mark.parametrize("p_bond", [0.05, 0.2, 0.45, 0.6, 0.9])
def test_labels_equal_independent_bfs_on_random_fields(p_bond):
    rng = np.random.default_rng(int(p_bond * 100))
    for H, W in ((7, 9), (16, 16), (32, 24)):
        for _ in range(6):
            s = _field(rng, H, W, p_bond, p_mark=0.03)
            sup = support(s)
            L, it, ok = label(s["cell_bond"], sup)
            assert ok and it <= H * W
            assert np.array_equal(L, components_bfs(s["cell_bond"], sup))


def test_label_is_minimum_linear_index_of_component():
    rng = np.random.default_rng(3)
    s = _field(rng, 12, 12, 0.4)
    L = labels_of(s)
    W = 12
    for lab in np.unique(L[L >= 0]):
        ys, xs = np.nonzero(L == lab)
        assert lab == (ys * W + xs).min()


def _spiral(n):
    """A single bonded spiral path covering an n x n grid (diameter ~ n*n without pointer jumping)."""
    B = np.zeros((n, n, 2), np.int32)
    seen = np.zeros((n, n), bool)
    y = x = 0
    d = 0
    D = ((0, 1), (1, 0), (0, -1), (-1, 0))
    seen[0, 0] = True
    for _ in range(n * n - 1):
        for turn in range(4):
            dy, dx = D[(d + turn) % 4]
            ny, nx = y + dy, x + dx
            if 0 <= ny < n and 0 <= nx < n and not seen[ny, nx]:
                d = (d + turn) % 4
                break
        a, b = (y, x), (ny, nx)
        if a[0] == b[0]:
            B[a[0], min(a[1], b[1]), 0] = 1
        else:
            B[min(a[0], b[0]), a[1], 1] = 1
        y, x = ny, nx
        seen[y, x] = True
    return B


@pytest.mark.parametrize("n", [16, 32])
def test_adversarial_spiral_converges_to_one_component(n):
    B = _spiral(n)
    s = {"cell_bond": B, "cell_mark": np.zeros((n, n), np.int32), "cell_heat": np.zeros((n, n))}
    sup = support(s)
    assert sup.all()
    L, it, ok = label(B, sup)
    assert ok and (L == 0).all()
    assert it < n * n // 4                  # pointer jumping: far fewer iterations than the path length
    assert np.array_equal(L, components_bfs(B, sup))


def test_support_marks_are_singletons_and_loose_matter_is_not_an_artifact():
    H, W = 5, 6
    B = np.zeros((H, W, 2), np.int32)
    B[1, 1, 0] = 2                          # (1,1)-(1,2)
    mark = np.zeros((H, W), np.int32)
    mark[3, 4] = 1                          # a record: marked, unbonded
    mark[1, 2] = 3                          # a marked cell inside the bonded pair
    s = {"cell_bond": B, "cell_mark": mark, "cell_heat": np.zeros((H, W)), "cell_matter": np.ones((H, W, 2))}
    sup = support(s)
    assert sup.sum() == 3 and sup[1, 1] and sup[1, 2] and sup[3, 4]
    L = labels_of(s)
    assert L[1, 1] == L[1, 2] == 1 * W + 1 and L[3, 4] == 3 * W + 4
    assert degree(B)[1, 1] == 2 and degree(B)[1, 2] == 2 and degree(B).sum() == 4


def test_v1_state_has_no_artifacts():
    s = {"cell_heat": np.zeros((4, 4), np.int32), "cell_matter": np.ones((4, 4, 3), np.int32)}
    assert not support(s).any() and (labels_of(s) == -1).all()


def test_cap_reports_non_convergence():
    B = _spiral(8)
    sup = np.ones((8, 8), bool)
    L, it, ok = label(B, sup, cap=1)
    assert it == 1 and not ok
