"""Unit tests for the ws DSL primitives (hand-checked semantics on small grids)."""
import numpy as np
import pytest

from swm2.ws import dsl
from swm2.ws.grid import EvalError, bg_of, segment

P = dsl.PRIMS


def G(rows):
    return np.array(rows, dtype=np.int8)


def fn(name, *args):
    return P[name].fn(*args)


def apply(g, seg, pred, act):
    return P["apply"].fn(g, seg, pred, act)


A = G([[0, 0, 0, 0],
       [0, 1, 1, 0],
       [0, 0, 0, 2],
       [3, 0, 0, 2]])


def test_registry_types_and_docs():
    assert 50 <= len([p for p in P.values() if p.group not in ("color_lit", "int", "dir", "seg")]) <= 100
    for p in P.values():
        assert p.ret in dsl.TYPES
        assert all(a in dsl.TYPES for a in p.args)
        assert p.doc, p.name


def test_geometry():
    g = G([[1, 2], [3, 4], [5, 6]])
    assert (fn("rot90", g) == G([[5, 3, 1], [6, 4, 2]])).all()
    assert (fn("rot180", g) == G([[6, 5], [4, 3], [2, 1]])).all()
    assert (fn("rot270", g) == G([[2, 4, 6], [1, 3, 5]])).all()
    assert (fn("flip_lr", g) == G([[2, 1], [4, 3], [6, 5]])).all()
    assert (fn("flip_ud", g) == G([[5, 6], [3, 4], [1, 2]])).all()
    assert (fn("transpose", g) == G([[1, 3, 5], [2, 4, 6]])).all()
    assert (fn("rot90", fn("rot270", g)) == g).all()


def test_crop_scale_tile_cat():
    assert (fn("crop_content", A) == G([[0, 1, 1, 0], [0, 0, 0, 2], [3, 0, 0, 2]])).all()
    c = fn("crop_content", G([[0, 0, 0], [0, 5, 0], [0, 5, 5], [0, 0, 0]]))
    assert (c == G([[5, 0], [5, 5]])).all()
    with pytest.raises(EvalError):
        fn("crop_content", G([[0, 0], [0, 0]]))
    u = fn("upscale", G([[1, 2]]), 2)
    assert (u == G([[1, 1, 2, 2], [1, 1, 2, 2]])).all()
    assert (fn("downscale", u, 2) == G([[1, 2]])).all()
    with pytest.raises(EvalError):
        fn("upscale", np.zeros((16, 16), np.int8), 2)
    assert fn("tile", G([[1, 2]]), 2, 3).shape == (2, 6)
    assert (fn("hcat", G([[1], [2]]), G([[3], [4]])) == G([[1, 3], [2, 4]])).all()
    assert (fn("vcat", G([[1, 2]]), G([[3, 4]])) == G([[1, 2], [3, 4]])).all()
    with pytest.raises(EvalError):
        fn("hcat", G([[1]]), G([[1], [2]]))


def test_colours():
    assert fn("bg", A) == 0
    assert fn("fg_most", A) in (1, 2)          # tie 2 vs 2 -> smallest colour
    assert fn("fg_most", A) == 1
    assert fn("fg_least", A) == 3
    r = fn("recolor", A, 2, 7)
    assert (r[2:, 3] == 7).all() and r[1, 1] == 1
    with pytest.raises(EvalError):
        fn("recolor", A, 2, 2)
    k = fn("keep_color", A, 1)
    assert set(np.unique(k).tolist()) == {0, 1} and k[1, 1] == 1
    rm = fn("remove_color", A, 1)
    assert rm[1, 1] == 0 and rm[3, 0] == 3
    m = fn("map_fg", A, 9)
    assert ((m == 9) == (A != 0)).all()


def test_fill_enclosed_and_gravity_and_connect():
    g = G([[0, 0, 0, 0, 0],
           [0, 4, 4, 4, 0],
           [0, 4, 0, 4, 0],
           [0, 4, 4, 4, 0],
           [0, 0, 0, 0, 0]])
    f = fn("fill_enclosed", g, 2)
    assert f[2, 2] == 2 and f[0, 0] == 0 and (f[1] == g[1]).all()
    gr = fn("gravity", G([[1, 0], [0, 2], [0, 0]]), dsl.DIRS["down"])
    assert (gr == G([[0, 0], [0, 0], [1, 2]])).all()
    gl = fn("gravity", G([[0, 1, 0, 2]]), dsl.DIRS["left"])
    assert (gl == G([[1, 2, 0, 0]])).all()
    c = fn("connect", G([[3, 0, 0, 3], [0, 0, 0, 0], [3, 0, 5, 0]]))
    assert (c[0] == 3).all() and c[1, 0] == 3 and c[2, 1] == 0


def test_symmetry_and_overlay_and_period():
    g = G([[0, 1, 2, 0, 0],
           [0, 1, 2, 2, 1],
           [0, 0, 0, 0, 0]])
    s = fn("sym_lr", g)
    assert (s[0] == G([[0, 1, 2, 2, 1]])[0]).all()
    u = fn("sym_ud", G([[1, 2], [3, 3], [0, 0], [0, 0]]))
    # best horizontal axis keeps the pattern; nothing to fill above row 0, rows mirrored downward
    assert u.shape == (4, 2)
    o = fn("overlay", G([[1, 1], [1, 1]]), G([[0, 2], [0, 0]]))
    assert (o == G([[1, 2], [1, 1]])).all()
    with pytest.raises(EvalError):
        fn("overlay", G([[1]]), G([[1, 2]]))
    p = np.tile(G([[1, 2], [3, 4]]), (3, 3))
    noisy = p.copy()
    noisy[2, 3] = 9
    noisy[5, 0] = 9
    assert (fn("repair_period", noisy) == p).all()


def test_segmentation_modes():
    g = G([[1, 1, 0, 2],
           [0, 1, 0, 2],
           [3, 0, 1, 0]])
    assert len(segment(g, "cc4").objs) == 4
    assert len(segment(g, "cc8").objs) == 3          # the lone 1 at (2,2) joins diagonally
    assert len(segment(g, "mc8").objs) == 1          # everything touches diagonally
    assert len(segment(g, "mc4").objs) == 4
    assert len(segment(g, "col").objs) == 3
    assert len(segment(g, "px").objs) == 7
    o = segment(g, "cc4").objs[0]
    assert o.size == 3 and (o.r0, o.c0, o.r1, o.c1) == (0, 0, 1, 1) and o.color == 1
    assert bg_of(g) == 0


def test_predicates():
    g = G([[5, 5, 5, 0, 0, 0],
           [5, 0, 5, 0, 1, 0],
           [5, 5, 5, 0, 0, 0],
           [0, 0, 0, 0, 0, 0],
           [2, 2, 2, 2, 0, 3]])
    ctx = segment(g, "cc4")
    objs = {o.color: o for o in ctx.objs}

    def sel(name, *a):
        p = P[name].fn(*a)
        return sorted(o.color for o in ctx.objs if p(o, ctx))
    assert sel("p_true") == [1, 2, 3, 5]
    assert sel("p_largest") == [5]
    assert sel("p_smallest") == [1, 3]
    assert sel("p_size_eq", 1) == [1, 3]
    assert sel("p_size_gt", 4) == [5]
    assert sel("p_size_lt", 2) == [1, 3]
    assert sel("p_color", 2) == [2]
    assert sel("p_border") == [2, 3, 5]
    assert sel("p_rect") == [2]
    assert sel("p_hollow") == [5]
    assert sel("p_hline") == [2]
    assert sel("p_vline") == []
    assert sel("p_wider") == [2]
    assert sel("p_square") == [1, 3, 5]
    assert sel("p_top") == [5]
    assert sel("p_bottom") == [2, 3]
    assert sel("p_left") == [2, 5]
    assert sel("p_right") == [3]
    assert sel("p_color_unique") == [1, 2, 3, 5]
    assert sel("p_shape_common") == [1, 3]
    assert sel("p_shape_unique") == [2, 5]
    assert sel("p_sym") == [2, 5]
    assert sel("p_not", P["p_largest"].fn()) == [1, 2, 3]
    assert sel("p_and", P["p_border"].fn(), P["p_size_eq"].fn(1)) == [3]
    assert sel("p_above", P["p_color"].fn(2)) == [1, 5]
    assert sel("p_below", P["p_color"].fn(5)) == [2, 3]
    assert sel("p_leftof", P["p_color"].fn(1)) == [2, 5]
    assert sel("p_rightof", P["p_color"].fn(5)) == [1, 3]
    assert sel("p_hits", dsl.DIRS["down"]) == [5]
    assert sel("p_hits", dsl.DIRS["up"]) == [2]
    assert sel("p_multicolor") == []
    g2 = G([[0, 0, 0, 0, 0, 0, 0],
            [0, 4, 4, 4, 4, 4, 0],
            [0, 4, 0, 0, 0, 4, 0],
            [0, 4, 0, 7, 0, 4, 0],
            [0, 4, 4, 4, 4, 4, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0]])
    c2 = segment(g2, "cc4")
    pin, pcont = P["p_inside"].fn(), P["p_contains"].fn()
    assert [o.color for o in c2.objs if pin(o, c2)] == [7]
    assert [o.color for o in c2.objs if pcont(o, c2)] == [4]
    padj = P["p_adjacent"].fn(P["p_color"].fn(4))
    g3 = G([[4, 4, 0, 0], [0, 0, 6, 0], [0, 0, 0, 0], [8, 0, 0, 0]])
    c3 = segment(g3, "cc4")
    assert [o.color for o in c3.objs if padj(o, c3)] == [6]


def test_actions_basic():
    g = G([[0, 0, 0, 0, 0],
           [0, 1, 1, 0, 0],
           [0, 0, 0, 0, 0],
           [0, 0, 0, 0, 2]])
    allp = P["p_true"].fn()
    big = P["p_largest"].fn()
    r = apply(g, "cc4", big, P["a_recolor"].fn(6))
    assert r[1, 1] == 6 and r[3, 4] == 2 and g[1, 1] == 1        # input untouched
    d = apply(g, "cc4", big, P["a_delete"].fn())
    assert (d[1] == 0).all()
    with pytest.raises(EvalError):
        apply(g, "cc4", P["p_color"].fn(9), P["a_delete"].fn())
    o = apply(g, "cc4", big, P["a_outline"].fn(3))
    assert o[0, 0] == 3 and o[2, 3] == 3 and o[1, 1] == 1 and o[3, 4] == 2 and o[2, 4] == 0
    m = apply(g, "cc4", allp, P["a_move"].fn(dsl.DIRS["down"]))
    assert m[3, 1] == 1 and m[3, 2] == 1 and m[3, 4] == 2 and m[1, 1] == 0
    mu = apply(g, "cc4", allp, P["a_move"].fn(dsl.DIRS["up"]))
    assert mu[0, 1] == 1 and mu[0, 4] == 2
    mb = apply(g, "cc4", big, P["a_move_border"].fn(dsl.DIRS["right"]))
    assert mb[1, 3] == 1 and mb[1, 4] == 1 and mb[1, 1] == 0
    by = apply(g, "cc4", big, P["a_move_by"].fn(dsl.DIRS["down"], 1))
    assert by[2, 1] == 1 and by[1, 1] == 0
    ry = apply(g, "cc4", P["p_color"].fn(2), P["a_ray"].fn(dsl.DIRS["up"]))
    assert (ry[:, 4] == 2).all()
    rl = apply(g, "cc4", big, P["a_ray"].fn(dsl.DIRS["right"]))
    assert (rl[1, 1:] == 1).all()
    rc = apply(g, "cc4", big, P["a_ray_c"].fn(dsl.DIRS["left"], 4))
    assert rc[1, 0] == 4
    hl = apply(g, "cc4", big, P["a_hline"].fn(5))
    assert hl[1, 0] == 5 and hl[1, 4] == 5 and hl[1, 1] == 1
    vl = apply(g, "cc4", P["p_color"].fn(2), P["a_vline"].fn(5))
    assert vl[0, 4] == 5 and vl[3, 4] == 2


def test_actions_more():
    g = G([[0, 0, 0, 0, 0, 0],
           [0, 7, 7, 0, 0, 0],
           [0, 7, 0, 0, 0, 0],
           [0, 0, 0, 0, 0, 0]])
    p = P["p_true"].fn()
    cp = apply(g, "cc4", p, P["a_copy"].fn(dsl.DIRS["right"]))
    assert cp[1, 3] == 7 and cp[1, 4] == 7 and cp[2, 3] == 7 and cp[2, 4] == 0
    rf = apply(g, "cc4", p, P["a_reflect"].fn(dsl.DIRS["right"]))
    assert rf[1, 3] == 7 and rf[1, 4] == 7 and rf[2, 4] == 7 and rf[2, 3] == 0
    ml = apply(g, "cc4", p, P["a_mirror_lr"].fn())
    assert ml[1, 1] == 7 and ml[1, 2] == 7 and ml[2, 2] == 7 and ml[2, 1] == 0
    mu = apply(g, "cc4", p, P["a_mirror_ud"].fn())
    assert mu[2, 1] == 7 and mu[2, 2] == 7 and mu[1, 1] == 7 and mu[1, 2] == 0
    fb = apply(g, "cc4", p, P["a_fill_bbox"].fn(3))
    assert fb[2, 2] == 3 and fb[1, 1] == 7
    ring = G([[0, 0, 0, 0, 0], [0, 4, 4, 4, 0], [0, 4, 0, 4, 0], [0, 4, 4, 4, 0]])
    fh = apply(ring, "cc4", p, P["a_fill_holes"].fn(2))
    assert fh[2, 2] == 2 and fh[0, 0] == 0
    th = apply(ring, "cc4", p, P["a_ray_thru"].fn(dsl.DIRS["up"]))
    assert (th[0, 1:4] == 4).all()


def test_object_combinators():
    g = G([[0, 0, 0, 0],
           [0, 1, 1, 0],
           [0, 0, 0, 0],
           [3, 0, 0, 2]])
    k = P["keep"].fn(g, "cc4", P["p_largest"].fn())
    assert k[1, 1] == 1 and k[3, 0] == 0 and k[3, 3] == 0
    c = P["crop_sel"].fn(g, "cc4", P["p_largest"].fn())
    assert (c == G([[1, 1]])).all()
    o = P["the_obj"].fn(g, "cc4", P["p_true"].fn())
    assert o.color == 1
    assert P["obj_color"].fn(o) == 1
    assert P["count_sel"].fn(g, "cc4", P["p_size_eq"].fn(1)) == 2
    assert (P["bar"].fn(3, 4) == G([[4, 4, 4]])).all()
    with pytest.raises(EvalError):
        P["bar"].fn(0, 4)


def test_own_colour_grow_center():
    g = G([[0, 0, 0, 0, 0, 0, 0],
           [0, 5, 5, 5, 0, 0, 0],
           [0, 5, 0, 5, 0, 0, 0],
           [0, 5, 5, 5, 0, 0, 0],
           [0, 0, 0, 0, 0, 0, 0],
           [0, 0, 0, 0, 0, 0, 0]])
    p = P["p_true"].fn()
    own = P["c_own"].fn()
    assert own == -1
    fh = apply(g, "cc4", p, P["a_fill_holes"].fn(own))
    assert fh[2, 2] == 5
    with pytest.raises(EvalError):
        fn("recolor", g, own, 3)
    with pytest.raises(EvalError):
        fn("keep_color", g, own)
    with pytest.raises(EvalError):
        P["p_color"].fn(own)
    with pytest.raises(EvalError):
        apply(g, "cc4", p, P["a_recolor"].fn(own))
    gr = apply(g, "cc4", p, P["a_grow"].fn())
    assert gr[0, 1] == 5 and gr[2, 4] == 5 and gr[0, 0] == 0 and gr[2, 2] == 5
    ce = apply(g, "cc4", p, P["a_center"].fn(8))
    assert ce[2, 2] == 8 and (ce == 8).sum() == 1
    line = G([[0, 0, 0, 0, 0], [3, 3, 3, 3, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]])
    cl = apply(line, "cc4", p, P["a_center"].fn(2))
    assert cl[1, 1] == 2 and cl[1, 2] == 2 and cl[1, 0] == 3
    hl = apply(line, "cc4", p, P["a_hline"].fn(own))
    assert hl[1, 4] == 3
