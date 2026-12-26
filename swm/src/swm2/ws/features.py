"""Generic task descriptors for the recognition model.

Computed only from a task's demonstration pairs (and inputs): shape relation, colour statistics and changes,
object counts and sizes in vs out, what kind of cells change (added / deleted / recoloured), whether changes are
whole objects, translations, rays along rows/columns, symmetry, periodicity. No ids, labels or generator metadata.
"""
from __future__ import annotations

import numpy as np

from .grid import bg_of, segment

NAMES = (
    "same_shape", "out_smaller", "out_larger", "log_h_ratio", "log_w_ratio", "in_cells", "out_cells",
    "n_col_in", "n_col_out", "col_added", "col_removed", "frac_changed", "frac_add", "frac_del", "frac_rec",
    "chg_add_share", "chg_del_share", "chg_rec_share", "out_subset_in", "in_subset_out", "add_colors_in_input",
    "n_obj_in", "n_obj_out", "d_obj", "obj_size_in", "obj_size_out", "n_obj4_minus_8", "multicolor_objs",
    "sym_lr_in", "sym_ud_in", "sym_lr_out", "sym_ud_out", "del_whole_obj", "rec_whole_obj", "moved_objs",
    "add_on_lines", "add_adjacent", "add_enclosed", "chg_bbox_frac", "singletons_in", "largest_obj_frac",
    "period_in", "n_shapes_in", "bg_nonzero", "out_const_shape", "fg_frac_in", "fg_frac_out", "add_extends_obj",
    "rec_one_color", "add_one_color", "del_color_unique",
)
DIM = len(NAMES)


def _sym(g):
    return float((g == g[:, ::-1]).all()), float((g == g[::-1]).all())


def _period_score(g):
    H, W = g.shape
    best = 0.0
    for py in range(1, min(H, 6) + 1):
        for px in range(1, min(W, 6) + 1):
            if py * px * 3 > H * W or (py == H and px == W):
                continue
            t = np.tile(g[:py, :px], (H // py + 1, W // px + 1))[:H, :W]
            best = max(best, float((t == g).mean()))
    return best


def _enclosed(free):
    H, W = free.shape
    reach = np.zeros_like(free)
    reach[0, :] = free[0, :]; reach[-1, :] = free[-1, :]; reach[:, 0] = free[:, 0]; reach[:, -1] = free[:, -1]
    for _ in range(H * W):
        n = reach.copy()
        n[1:, :] |= reach[:-1, :]; n[:-1, :] |= reach[1:, :]; n[:, 1:] |= reach[:, :-1]; n[:, :-1] |= reach[:, 1:]
        n &= free
        if (n == reach).all():
            break
        reach = n
    return free & ~reach


def pair_features(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    f = dict.fromkeys(NAMES, 0.0)
    bx, by = bg_of(x), bg_of(y)
    same = x.shape == y.shape
    f["same_shape"] = float(same)
    f["out_smaller"] = float(y.size < x.size)
    f["out_larger"] = float(y.size > x.size)
    f["log_h_ratio"] = float(np.log2(y.shape[0] / x.shape[0]))
    f["log_w_ratio"] = float(np.log2(y.shape[1] / x.shape[1]))
    f["in_cells"] = x.size / 900.0
    f["out_cells"] = y.size / 900.0
    cx, cy = set(np.unique(x).tolist()), set(np.unique(y).tolist())
    f["n_col_in"] = len(cx) / 10.0
    f["n_col_out"] = len(cy) / 10.0
    f["col_added"] = float(bool(cy - cx))
    f["col_removed"] = float(bool(cx - cy))
    f["bg_nonzero"] = float(bx != 0)
    f["fg_frac_in"] = float((x != bx).mean())
    f["fg_frac_out"] = float((y != by).mean())
    ox = segment(x, "mc8").objs
    oy = segment(y, "mc8").objs
    f["n_obj_in"] = np.log1p(len(ox)) / 4
    f["n_obj_out"] = np.log1p(len(oy)) / 4
    f["d_obj"] = float(np.sign(len(oy) - len(ox)))
    f["obj_size_in"] = np.log1p(np.mean([o.size for o in ox])) / 6 if ox else 0.0
    f["obj_size_out"] = np.log1p(np.mean([o.size for o in oy])) / 6 if oy else 0.0
    o4 = segment(x, "cc4").objs
    o8 = segment(x, "cc8").objs
    f["n_obj4_minus_8"] = float(len(o4) > len(o8))
    f["multicolor_objs"] = float(np.mean([o.ncolors() > 1 for o in ox])) if ox else 0.0
    f["singletons_in"] = float(np.mean([o.size == 1 for o in o8])) if o8 else 0.0
    nfg = max(1, int((x != bx).sum()))
    f["largest_obj_frac"] = max((o.size for o in ox), default=0) / nfg
    f["n_shapes_in"] = np.log1p(len({o.shape_key() for o in o8})) / 4
    f["sym_lr_in"], f["sym_ud_in"] = _sym(x)
    f["sym_lr_out"], f["sym_ud_out"] = _sym(y)
    f["period_in"] = _period_score(x)
    if same:
        d = x != y
        add = (x == bx) & (y != bx)
        dele = (x != bx) & (y == bx)
        rec = (x != bx) & (y != bx) & d
        n = x.size
        nd = max(1, int(d.sum()))
        f["frac_changed"] = float(d.mean())
        f["frac_add"], f["frac_del"], f["frac_rec"] = add.sum() / n, dele.sum() / n, rec.sum() / n
        f["chg_add_share"], f["chg_del_share"], f["chg_rec_share"] = add.sum() / nd, dele.sum() / nd, rec.sum() / nd
        f["out_subset_in"] = float(((y == by) | (y == x)).all())
        f["in_subset_out"] = float(((x == bx) | (y == x)).all())
        if add.any():
            f["add_colors_in_input"] = float(set(np.unique(y[add]).tolist()) <= cx - {bx})
            f["add_one_color"] = float(len(np.unique(y[add])) == 1)
            ar, ac = np.nonzero(add)
            fgr = set(np.nonzero((x != bx).any(1))[0].tolist())
            fgc = set(np.nonzero((x != bx).any(0))[0].tolist())
            f["add_on_lines"] = float(np.mean([(r in fgr) or (c in fgc) for r, c in zip(ar, ac)]))
            fg = x != bx
            nb = np.zeros_like(fg)
            nb[1:, :] |= fg[:-1, :]; nb[:-1, :] |= fg[1:, :]; nb[:, 1:] |= fg[:, :-1]; nb[:, :-1] |= fg[:, 1:]
            f["add_adjacent"] = float(nb[add].mean())
            f["add_enclosed"] = float(_enclosed(x == bx)[add].mean())
            same_col = 0
            for r, c in zip(ar[:50], ac[:50]):
                v = y[r, c]
                same_col += bool((x[r, :] == v).any() or (x[:, c] == v).any())
            f["add_extends_obj"] = same_col / min(50, len(ar))
        if rec.any():
            f["rec_one_color"] = float(len(np.unique(y[rec])) == 1)
        if d.any():
            rr, cc = np.nonzero(d)
            f["chg_bbox_frac"] = (rr.max() - rr.min() + 1) * (cc.max() - cc.min() + 1) / n
        if dele.any() and o8:
            lab = segment(x, "cc8").labels
            whole = [bool(dele[o.rows, o.cols].all()) for o in o8 if dele[o.rows, o.cols].any()]
            f["del_whole_obj"] = float(np.mean(whole)) if whole else 0.0
            delc = set(np.unique(x[dele]).tolist())
            cnt = segment(x, "cc8").color_counts
            f["del_color_unique"] = float(all(cnt[c] == 1 for c in delc))
            del lab
        if rec.any() and o8:
            whole = [bool(rec[o.rows, o.cols].all()) for o in o8 if rec[o.rows, o.cols].any()]
            f["rec_whole_obj"] = float(np.mean(whole)) if whole else 0.0
        if ox and oy:
            kx = {o.shape_key() + o.patch().tobytes(): (o.r0, o.c0) for o in ox}
            mv = 0
            for o in oy:
                k = o.shape_key() + o.patch().tobytes()
                if k in kx and kx[k] != (o.r0, o.c0):
                    mv += 1
            f["moved_objs"] = mv / len(oy)
    return np.array([f[k] for k in NAMES], dtype=np.float64)


def task_features(demo_in, demo_out) -> np.ndarray:
    fs = np.stack([pair_features(x, y) for x, y in zip(demo_in, demo_out)])
    v = fs.mean(0)
    k = NAMES.index("out_const_shape")
    v[k] = float(len({y.shape for y in demo_out}) == 1)
    return v
