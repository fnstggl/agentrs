"""Metrics with task-cluster bootstrap confidence intervals and paired differences against a reference predictor.

All functions take per-row numpy arrays and a cluster id per row (the task). The bootstrap resamples clusters with
replacement (percentile 95% intervals); paired differences are computed inside each resample on the same rows.
"""
from __future__ import annotations

from typing import Any

import numpy as np

P_FLOOR = 1e-4
N_BINS = 10


def _ci(est: float, boots: np.ndarray) -> dict[str, float]:
    boots = boots[np.isfinite(boots)]
    if not np.isfinite(est) or boots.size == 0:
        return {"est": None if not np.isfinite(est) else round(float(est), 5), "lo": None, "hi": None}
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"est": round(float(est), 5), "lo": round(float(lo), 5), "hi": round(float(hi), 5)}


def cluster_index(clusters: list[str]) -> tuple[np.ndarray, int]:
    ids: dict[str, int] = {}
    arr = np.array([ids.setdefault(c, len(ids)) for c in clusters], dtype=int)
    return arr, len(ids)


def resamples(n_clusters: int, b: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_clusters, size=(b, n_clusters))


def _sums(values: np.ndarray, cl: np.ndarray, c: int) -> np.ndarray:
    out = np.zeros((c,) + values.shape[1:])
    np.add.at(out, cl, values)
    return out


def boot_mean(values: np.ndarray, cl: np.ndarray, c: int, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """values: (n, k). -> (point means (k,), bootstrap means (B, k))."""
    if values.ndim == 1:
        values = values[:, None]
    s = _sums(values, cl, c)
    n = np.bincount(cl, minlength=c).astype(float)
    tot = n[idx].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        boots = s[idx].sum(1) / tot[:, None]
        point = values.mean(0) if len(values) else np.full(values.shape[1], np.nan)
    return point, boots


def ece_parts(conf: np.ndarray, correct: np.ndarray, cl: np.ndarray, c: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-cluster, per-bin sums of confidence and of correctness (equal-width bins on [0, 1])."""
    b = np.minimum((conf * N_BINS).astype(int), N_BINS - 1)
    sc = np.zeros((c, N_BINS))
    sy = np.zeros((c, N_BINS))
    np.add.at(sc, (cl, b), conf)
    np.add.at(sy, (cl, b), correct)
    return sc, sy


def ece_from(sc: np.ndarray, sy: np.ndarray, n: float | np.ndarray) -> Any:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.abs(sc - sy).sum(-1) / n


def ece(conf: np.ndarray, correct: np.ndarray) -> float:
    if len(conf) == 0:
        return float("nan")
    cl = np.zeros(len(conf), dtype=int)
    sc, sy = ece_parts(conf, correct, cl, 1)
    return float(ece_from(sc[0], sy[0], len(conf)))


def auroc(score: np.ndarray, y: np.ndarray) -> float:
    pos = int(y.sum())
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    _, inv, cnt = np.unique(score, return_inverse=True, return_counts=True)
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    rank = (start + (cnt + 1) / 2.0)[inv]  # average ranks, 1-based
    return float((rank[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def auprc(score: np.ndarray, y: np.ndarray) -> float:
    """Average precision with tied scores handled as one threshold."""
    pos = int(y.sum())
    if pos == 0 or len(y) == 0:
        return float("nan")
    order = np.argsort(-score, kind="stable")
    s, t = score[order], y[order]
    last = np.r_[s[1:] != s[:-1], True]  # last element of each tie group
    tp = np.cumsum(t)[last]
    k = (np.arange(len(s)) + 1)[last]
    prec = tp / k
    rec = tp / pos
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def prf(flag: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    return {"flagged": tp + fp, "tp": tp, "fp": fp, "fn": fn,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None}


def threshold_for_precision(score: np.ndarray, y: np.ndarray, precision: float = 0.8, min_flagged: int = 5
                            ) -> float | None:
    """Lowest threshold t such that flagging ``score >= t`` has at least ``precision`` (and ``min_flagged`` flags);
    None if no threshold qualifies."""
    if len(score) == 0:
        return None
    order = np.argsort(-score, kind="stable")
    s, t = score[order], y[order]
    last = np.r_[s[1:] != s[:-1], True]
    tp = np.cumsum(t)[last]
    k = (np.arange(len(s)) + 1)[last]
    ok = (tp / k >= precision) & (k >= min_flagged)
    if not ok.any():
        return None
    return float(s[last][np.where(ok)[0][-1]])


def summarize(arr: dict[str, dict[str, np.ndarray]], clusters: list[str], *, base: str = "W1", binary: bool = False,
              b: int = 1000, b_rank: int = 200, seed: int = 0, mask: np.ndarray | None = None) -> dict[str, Any]:
    """``arr[name]`` holds per-row arrays ``p_true``, ``correct``, ``conf``, ``brier``, ``abst`` (bool) and, for a
    binary target, ``p_pos`` (probability of the positive class "err") and ``y`` (1 = positive).

    Two views per predictor: ``full`` -- abstentions are answered by ``base`` (so a predictor is "base + its
    overrides") -- and ``covered`` -- only the rows it answers. Paired differences are predictor minus ``base``.
    """
    names = list(arr)
    if mask is None:
        mask = np.ones(len(clusters), dtype=bool)
    sel = np.where(mask)[0]
    cl_all, _ = cluster_index(clusters)
    uniq, cl = np.unique(cl_all[sel], return_inverse=True)
    c = len(uniq)
    out: dict[str, Any] = {"n": int(len(sel)), "n_clusters": int(c), "predictors": {}}
    if len(sel) == 0 or c == 0:
        return out
    idx = resamples(c, b, seed)
    nb = np.bincount(cl, minlength=c).astype(float)[idx].sum(1)
    fields = ("p_true", "correct", "conf", "brier") + (("p_pos",) if binary else ())

    def view(name: str) -> dict[str, np.ndarray]:
        a = {k: arr[name][k][sel] for k in fields}
        ab = arr[name]["abst"][sel]
        if ab.any() and base in arr:
            for k in fields:
                a[k] = np.where(ab, arr[base][k][sel], a[k])
        a["abst"] = ab
        return a

    def stats(a: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
        ll = -np.log(np.clip(a["p_true"], P_FLOOR, 1.0))
        vals = np.stack([a["correct"], ll, a["brier"]], 1)
        pt, bt = boot_mean(vals, cl, c, idx)
        sc, sy = ece_parts(a["conf"], a["correct"], cl, c)
        e_pt = float(ece_from(sc.sum(0), sy.sum(0), float(len(sel))))
        e_bt = ece_from(sc[idx].sum(1), sy[idx].sum(1), nb)
        return pt, bt, e_pt, e_bt

    y = arr[names[0]]["y"][sel] if binary else None
    rank_idx = resamples(c, b_rank, seed + 1) if binary else None
    members = [np.where(cl == i)[0] for i in range(c)] if binary else None

    def rank_stats(score: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
        au, ap = auroc(score, y), auprc(score, y)
        bu, bp = np.empty(b_rank), np.empty(b_rank)
        for j in range(b_rank):
            rows = np.concatenate([members[i] for i in rank_idx[j]])
            bu[j], bp[j] = auroc(score[rows], y[rows]), auprc(score[rows], y[rows])
        return au, ap, bu, bp

    base_view = view(base) if base in arr else None
    base_stats = stats(base_view) if base_view is not None else None
    base_rank = rank_stats(base_view["p_pos"]) if (binary and base_view is not None) else None
    for name in names:
        a = view(name)
        pt, bt, e_pt, e_bt = stats(a)
        cov_pt, cov_bt = boot_mean((~a["abst"]).astype(float), cl, c, idx)
        r: dict[str, Any] = {"accuracy": _ci(pt[0], bt[:, 0]), "log_loss": _ci(pt[1], bt[:, 1]),
                             "brier": _ci(pt[2], bt[:, 2]), "ece": _ci(e_pt, e_bt),
                             "coverage": _ci(cov_pt[0], cov_bt[:, 0])}
        if base_stats is not None:
            bp, bb, be_pt, be_bt = base_stats
            r["diff_vs_" + base] = {"accuracy": _ci(pt[0] - bp[0], bt[:, 0] - bb[:, 0]),
                                    "log_loss": _ci(pt[1] - bp[1], bt[:, 1] - bb[:, 1]),
                                    "brier": _ci(pt[2] - bp[2], bt[:, 2] - bb[:, 2]),
                                    "ece": _ci(e_pt - be_pt, e_bt - be_bt)}
        # covered-only view
        cv = ~a["abst"]
        n_cv = int(cv.sum())
        r["covered"] = {"n": n_cv}
        if n_cv and base_view is not None:
            own = arr[name]
            ll_o = -np.log(np.clip(own["p_true"][sel][cv], P_FLOOR, 1.0))
            ll_b = -np.log(np.clip(base_view["p_true"][cv], P_FLOOR, 1.0))
            vals = np.stack([own["correct"][sel][cv], ll_o, own["correct"][sel][cv] - base_view["correct"][cv],
                             ll_o - ll_b], 1)
            ucl, ccl = np.unique(cl[cv], return_inverse=True)
            cidx = resamples(len(ucl), b, seed + 2)
            cpt, cbt = boot_mean(vals, ccl, len(ucl), cidx)
            r["covered"].update({"n_clusters": int(len(ucl)), "accuracy": _ci(cpt[0], cbt[:, 0]),
                                 "log_loss": _ci(cpt[1], cbt[:, 1]),
                                 "diff_vs_" + base: {"accuracy": _ci(cpt[2], cbt[:, 2]),
                                                     "log_loss": _ci(cpt[3], cbt[:, 3])}})
        if binary:
            au, ap, bu, bpz = rank_stats(a["p_pos"])
            r["auroc"], r["auprc"] = _ci(au, bu), _ci(ap, bpz)
            if base_rank is not None:
                r["diff_vs_" + base]["auroc"] = _ci(au - base_rank[0], bu - base_rank[2])
                r["diff_vs_" + base]["auprc"] = _ci(ap - base_rank[1], bpz - base_rank[3])
            r["at_0.5"] = prf(a["p_pos"] >= 0.5, y)
            r["at_0.8"] = prf(a["p_pos"] >= 0.8, y)
            r["positives"] = int(y.sum())
        out["predictors"][name] = r
    return out
