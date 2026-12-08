"""Metrics computed on the evaluator side (prediction / calibration / decision) and model-side diagnostics
(weight spectra, activation-based dormant units and feature rank)."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch


# ------------------------------------------------------------------------------------------------ statistics
def mean_ci(x: Sequence[float], level: float = 0.95) -> dict:
    """Mean with a t-interval over independent seeds (n >= 2), plus the per-seed values."""
    a = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    n = len(a)
    if n == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0, "values": []}
    m = float(a.mean())
    if n < 2:
        return {"mean": m, "lo": None, "hi": None, "n": n, "values": a.tolist()}
    from scipy import stats
    se = float(a.std(ddof=1) / math.sqrt(n))
    t = float(stats.t.ppf(0.5 + level / 2, n - 1))
    return {"mean": m, "lo": m - t * se, "hi": m + t * se, "n": n, "values": a.tolist()}


def auroc(y: np.ndarray, s: np.ndarray) -> Optional[float]:
    y, s = np.asarray(y, float), np.asarray(s, float)
    pos, neg = s[y > 0.5], s[y <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return None
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def bce(y, p) -> float:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def ece(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    e, n = 0.0, len(y)
    edges = np.linspace(0, 1, bins + 1)
    for i in range(bins):
        m = (p >= edges[i]) & ((p < edges[i + 1]) if i < bins - 1 else (p <= edges[i + 1]))
        if m.any():
            e += m.sum() / n * abs(p[m].mean() - y[m].mean())
    return float(e)


def spearman(a, b) -> Optional[float]:
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    return float(spearmanr(a, b).correlation)


# ------------------------------------------------------------------------------------------------ prediction audit
def prediction_metrics(truth: List[dict], preds: List[dict]) -> dict:
    """Pooled (across decisions) and within-decision (action discrimination) metrics of the learner's predictions
    against the evaluator's ground truth. Missing prediction fields are skipped."""
    out: Dict[str, Optional[float]] = {}
    if not preds or "U" not in preds[0]:
        if preds and preds[0].get("U_retrieval") is not None:
            pass
        else:
            return out
    key = "U" if "U" in preds[0] else "U_retrieval"
    newy = np.concatenate([t["new"] for t in truth])
    succ = np.concatenate([t["success"] for t in truth])
    ov = np.concatenate([t["oracle_v"] for t in truth])
    if "p_ver" in preds[0]:
        pv = np.concatenate([p["p_ver"] for p in preds])
        out.update(ver_auroc=auroc(newy, pv), ver_brier=brier(newy, pv), ver_bce=bce(newy, pv), ver_ece=ece(newy, pv),
                   ver_base_rate=float(newy.mean()), ver_mean_pred=float(pv.mean()))
    if "q" in preds[0]:
        q = np.concatenate([p["q"] for p in preds])
        out.update(q_ece_vs_oracle=ece(ov, q), q_mean=float(q.mean()), oracle_v_mean=float(ov.mean()),
                   q_auroc_success=auroc(succ, q), q_brier_oracle=brier(ov, q))
    if "world_mean" in preds[0]:
        wm = np.concatenate([np.asarray(p["world_mean"]) for p in preds])
        wv = np.concatenate([np.asarray(p["world_var"]) for p in preds])
        d = np.concatenate([t["delta"] for t in truth])
        out.update(world_mse=float(np.mean((wm - d) ** 2)), world_mse_zero=float(np.mean(d ** 2)),
                   world_nll=float(np.mean(0.5 * ((wm - d) ** 2 / wv + np.log(wv) + math.log(2 * math.pi)))))
    if "fast_mean" in preds[0]:
        fm = np.concatenate([p["fast_mean"] for p in preds])
        pr = np.concatenate([t["progress"] for t in truth])
        out.update(fast_mse=float(np.mean((fm - pr) ** 2)), fast_mse_zero=float(np.mean(pr ** 2)),
                   fast_corr=spearman(fm, pr))
    # within-decision action discrimination of the decision score U
    rho, top1, regret, auc_w = [], [], [], []
    for t, p in zip(truth, preds):
        u = np.asarray(p[key] if p.get(key) is not None else [], float)
        if len(u) == 0:
            continue
        val = t["oracle_v"] + 0.5 * t["new"] + 0.1 * np.tanh(t["progress"])      # graded true candidate value
        r = spearman(u, val)
        if r is not None:
            rho.append(r)
        best = val.max()
        top1.append(float(val[int(np.argmax(u))] >= best - 1e-9))
        regret.append(float(best - val[int(np.argmax(u))]))
        a = auroc(t["new"], u)
        if a is not None:
            auc_w.append(a)
    out.update(within_spearman=float(np.mean(rho)) if rho else None, within_top1=float(np.mean(top1)) if top1 else None,
               within_regret=float(np.mean(regret)) if regret else None,
               within_ver_auroc=float(np.mean(auc_w)) if auc_w else None,
               chance_top1=float(np.mean([np.mean(t["oracle_v"] + 0.5 * t["new"] + 0.1 * np.tanh(t["progress"])
                                                  >= (t["oracle_v"] + 0.5 * t["new"] + 0.1 * np.tanh(t["progress"])).max()
                                                  - 1e-9) for t in truth])))
    return out


# ------------------------------------------------------------------------------------------------ weight spectra
def _spectral(W: torch.Tensor) -> dict:
    s = torch.linalg.svdvals(W.double())
    if float(s.sum()) <= 0:
        return {"stable_rank": 0.0, "eff_rank_frac": 0.0}
    p = s / s.sum()
    H = float(-(p * torch.log(p.clamp_min(1e-30))).sum())
    return {"stable_rank": float((s ** 2).sum() / s[0] ** 2), "eff_rank_frac": math.exp(H) / len(s)}


def weight_stats(model) -> dict:
    per_group: Dict[str, dict] = {}
    for n, p in model.named_parameters():
        g = model.module_group_of(n)
        d = per_group.setdefault(g, {"sq": 0.0, "sr": [], "er": []})
        d["sq"] += float(p.detach().double().pow(2).sum())
        if p.dim() == 2 and min(p.shape) >= 4:
            sp = _spectral(p.detach())
            d["sr"].append(sp["stable_rank"])
            d["er"].append(sp["eff_rank_frac"])
    out = {}
    for g, d in per_group.items():
        out[g] = {"norm": math.sqrt(d["sq"]), "stable_rank_mean": float(np.mean(d["sr"])) if d["sr"] else None,
                  "eff_rank_frac_mean": float(np.mean(d["er"])) if d["er"] else None}
    return out


@torch.no_grad()
def activation_stats(model, x) -> dict:
    """Activation-based plasticity indicators on a fixed input batch: dormant SwiGLU units (normalised mean |act|
    < 0.1 of the layer mean, Sokar et al.'s tau-dormant criterion) and the effective rank of b, z, phi."""
    acts: Dict[str, List[torch.Tensor]] = {}
    hooks = []
    for name, mod in model.named_modules():
        if type(mod).__name__ == "SwiGLU":
            def hook(m, inp, out, name=name):
                xin = inp[0]
                a = torch.nn.functional.silu(m.w1(xin)) * m.w2(xin)
                acts.setdefault(name, []).append(a.reshape(-1, a.shape[-1]).abs())
            hooks.append(mod.register_forward_hook(hook))
    was = model.training
    model.eval()
    try:
        o = model.decide_forward(x)
    finally:
        model.train(was)
        for h in hooks:
            h.remove()
    dormant = {}
    for n, lst in acts.items():
        a = torch.cat(lst).mean(0)
        score = a / a.mean().clamp_min(1e-12)
        dormant[n] = float((score < 0.1).float().mean())

    def erank(M):
        M = M.reshape(-1, M.shape[-1]).double()
        M = M - M.mean(0, keepdim=True)
        s = torch.linalg.svdvals(M)
        if float(s.sum()) <= 0:
            return 0.0
        p = s / s.sum()
        return float(math.exp(float(-(p * torch.log(p.clamp_min(1e-30))).sum())))
    return {"dormant_frac": dormant, "dormant_mean": float(np.mean(list(dormant.values()))) if dormant else None,
            "erank_b": erank(o.b), "erank_z": erank(o.z), "erank_phi": erank(o.phi),
            "b_pairwise_rel_dist": float(torch.pdist(o.b.double()).mean() / o.b.double().norm(dim=-1).mean())}
