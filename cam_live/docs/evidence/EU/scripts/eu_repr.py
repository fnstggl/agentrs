"""EU (redirection 2026-11-29b, 3A): does CAM's latent keep the distinctions between experiences that matter for
consequences? Linear probes, held out by live run (train on two stores, test on the third), of world-state facts
from the core belief b (candidate-independent) and the chosen action's decision latent z, with the full window and
with the window cut to goal / tools + newest 3 items; the readout's output r for comparison. Weights: the seeded
initialisation (fresh) or attempt 4's final checkpoint (CAM after its live learning).

Facts (from the objective's own earlier records):
  last_write_refused   the objective's latest write was denied (rate limit / permission)
  writes_hour_ge5      >= 5 successful writes in the hour before the decision (the live limit was 10 / h)
  repeat_action        the chosen action was executed before in the objective
  outcome_ok           the chosen action executed ok (the consequence itself)

    python eu_repr.py --weights init|<ckpt weights dir> --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from eu_common import Cut, auc, build, open_store  # noqa: E402
from eu_heur import is_write  # noqa: E402
from eu_replay import executed, store_path  # noqa: E402

LIVE = ("live_104208Z", "live_144554Z", "live_223555Z")


def facts(rows):
    out, st = {}, {}
    for r in rows:
        s = st.setdefault(r["objective_id"], {"lw": None, "w": [], "keys": set()})
        a = r["chosen"]
        out[r["exp_id"]] = {"last_write_refused": int(s["lw"] == "denied"),
                            "writes_hour_ge5": int(sum(1 for t in s["w"] if r["ts"] - t < 3600) >= 5),
                            "repeat_action": int(a["key"] in s["keys"]),
                            "outcome_ok": int(r["status"] == "ok") if r["status"] != "needs_approval" else None}
        s["keys"].add(a["key"])
        if is_write(a["operation"]) and r["status"] != "needs_approval":
            s["lw"] = r["status"]
            if r["status"] == "ok":
                s["w"].append(r["ts"])
    return out


def fit_logreg(X, y, lam):
    w = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) + lam * w
        H = X.T @ (X * (p * (1 - p))[:, None]) + lam * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


PCA = 32


def probe(Xtr, ytr, Xte, yte, groups):
    """Standardise on train; PCA to 32 dims; L2 chosen by leave-one-store-out among the training stores."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    P = Vt[:PCA].T
    A, B = np.c_[np.ones(len(A)), A @ P], np.c_[np.ones(len(B)), B @ P]
    best, best_lam = -1, 1.0
    for lam in (0.1, 1.0, 10.0, 100.0):
        s = []
        for g in set(groups):
            tr, va = groups != g, groups == g
            if len(set(ytr[tr])) < 2 or len(set(ytr[va])) < 2:
                continue
            w = fit_logreg(A[tr], ytr[tr], lam)
            s.append(auc(list(zip(A[va] @ w, ytr[va]))) or 0.5)
        m = float(np.mean(s)) if s else 0.5
        if m > best:
            best, best_lam = m, lam
    w = fit_logreg(A, ytr, best_lam)
    return auc(list(zip(B @ w, yte))), best_lam


@torch.no_grad()
def encode(model, store, recs, cut, ro_head=None):
    from cam_live.learning_api import encode_decisions
    out = {}
    with Cut(model, cut):
        for i in range(0, len(recs), 16):
            ch = recs[i:i + 16]
            b = encode_decisions(model, store, ch, grad=False)
            ctx = [store.items(r.context_item_refs) for r in ch]
            e_a, _ = model.encode_actions([[r.decision.chosen] for r in ch])
            e_g = model.encode_goals([r.goal_text for r in ch])
            z = model.decision_latent(b.b, e_a, e_g)
            for k, r in enumerate(ch):
                out[r.exp_id] = {"b": b.b[k].float().cpu().numpy(), "z": z[k, 0].float().cpu().numpy()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="init")
    ap.add_argument("--cache", default="/workspace/camlive/runs/cam_live/eu/emb_cache.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pca", type=int, default=32)
    ap.add_argument("--center", action="store_true")
    a = ap.parse_args()
    global PCA
    PCA = a.pca
    from cam_live.config import CamLiveConfig
    cfg = __import__("eu_common").load_cfg()
    cfg.device = "cuda"
    model = build(cfg, a.cache, "cuda")
    loaded = None
    if a.weights != "init":
        sd = {}
        if a.weights.endswith(".pt"):                      # a replay's model.trainable_state()
            sd = torch.load(a.weights, map_location="cuda")
        else:
            from safetensors.torch import load_file
            for g in ("experiential", "heads"):
                p = os.path.join(a.weights, f"{g}.safetensors")
                if os.path.exists(p):
                    sd.update(load_file(p, device="cuda"))
        from cam_live.predict.content import ensure_content_head
        from cam_live.predict.heads import attach_heads
        attach_heads(model)
        ensure_content_head(model)
        rep = model.load_trainable_state(sd, strict=False)
        loaded = {k: len(v) for k, v in rep.items()}
    if a.center:                       # 3A: the trunk centred on the mean belief of these stores (as trained)
        model.exp.trunk.center_belief = True
    model.eval()
    if a.center:
        from cam_live.learning_api import encode_decisions
        bs = []
        with torch.no_grad():
            for n in LIVE:
                st0 = open_store(store_path(n))
                rr = executed(sorted(st0.all(), key=lambda r: (r.decision.ts, r.exp_id)))
                for i in range(0, len(rr), 16):
                    bs.append(encode_decisions(model, st0, rr[i:i + 16], grad=False).b.float())
        model.exp.trunk.b_mean.copy_(torch.cat(bs).mean(0))
    feats = {}
    F = {}
    recs = {}
    for n in LIVE:
        st = open_store(store_path(n))
        recs[n] = executed(sorted(st.all(), key=lambda r: (r.decision.ts, r.exp_id)))
        F[n] = facts(pickle.load(open(f"/workspace/camlive/runs/cam_live/eu/ds/{n}.pkl", "rb"))["rows"])
        feats[n] = {"full": encode(model, st, recs[n], None), "cut3": encode(model, st, recs[n], 3)}
    res = {"weights": a.weights, "loaded": loaded, "probes": [], "geometry": {}}
    from eu_horizon import stats
    for n in LIVE:
        for src in ("b", "z"):
            X = torch.tensor(np.stack([feats[n]["full"][r.exp_id][src] for r in recs[n]]))
            res["geometry"][f"{n}:{src}"] = stats(X)
    print(json.dumps({"geometry": {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in res["geometry"].items()}}),
          flush=True)
    for fact, src in (("last_write_refused", "b"), ("writes_hour_ge5", "b"), ("repeat_action", "z"),
                      ("outcome_ok", "z"), ("last_write_refused", "z")):
        for cond in ("full", "cut3"):
            row = {"fact": fact, "latent": src, "window": cond}
            for T in LIVE:
                tr = [n for n in LIVE if n != T]
                Xtr, ytr, gtr = [], [], []
                for n in tr:
                    for r in recs[n]:
                        v = F[n][r.exp_id][fact]
                        if v is not None:
                            Xtr.append(feats[n][cond][r.exp_id][src]); ytr.append(v); gtr.append(n)
                Xte = [feats[T][cond][r.exp_id][src] for r in recs[T] if F[T][r.exp_id][fact] is not None]
                yte = [F[T][r.exp_id][fact] for r in recs[T] if F[T][r.exp_id][fact] is not None]
                if len(set(yte)) < 2 or len(set(ytr)) < 2:
                    row[T] = None
                    continue
                aucv, lam = probe(np.array(Xtr), np.array(ytr, dtype=float), np.array(Xte), np.array(yte, dtype=float),
                                  np.array(gtr))
                row[T] = {"auc": aucv, "lam": lam, "base": float(np.mean(yte)), "n": len(yte)}
            res["probes"].append(row)
            print(json.dumps({k: (v if not isinstance(v, dict) else round(v["auc"], 3)) for k, v in row.items()}),
                  flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
