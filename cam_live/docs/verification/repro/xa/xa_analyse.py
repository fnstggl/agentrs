"""XA analysis of xa_model.py's features (Ornith-based CAM recomputed on recorded situations / candidate sets):
belief geometry, history probes, action distinguishability, ranking against the workshop's evaluation-only oracle,
value scale, rank agreement across checkpoints. Writes docs/evidence/XA/model_stages.json.

    python xa_analyse.py [--weights fresh,cq1o,cq2o,ck64] [--extra-tags tagA,tagB]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from xa_common import WS_RUNS, X, Oracle, boot_mean, load_ds, pairwise, rank_summary, spearman  # noqa: E402
from xa_recorded import History, units_of  # noqa: E402

UNITS = "workshop.units.from.{action}"
WRITE_HINTS = ("create", "modify", "delete", "edit", "send", "post", "update", "set_", "add_", "remove", "ban", "kick",
               "pin", "invite")


def is_write(op):
    tail = op.split(".", 1)[-1]
    return op.startswith("discord.") and any(tail.startswith(h) for h in WRITE_HINTS)


def geom(U):
    U = U.double()
    n = U.shape[0]
    if n < 3:
        return None
    d = torch.cdist(U, U)
    pair = float(d.sum() / (n * (n - 1))) / max(float(U.norm(dim=1).mean()), 1e-12)
    c = U - U.mean(0, keepdim=True)
    s = torch.linalg.svdvals(c)
    return {"pairwise_rel_distance": pair, "effective_rank": float((s.pow(2).sum() ** 2) / s.pow(4).sum().clamp_min(1e-30))}


def fit_logreg(X_, y, lam):
    w = np.zeros(X_.shape[1])
    for _ in range(60):
        p = 1 / (1 + np.exp(-np.clip(X_ @ w, -30, 30)))
        g = X_.T @ (p - y) + lam * w
        H = X_.T @ (X_ * (p * (1 - p))[:, None]) + lam * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def auc(s, y):
    s, y = np.asarray(s), np.asarray(y)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float(((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])).mean())


def probe(Xtr, ytr, gtr, Xte, yte, pca=32):
    """Standardise on train, PCA, L2 by leave-one-group-out on train; held-out AUC."""
    if len(set(ytr)) < 2 or len(set(yte)) < 2:
        return None
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    _, _, Vt = np.linalg.svd(A, full_matrices=False)
    P = Vt[:pca].T
    A, B = np.c_[np.ones(len(A)), A @ P], np.c_[np.ones(len(B)), B @ P]
    best, lam_b = -1, 1.0
    for lam in (0.1, 1.0, 10.0, 100.0):
        s = []
        for g in set(gtr):
            tr, va = gtr != g, gtr == g
            if len(set(ytr[tr])) < 2 or len(set(ytr[va])) < 2:
                continue
            w = fit_logreg(A[tr], ytr[tr], lam)
            s.append(auc(A[va] @ w, ytr[va]) or 0.5)
        m = float(np.mean(s)) if s else 0.5
        if m > best:
            best, lam_b = m, lam
    w = fit_logreg(A, ytr, lam_b)
    return {"auc": auc(B @ w, yte), "n_test": int(len(yte)), "base": float(np.mean(yte)), "lam": lam_b}


def load(tag, ds):
    p = f"{X}/feats/{tag}__{ds}.pt"
    return torch.load(p, map_location="cpu", weights_only=False) if os.path.exists(p) else None


def ws_labels(name):
    """Per exp_id: oracle per candidate, history facts computed from the run's own earlier records (evaluation
    only; never shown to anything trained here). History facts exclude the newest executed action, so they are not
    in the immediate observation."""
    meta = json.load(open(f"{X}/data/la/{name[3:]}/run.json"))
    cd = float(meta.get("cooldown_s") or 0.0)
    orc = Oracle(int(meta["world_seed"]), cd)
    hist = History()
    out, cur = {}, None
    for row in sorted(load_ds(name)["rows"], key=lambda r: (r["ts"], r["exp_id"])):
        if row["objective_id"] != cur:
            cur = row["objective_id"]
            orc.reset()
            hist.new_objective()
            last_t, seq = {}, []          # station -> last run time; executed records: (station or None, units)
        now = row["started"] or row["ts"]
        newest_station = seq[-1][0] if seq else None
        earlier_units = [u for _, u in seq[:-1] if u is not None]
        lab = {"world": int(meta["world_seed"]), "oracle": [], "is_run": [], "cool_hist": [], "seen_good": [],
               "hist_life_cd": [], "situ_good_before": int(bool(earlier_units) and max(earlier_units) >= 5.0)}
        for c in row["candidates"]:
            op, a = c["operation"], c["arguments"] or {}
            st = a.get("station")
            lab["oracle"].append(orc.value(op, a, now))
            lab["is_run"].append(op == "workshop.run")
            lab["cool_hist"].append(int(st in last_t and now - last_t[st] < cd)
                                    if (op == "workshop.run" and st != newest_station) else None)
            seen = hist.obj.get((st, a.get("recipe"))) if op == "workshop.run" else None
            lab["seen_good"].append(int(np.mean(seen) >= 3.0) if seen else None)
            lab["hist_life_cd"].append(hist.est(op, a, now, "life", cd))
        out[row["exp_id"]] = lab
        orc.observe(row, now)
        hist.observe(row, now)
        ch = row["chosen"]
        if ch["operation"] == "workshop.run" and row["status"] in ("ok", "failed"):
            last_t[ch["arguments"].get("station")] = now
            seq.append((ch["arguments"].get("station"), units_of(row) or 0.0))
        else:
            seq.append((None, None))
    return out


def live_facts(name):
    rows = sorted(load_ds(name)["rows"], key=lambda r: (r["ts"], r["exp_id"]))
    out, st = {}, {}
    for r in rows:
        s = st.setdefault(r["objective_id"], {"lw": None, "keys": set(), "bfail": 0, "n": 0})
        a = r["chosen"]
        out[r["exp_id"]] = {"last_write_refused": int(s["lw"] == "denied"), "repeat_action": int(a["key"] in s["keys"]),
                            "browser_failed_before": int(s["bfail"] > 0), "n_prior_ge10": int(s["n"] >= 10)}
        s["keys"].add(a["key"])
        s["n"] += 1
        if is_write(a["operation"]) and r["status"] != "needs_approval":
            s["lw"] = r["status"]
        if a["operation"].startswith("browser.") and r["status"] in ("failed", "denied"):
            s["bfail"] += 1
    return out


def signals(f, i=None):
    """Per-candidate prediction vectors of one record."""
    n = len(f["p_ok"])
    s = {"p_ok": f["p_ok"].numpy(), "p_new": f["p_new"].numpy(), "p_refused": f["p_refused"].numpy(),
         "eval_logit": f["eval_logit"].numpy(), "policy_logit": f["policy_logit"].numpy()}
    metrics = set().union(*[set(w) for w in f["wm"]]) if f["wm"] else set()
    for m in metrics:
        if all(m in w for w in f["wm"]):
            s["wm:" + m] = np.array([w[m][0] for w in f["wm"]])
    if UNITS in metrics:
        u = np.array([f["wm"][j].get(UNITS, (0.0, 0.0))[0] for j in range(n)])
        s["wm_units_or0"] = u
        s["wm_units_x_pok"] = u * s["p_ok"]
    return s


def analyse_weights(tag, res):
    out = {"geometry": {}, "sensitivity": {}, "spread": {}, "rank": {}, "scale": {}, "probes": {}}
    import time as _t
    _t0 = _t.time()
    log = lambda m: print("  ", tag, m, round(_t.time() - _t0, 1), flush=True)  # noqa: E731
    # ---- workshop --------------------------------------------------------------------------------------------------
    ws = {n: load(tag, n) for n in WS_RUNS}
    ws = {n: v for n, v in ws.items() if v is not None}
    labels = {n: ws_labels(n) for n in ws}
    for cond in ("full", "free", "last1", "shuf"):
        B, Zc, Zw, Zb = [], [], [], []
        rank = defaultdict(list)
        spread = defaultdict(lambda: {"w": [], "m": []})
        scale = defaultdict(list)
        for n, d in ws.items():
            if cond not in d["conds"]:
                continue
            for f in d["conds"][cond]:
                lab = labels[n].get(f["exp_id"])
                if lab is None or len(lab["oracle"]) != f["z"].shape[0]:
                    continue
                B.append(f["b"])
                Zc.append(f["z"][f["chosen_index"]])
                z = f["z"].double()
                if z.shape[0] >= 2:
                    dd = torch.cdist(z, z)
                    Zw.append(float(dd.sum() / (z.shape[0] * (z.shape[0] - 1))) / float(z.norm(dim=1).mean()))
                runs = [j for j, r in enumerate(lab["is_run"]) if r]
                sig = signals(f)
                sig["hist_life_cd"] = np.array(lab["hist_life_cd"])
                for k, v in sig.items():
                    rank[k].append((list(v[runs]), [lab["oracle"][j] for j in runs])) if len(runs) >= 2 else None
                    rank[k + "@all"].append((list(v), lab["oracle"]))
                    if len(runs) >= 2:
                        spread[k]["w"].append(float(np.std(v[runs])))
                        spread[k]["m"].append(float(np.mean(v[runs])))
                if len(runs) >= 3 and "wm_units_or0" in sig:
                    pu = sig["wm_units_or0"][runs]
                    ov = np.array([lab["oracle"][j] for j in runs])
                    if np.ptp(pu) > 0 and np.ptp(ov) > 0:
                        pc, oc = pu - pu.mean(), ov - ov.mean()
                        scale["slope_oracle_on_pred"].append(float((pc * oc).sum() / (pc * pc).sum()))
                        scale["pred_range"].append(float(np.ptp(pu)))
                        scale["oracle_range_units"].append(float(np.ptp(ov)))
        if not B:
            continue
        out["geometry"][f"ws:{cond}"] = {"b": geom(torch.stack(B)), "z_chosen": geom(torch.stack(Zc)),
                                         "z_within_decision_rel_distance": float(np.mean(Zw)) if Zw else None}
        keep = ("p_ok", "p_new", "p_refused", "eval_logit", "policy_logit", "wm_units_or0", "wm_units_x_pok",
                "wm:" + UNITS, "hist_life_cd")
        out["rank"][f"ws:{cond}"] = {k: rank_summary(v) for k, v in rank.items()
                                     if k in keep or k.replace("@all", "") in keep}
        out["spread"][f"ws:{cond}"] = {k: {"within_sd": float(np.mean(v["w"])), "between_sd": float(np.std(v["m"]))}
                                       for k, v in spread.items() if k in keep}
        out["scale"][f"ws:{cond}"] = {k: boot_mean(v) for k, v in scale.items()}
    log("ws ranks done")
    # sensitivity of b / z to the history (same record, other condition)
    for n, d in ws.items():
        pass
    sens = defaultdict(list)
    for n, d in list(ws.items()) + [(k, load(tag, k)) for k in ("live_a5", "live_a6s1")]:
        if d is None or "full" not in d["conds"]:
            continue
        fam = "ws" if n.startswith("ws_") else "live"
        for c2 in ("free", "last1", "shuf"):
            if c2 not in d["conds"]:
                continue
            for f1, f2 in zip(d["conds"]["full"], d["conds"][c2]):
                for key in ("b", "z", "r"):
                    a1, a2 = f1[key].double(), f2[key].double()
                    sens[f"{fam}:{key}:full_vs_{c2}"].append(float((a1 - a2).norm() / a1.norm().clamp_min(1e-9)))
    out["sensitivity"] = {k: float(np.mean(v)) for k, v in sens.items()}
    # ---- probes: workshop candidate facts (z, r) and situation facts (b); train world 0, test worlds 1-2 ----------
    for cond in ("full", "free", "last1", "shuf"):
        for fact, src in (("cool_hist", "z"), ("cool_hist", "r"), ("seen_good", "z"), ("seen_good", "r"),
                          ("situ_good_before", "b")):
            tr, te = ([], [], []), ([], [])
            for n, d in ws.items():
                if cond not in d["conds"]:
                    continue
                for f in d["conds"][cond]:
                    lab = labels[n].get(f["exp_id"])
                    if lab is None or len(lab["oracle"]) != f["z"].shape[0]:
                        continue
                    pairs = []
                    if src == "b":
                        pairs = [(f["b"].numpy(), lab[fact])]
                    else:
                        pairs = [(f[src][j].numpy(), lab[fact][j]) for j in range(len(lab["oracle"]))
                                 if lab[fact][j] is not None]
                    for xv, yv in pairs:
                        if lab["world"] == 0:
                            tr[0].append(xv); tr[1].append(yv); tr[2].append(n)
                        else:
                            te[0].append(xv); te[1].append(yv)
            if tr[0] and te[0]:
                out["probes"][f"ws:{fact}:{src}:{cond}"] = probe(np.array(tr[0]), np.array(tr[1], float),
                                                                np.array(tr[2]), np.array(te[0]), np.array(te[1], float))
    log("ws probes done")
    # ---- live: geometry, probes (train one attempt, test the other), spreads, rank agreement -------------------------
    lv = {n: load(tag, n) for n in ("live_a5", "live_a6s1")}
    facts = {n: live_facts(n) for n in lv if lv[n] is not None}
    for cond in ("full", "free", "last1", "shuf"):
        B, Zc = [], []
        spread = defaultdict(lambda: {"w": [], "m": []})
        for n, d in lv.items():
            if d is None or cond not in d["conds"]:
                continue
            for f in d["conds"][cond]:
                B.append(f["b"])
                Zc.append(f["z"][f["chosen_index"]])
                if f["z"].shape[0] >= 2:
                    for k, v in signals(f).items():
                        spread[k]["w"].append(float(np.std(v)))
                        spread[k]["m"].append(float(np.mean(v)))
        if B:
            out["geometry"][f"live:{cond}"] = {"b": geom(torch.stack(B)), "z_chosen": geom(torch.stack(Zc))}
            out["spread"][f"live:{cond}"] = {k: {"within_sd": float(np.mean(v["w"])), "between_sd": float(np.std(v["m"])),
                                                 "n": len(v["w"])} for k, v in spread.items()
                                             if not k.startswith("wm:observed.exec")}
        for fact in ("last_write_refused", "repeat_action", "browser_failed_before", "n_prior_ge10"):
            for src in ("b", "z", "r"):
                vals = []
                for T in ("live_a5", "live_a6s1"):
                    Tr = [n for n in lv if n != T and lv[n] is not None]
                    if lv.get(T) is None or not Tr:
                        continue
                    def xy(n):
                        xs, ys = [], []
                        for f in lv[n]["conds"].get(cond, []):
                            fv = facts[n].get(f["exp_id"])
                            if fv is None:
                                continue
                            v = f[src] if src == "b" else f[src][f["chosen_index"]]
                            xs.append(v.numpy()); ys.append(fv[fact])
                        return np.array(xs), np.array(ys, float)
                    Xt, yt = xy(Tr[0])
                    Xe, ye = xy(T)
                    if len(Xt) == 0 or len(Xe) == 0:
                        continue
                    # one training run: inner groups = objective halves
                    g = np.array([i * 2 // len(yt) for i in range(len(yt))])
                    vals.append(probe(Xt, yt, g, Xe, ye, pca=16))
                out["probes"][f"live:{fact}:{src}:{cond}"] = vals
    return out


def rank_agreement(tags, cond="full"):
    """Within-decision Spearman between two weight sets' candidate rankings by each signal (live and workshop)."""
    out = {}
    for a in tags:
        for b in tags:
            if a >= b:
                continue
            acc = defaultdict(list)
            for n in ("live_a5", "live_a6s1") + WS_RUNS:
                da, db = load(a, n), load(b, n)
                if da is None or db is None or cond not in da["conds"] or cond not in db["conds"]:
                    continue
                fam = "live" if n.startswith("live") else "ws"
                for fa, fb in zip(da["conds"][cond], db["conds"][cond]):
                    sa, sb = signals(fa), signals(fb)
                    for k in ("p_ok", "p_new", "eval_logit", "policy_logit", "wm_units_or0"):
                        if k in sa and k in sb:
                            sp = spearman(sa[k], sb[k])
                            if sp is not None:
                                acc[f"{fam}:{k}"].append(sp)
            out[f"{a}~{b}"] = {k: boot_mean(v) for k, v in acc.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="fresh,cq1o,cq2o,ck64")
    ap.add_argument("--out", default="/workspace/camlive/cam_live/docs/evidence/XA/model_stages.json")
    a = ap.parse_args()
    tags = [t for t in a.weights.split(",") if t]
    torch.set_num_threads(4)
    res = {"weights": {}}
    for t in tags:
        print("analysing", t, flush=True)
        res["weights"][t] = analyse_weights(t, res)
        json.dump(res, open(a.out, "w"), indent=1, default=float)
        w = res["weights"][t]
        g = w["geometry"]
        print("==", t, json.dumps({k: {kk: (round(vv["pairwise_rel_distance"], 3) if isinstance(vv, dict) and vv else vv)
                                         for kk, vv in v.items()} for k, v in g.items()}), flush=True)
        for c in ("full", "shuf", "free"):
            r = w["rank"].get(f"ws:{c}", {})
            print("  rank", c, {k: round(v["pairwise_acc_pooled"], 3) for k, v in r.items()
                                if v["pairwise_acc_pooled"] is not None and "@" not in k})
        print("  sens", {k: round(v, 3) for k, v in w["sensitivity"].items()})
        print("  probes", {k: (round(v["auc"], 3) if isinstance(v, dict) and v and v.get("auc") is not None else
                               [round(x["auc"], 3) for x in v if x and x.get("auc") is not None] if isinstance(v, list) else None)
                           for k, v in w["probes"].items() if k.endswith(":full") or k.endswith(":free")})
    res["rank_agreement"] = rank_agreement(tags)
    json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
