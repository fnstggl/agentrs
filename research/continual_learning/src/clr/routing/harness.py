"""Evaluator-side routing harness and §16 metrics (RES-F). The learner only ever sees public events and query
inputs; every regime label used here comes from the episode's evaluator-only `private` fields.

`run_routing(ep, learner)` streams the public training events PREQUENTIALLY (predict each event, then observe it),
records per-sample routes (persistent module uids), squared errors and P(new), and at evaluation points queries every
capability's sealed split in one shuffled MIXED-CONTEXT batch plus a SINGLE-EXAMPLE subset. `routing_metrics` turns
that into the §16 metrics:

  routing accuracy        mapped(route) == true regime; uid -> regime by majority over the samples the learner
                          committed to that uid (stream truth); per channel for the compositional router;
  old-to-new drift        fraction of an old capability's sealed queries whose mapped route changed between the first
                          evaluation after it was learned and the final one (+ prediction drift);
  unknown-context         novelty detection on the first events of a never-seen regime (UNKNOWN or a newly created
                          module), and AUROC of P(new) on held-out-regime queries (E-B5 novelty variant);
  false novelty           UNKNOWN / new modules on recurrences and in steady state; module count vs true regimes;
  incorrect reuse         samples of a first appearance routed to a module that serves another regime; mixed modules;
  recovery after switch   samples until 4 consecutive correct routes; prequential MSE after switches (first
                          appearance vs recurrence: savings);
  indistinguishable       sealed score vs the Bayes predictor of the public observation (private["bayes"]);
  batch invariance        single-example vs mixed-batch predictions (max abs difference, bitwise fraction).
"""
from __future__ import annotations

import numpy as np

from ..core import score

UNKNOWN = -1


def sample_regimes(ep) -> np.ndarray:
    """Per training sample regime index (evaluator-only)."""
    if ep.family == "E-B5":
        return np.asarray(ep.private["train_regimes"], int)
    if ep.family in ("E-B6",):
        letters = sorted(set(ep.private["schedule"]))
        out = []
        for e_i, e in enumerate(ep.train_events):
            for p, (a, b) in enumerate(ep.private["phase_ranges"]):
                if a <= e_i < b:
                    out += [letters.index(ep.private["schedule"][p])] * len(e["x"])
                    break
        return np.array(out, int)
    if "train_regimes" in ep.private:
        return np.asarray(ep.private["train_regimes"], int)
    raise ValueError(ep.family)


def channel_truth(ep, reg: np.ndarray) -> np.ndarray:
    """(n, k) mechanism identity per output channel (E-B6 sparse: unchanged channels keep the first regime's id)."""
    k = ep.out_dim
    if ep.family == "E-B6" and ep.config.get("shift") == "sparse":
        letters = sorted(set(ep.private["schedule"]))
        ch = ep.private["changed_channels"]
        T = np.zeros((len(reg), k), int)
        for i, L in enumerate(letters):
            for j in range(k):
                T[reg == i, j] = i if j in ch[L] else 0
        return T
    return np.repeat(reg[:, None], k, 1)


def cap_regime(ep, c) -> int:
    r = c.private.get("regime")
    if isinstance(r, str):
        return sorted(set(ep.private["schedule"])).index(r)
    return int(r)


def run_routing(ep, learner, oracle: bool = False, n_single: int = 16, eval_points=None, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    reg = sample_regimes(ep)
    pts = sorted(set(eval_points if eval_points is not None else ep.eval_points) | {len(ep.train_events) - 1})
    caps = [c for c in ep.capabilities if "sealed" in c.splits]
    Xs = [c.splits["sealed"][0] for c in caps]
    nq = [len(x) for x in Xs]
    Xall = np.concatenate(Xs)
    owner = np.concatenate([np.full(n, i) for i, n in enumerate(nq)])
    perm = rng.permutation(len(Xall))
    single_idx = np.concatenate([np.flatnonzero(owner == i)[:n_single] for i in range(len(caps))])
    qreg = np.array([cap_regime(ep, caps[i]) for i in owner])
    rec = {"stream_route": [], "stream_sq": [], "stream_pnew": [], "evals": []}
    pos = 0
    has_pnew = hasattr(learner, "p_new") and not oracle
    for ei, e in enumerate(ep.train_events):
        x, y = e["x"], np.asarray(e["y"], np.float64).reshape(len(e["x"]), -1)
        r_e = reg[pos:pos + len(x)]
        if oracle:
            pred = learner.predict_oracle(x, r_e)
            route = r_e.copy()
            pn_e = np.zeros(len(x))
        else:
            pred, route, pn_e = learner.query(x)
        rec["stream_sq"].append(((pred - y) ** 2).mean(1))
        rec["stream_route"].append(np.asarray(route))
        rec["stream_pnew"].append(pn_e)
        if oracle:
            learner.observe_oracle(x, y, r_e)
        else:
            learner.observe(x, y)
        pos += len(x)
        if ei in pts:
            if oracle:
                Pm = np.zeros((len(Xall), ep.out_dim))
                Pm[perm] = learner.predict_oracle(Xall[perm], qreg[perm])
                Rm = np.repeat(qreg[:, None], 1, 1)[:, 0]
                Ps = np.concatenate([learner.predict_oracle(Xall[i:i + 1], qreg[i:i + 1]) for i in single_idx]) \
                    if ei == pts[-1] else None
                pn = np.zeros(len(Xall))
            else:
                Pm = np.zeros((len(Xall), ep.out_dim))
                pp, Rp, pnp = learner.query(Xall[perm])
                Pm[perm] = pp
                Rp = np.asarray(Rp)
                Rm = np.zeros_like(Rp)
                Rm[perm] = Rp
                pn = np.zeros(len(Xall))
                pn[perm] = pnp
                final = ei == pts[-1]
                Ps = np.concatenate([learner.predict(Xall[i:i + 1]) for i in single_idx]) if final else None
            sc = [score("regression", Pm[owner == i], caps[i].splits["sealed"][1]) for i in range(len(caps))]
            rec["evals"].append({"event": ei, "scores": sc, "route": Rm, "pred": Pm, "single_pred": Ps,
                                 "pnew": pn})
    rec["stream_sq"] = np.concatenate(rec["stream_sq"])
    rec["stream_route"] = np.concatenate(rec["stream_route"])
    rec["stream_pnew"] = np.concatenate(rec["stream_pnew"])
    rec["owner"], rec["qreg"], rec["single_idx"] = owner, qreg, single_idx
    rec["reg"] = reg
    rec["caps"] = [c.capability_id for c in caps]
    rec["learned_at"] = [c.learned_at for c in caps]
    if not oracle and getattr(learner, "engines", None):
        rec["commit_logs"] = [np.array(e.commit_log, int).reshape(-1, 2) for e in learner.engines]
        rec["n_modules"] = learner.n_modules()
        rec["events"] = [dict(e.events) for e in learner.engines]
        e0 = learner.engines[0]
        if e0.probes:                                         # protected router: are protected decisions kept?
            dec = e0.probe_decisions()
            want = [e0.root[p["module"]] for p in e0.probes]
            rec["protected_probe_kept"] = float(np.mean([a == b for a, b in zip(dec, want)]))
            rec["n_protected_probes"] = len(dec)
    else:
        rec["commit_logs"] = None
        rec["n_modules"] = learner.n_modules() if hasattr(learner, "n_modules") else None
        rec["events"] = None
    return rec


def _uid_map(commit_log: np.ndarray, truth: np.ndarray) -> dict:
    """uid -> majority truth over the samples committed to it."""
    m = {}
    if commit_log is None or not len(commit_log):
        return m
    for u in np.unique(commit_log[:, 1]):
        idx = commit_log[commit_log[:, 1] == u, 0]
        idx = idx[(idx >= 0) & (idx < len(truth))]
        if len(idx):
            m[int(u)] = int(np.bincount(truth[idx]).argmax())
    return m


def _mapped(routes: np.ndarray, umap: dict) -> np.ndarray:
    return np.array([umap.get(int(u), -2) if u != UNKNOWN else UNKNOWN for u in routes])


def _auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    if not len(pos) or not len(neg):
        return float("nan")
    s = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(s, kind="mergesort"), kind="mergesort") + 1.0
    # average ranks for ties
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    r = (sums / cnt)[inv]
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def routing_metrics(rec: dict, ep, router: str, novelty_window: int = 64, recover_run: int = 4) -> dict:
    reg = rec["reg"]
    n = len(reg)
    k = ep.out_dim
    T = channel_truth(ep, reg)
    out: dict = {"router": router, "n_regimes_true": int(len(np.unique(reg)))}
    sr = rec["stream_route"]
    oracle = router == "oracle"
    comp = sr.ndim == 2
    # ---- uid maps
    if oracle:
        maps = None
        mapped = np.repeat(reg[:, None], k if comp else 1, 1)[:, 0] if not comp else np.repeat(reg[:, None], k, 1)
    elif rec["commit_logs"] is not None:
        if comp:
            maps = [_uid_map(cl, T[:, j]) for j, cl in enumerate(rec["commit_logs"])]
            mapped = np.stack([_mapped(sr[:, j], maps[j]) for j in range(k)], 1)
        else:
            maps = [_uid_map(rec["commit_logs"][0], reg)]
            mapped = _mapped(sr, maps[0])
    else:                                   # global / fixed: uids are cells, map by routed stream majority
        maps = [{}]
        for u in np.unique(sr):
            maps[0][int(u)] = int(np.bincount(reg[sr == u]).argmax())
        mapped = _mapped(sr, maps[0])
    truth = T if comp else reg
    corr = (mapped == truth)
    out["routing_acc_stream"] = float(corr.mean())
    out["unknown_frac_stream"] = float((mapped == UNKNOWN).mean())
    # ---- modules
    out["n_modules"] = rec.get("n_modules")
    out["protected_probe_kept"] = rec.get("protected_probe_kept")
    out["n_protected_probes"] = rec.get("n_protected_probes")
    out["events"] = rec.get("events")
    if rec["commit_logs"] is not None and not oracle:
        mixed = 0
        for cl, tr in zip(rec["commit_logs"], (T.T if comp else [reg])):
            for u in np.unique(cl[:, 1]) if len(cl) else []:
                idx = cl[cl[:, 1] == u, 0]
                idx = idx[(idx >= 0) & (idx < n)]
                if len(idx) >= 20:
                    f = np.bincount(tr[idx]) / len(idx)
                    mixed += int((f >= 0.2).sum() >= 2)
        out["mixed_modules"] = mixed
        if not comp and maps:                                   # how clean are the modules' training assignments?
            cl = rec["commit_logs"][0]
            ok = (cl[:, 0] >= 0) & (cl[:, 0] < n)
            out["commit_purity"] = float(np.mean([maps[0].get(int(u), -2) == reg[i] for i, u in cl[ok]])) \
                if ok.any() else None
        out["n_uids_used"] = int(sum(len(np.unique(cl[:, 1])) if len(cl) else 0 for cl in rec["commit_logs"]))
    # ---- switches: recovery, novelty, reuse
    sw = np.flatnonzero(np.diff(reg) != 0) + 1
    seen_before = []
    lat, lat_first, lat_rec, nov_first, nov_rec, reuse_wrong, mse_first, mse_rec = [], [], [], [], [], [], [], []
    first_seen = {int(reg[0]): 0}
    starts = [0] + list(sw)
    ends = list(sw) + [n]
    sq = rec["stream_sq"]
    uid_seen_before = set()
    sr1 = sr if not comp else sr[:, 0]
    mp1 = mapped if not comp else mapped.all(1) * 0 + mapped[:, 0]
    for s, e in zip(starts, ends):
        r = int(reg[s])
        first = r not in first_seen or first_seen[r] == s
        first_seen.setdefault(r, s)
        seg_corr = corr[s:e] if not comp else corr[s:e].all(1)
        run = 0
        L = e - s
        for i in range(L):
            run = run + 1 if seg_corr[i] else 0
            if run >= recover_run:
                L = i - recover_run + 1
                break
        lat.append(L)
        (lat_first if first else lat_rec).append(L)
        w = slice(s, min(e, s + novelty_window))
        new_uid = np.array([u not in uid_seen_before and u != UNKNOWN for u in sr1[w]])
        unk = (sr1[w] == UNKNOWN)
        nov = float((new_uid | unk).mean()) if len(new_uid) else 0.0
        if s > 0:
            (nov_first if first else nov_rec).append(nov)
            if first:
                wrong = (mp1[w] != r) & (mp1[w] >= 0) & ~new_uid
                reuse_wrong.append(float(wrong.mean()))
            (mse_first if first else mse_rec).append(float(sq[s:min(e, s + novelty_window)].mean()))
        uid_seen_before |= set(int(u) for u in np.unique(sr1[s:e]) if u != UNKNOWN)
    out["recovery_latency_mean"] = float(np.mean(lat)) if lat else None
    out["recovery_latency_first"] = float(np.mean(lat_first)) if lat_first else None
    out["recovery_latency_recurrence"] = float(np.mean(lat_rec)) if lat_rec else None
    out["novelty_detect_first"] = float(np.mean(nov_first)) if nov_first else None
    out["false_novelty_recurrence"] = float(np.mean(nov_rec)) if nov_rec else None
    out["incorrect_reuse_first"] = float(np.mean(reuse_wrong)) if reuse_wrong else None
    out["preq_mse_after_first"] = float(np.mean(mse_first)) if mse_first else None
    out["preq_mse_after_recurrence"] = float(np.mean(mse_rec)) if mse_rec else None
    if mse_first and mse_rec:
        out["savings"] = 1.0 - out["preq_mse_after_recurrence"] / max(out["preq_mse_after_first"], 1e-12)
    out["n_switches"] = int(len(sw))
    out["preq_mse"] = float(sq.mean())
    # steady state false novelty: samples >= novelty_window into a segment
    ss = np.zeros(n, bool)
    for s, e in zip(starts, ends):
        ss[s + novelty_window:e] = True
    out["false_unknown_steady"] = float((sr1[ss] == UNKNOWN).mean()) if ss.any() else None
    # ---- queries (E-B5: independent; E-B6: current)
    ev = rec["evals"]
    fin = ev[-1]
    out["final_scores"] = {cid: float(s) for cid, s in zip(rec["caps"], fin["scores"])}
    out["final_score_mean"] = float(np.mean(fin["scores"]))
    caps = ep.capabilities
    bay = [c.private.get("bayes", {}).get("sealed") for c in caps if "sealed" in c.splits]
    if all(b is not None for b in bay):
        out["bayes_scores"] = [float(score("regression", b, c.splits["sealed"][1]))
                               for b, c in zip(bay, [c for c in caps if "sealed" in c.splits])]
        out["bayes_score_mean"] = float(np.mean(out["bayes_scores"]))
    orc = [c.private.get("oracle", {}).get("sealed") for c in caps if "sealed" in c.splits]
    out["oracle_function_score_mean"] = float(np.mean([score("regression", o, c.splits["sealed"][1])
                                                       for o, c in zip(orc, [c for c in caps if "sealed" in c.splits])]))
    if ep.family == "E-B6":                                   # §11 F: current vs recurring-old-regime cells
        cur, recur, other = [], [], []
        caps6 = [c for c in caps if "sealed" in c.splits]
        for e_ in ev:
            t = e_["event"]
            act = next((p for p, (a, b) in enumerate(ep.private["phase_ranges"]) if a <= t < b), None)
            if act is None:
                continue
            L_act = ep.private["schedule"][act]
            for i, c in enumerate(caps6):
                ph = int(c.capability_id.split("_")[1])
                if ph == act:
                    cur.append(e_["scores"][i])
                elif ph < act and c.private["regime"] == L_act:
                    recur.append(e_["scores"][i])
                elif ph < act:
                    other.append(e_["scores"][i])
        out["current_regime_score"] = float(np.mean(cur)) if cur else None
        out["recurring_old_regime_score"] = float(np.mean(recur)) if recur else None
        out["other_old_regime_score"] = float(np.mean(other)) if other else None
    owner, qreg = rec["owner"], rec["qreg"]
    if not oracle and maps is not None and not comp:
        qm = _mapped(fin["route"], maps[0])
        out["routing_acc_query_final"] = float((qm == qreg).mean())
        out["unknown_frac_query_final"] = float((qm == UNKNOWN).mean())
        # drift: first eval after learned vs final
        drift, pdrift = [], []
        for i, la in enumerate(rec["learned_at"]):
            if la is None:
                continue
            first = next((e for e in ev if e["event"] >= la), None)
            if first is None or first is fin:
                continue
            m = owner == i
            q0 = _mapped(first["route"][m], maps[0])
            q1 = _mapped(fin["route"][m], maps[0])
            drift.append(float((q0 != q1).mean()))
            pdrift.append(float(np.abs(first["pred"][m] - fin["pred"][m]).max()))
        out["old_to_new_route_drift"] = float(np.mean(drift)) if drift else None
        out["old_to_new_pred_drift_max"] = float(np.max(pdrift)) if pdrift else None
    elif comp and maps is not None:
        R = fin["route"]
        Tq = np.zeros((len(qreg), k), int)
        if ep.family == "E-B6" and ep.config.get("shift") == "sparse":
            letters = sorted(set(ep.private["schedule"]))
            for j in range(k):
                for i_r, L in enumerate(letters):
                    Tq[qreg == i_r, j] = i_r if j in ep.private["changed_channels"][L] else 0
        else:
            Tq = np.repeat(qreg[:, None], k, 1)
        qm = np.stack([_mapped(R[:, j], maps[j]) for j in range(k)], 1)
        out["routing_acc_query_final"] = float((qm == Tq).mean())
    # batch invariance
    si = rec["single_idx"]
    d = np.abs(fin["single_pred"] - fin["pred"][si])
    out["single_vs_mixed_max_abs"] = float(d.max())
    out["single_vs_mixed_bitwise_frac"] = float((fin["single_pred"] == fin["pred"][si]).all(1).mean())
    return out


def novelty_auroc(learner, ep_known_queries: np.ndarray, ep_novel_queries: np.ndarray) -> dict:
    """P(new) on queries of a never-trained regime vs queries of trained regimes; UNKNOWN routes as detections."""
    if not hasattr(learner, "p_new"):
        return {}
    pk, pn = learner.p_new(ep_known_queries), learner.p_new(ep_novel_queries)
    out = {"auroc_pnew": _auroc(pn, pk), "pnew_known_mean": float(pk.mean()), "pnew_novel_mean": float(pn.mean())}
    rk, rn = np.asarray(learner.route(ep_known_queries)), np.asarray(learner.route(ep_novel_queries))
    if rk.ndim == 1:
        out["unknown_rate_novel"] = float((rn == UNKNOWN).mean())
        out["unknown_rate_known"] = float((rk == UNKNOWN).mean())
    return out
