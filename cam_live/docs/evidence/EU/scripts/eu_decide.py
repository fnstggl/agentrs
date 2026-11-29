"""EU part C (offline, attempt 4's recorded decisions): what the existing evidence gate would have done with the
consequence head's predictions. The head is trained on the two other live stores only (eu_rotate.py's recipe,
seed 0, fixed epochs); for every candidate of every recorded backbone_prior decision of attempt 4 it predicts p(ok)
and p(new). The CB2 execution residual (``predict.policy.PriorResidualCalibration`` with feature z_exec, the code's
own gate, unchanged) is fitted prequentially on the observed execution outcome of each chosen action, exactly as the
agent feeds it (``agent.py:record_result``); its weight is read BEFORE each decision. The rule's probabilities with
that weight are compared with the recorded prior-only probabilities:

  * how often / how much the learned prediction changes the decision (argmax, total variation);
  * refused retries: in decisions whose chosen write was refused by the account's rate limit, every write candidate
    would have been refused too (one limit per account); the probability mass on writes there, recorded vs with the
    residual, is the expected number of refused retries.

    python eu_decide.py --epochs 14 --out OUT.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from eu_common import build, open_store  # noqa: E402
from eu_heur import is_write  # noqa: E402
from eu_probe import collate, precompute  # noqa: E402
from eu_replay import executed, novelty_targets, store_path  # noqa: E402
from eu_rotate import arm_cfg, train  # noqa: E402


@torch.no_grad()
def candidate_predictions(model, head, store, recs, ds_rows):
    """{decision_id: (p_ok [N], p_new [N])} for every candidate of every record."""
    out = {}
    for r in recs:
        ctx = store.items(r.context_item_refs)
        tok = model.tokenize([ctx])
        co = model.core_forward(tok, None)
        acts = [c.action for c in r.decision.candidates]
        e_a, _ = model.encode_actions([acts])
        e_g = model.encode_goals([r.goal_text])
        z = model.decision_latent(co.b, e_a, e_g)
        now = torch.tensor([float(r.decision.ts)], dtype=torch.float64)
        r_a = head.read(model, tok, co.h, [acts], e_a, now)
        o = head(head.first_input(z, e_a), r_a)
        out[r.decision.decision_id] = (o.p_ok()[0].cpu(), o.p_new()[0].cpu())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--test", default="live_223555Z")
    ap.add_argument("--cache", default="/workspace/camlive/runs/cam_live/eu/emb_cache.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--recorded", action="store_true", help="control: CAM's recorded action.succeeded predictions")
    a = ap.parse_args()
    from cam_live.config import CamLiveConfig
    from cam_live.predict.policy import PriorResidualCalibration
    cfg = __import__("eu_common").load_cfg()
    cfg.device = "cuda"
    model = build(cfg, a.cache, "cuda")
    model.keep_content = True
    model.eval()
    live = ("live_104208Z", "live_144554Z", "live_223555Z")
    tr_rows = []
    for n in live:
        if n == a.test:
            continue
        st = open_store(store_path(n))
        rs = executed(sorted(st.all(), key=lambda r: (r.decision.ts, r.exp_id)))
        rows = precompute(model, st, rs)
        nov = novelty_targets(rs)
        for x in rows:
            x["new"] = nov[x["exp_id"]]
        tr_rows += rows
    ccfg, cut = arm_cfg("ro_kd_lin", {})
    head, _ = train(tr_rows, ccfg, cut, a.epochs, 2e-4, 0.1, 0, model.d_model)
    head.eval()
    st = open_store(store_path(a.test))
    allrecs = sorted(st.all(), key=lambda r: (r.decision.ts, r.exp_id))
    recs = [r for r in allrecs if r.result is not None]
    preds = candidate_predictions(model, head, st, recs, None)
    cal = PriorResidualCalibration(feature="z_exec_chosen")
    rows = []
    for r in recs:
        d = r.decision
        if d.exploration != "backbone_prior":
            continue
        cands = d.candidates
        feas = torch.tensor([bool(c.feasible) for c in cands])
        if not bool(feas.any()):
            feas = torch.ones(len(cands), dtype=torch.bool)
        vals = [(c.extras or {}).get("prior_logp") for c in cands]
        known = [float(v) for v, f in zip(vals, feas.tolist()) if f and isinstance(v, (int, float))]
        if not known:
            continue
        lo = min(known)
        l = torch.tensor([float(v) if isinstance(v, (int, float)) else lo for v in vals], dtype=torch.float64)
        p_ok, p_new = preds[d.decision_id]
        if a.recorded:
            rec_p = [next((p.dist.mean for p in c.predictions if p.query.metric == "action.succeeded"), 0.5)
                     for c in cands]
            p_ok = torch.tensor(rec_p, dtype=torch.float64)
        e = torch.logit(p_ok.double().clamp(1e-4, 1 - 1e-4))

        def std(x):
            xm = x[feas]
            mu, sd = xm.mean(), xm.std(unbiased=False)
            return (x - mu) / (sd if sd > 1e-9 else 1.0), float(sd)
        z_bb, sd_l = std(l)
        z_ex, _ = std(e)
        w = cal.residual_weight()
        neg = torch.full_like(l, float("-inf"))
        p0 = torch.softmax(torch.where(feas, l, neg), 0)
        p1 = torch.softmax(torch.where(feas, l + w["weight"] * sd_l * z_ex, neg), 0)
        ci = next(i for i, c in enumerate(cands) if c.action.action_id == d.chosen.action_id)
        ok = str(r.result.status) == "ok"
        writes = torch.tensor([is_write(c.action.operation) for c in cands])
        rate_limited = str(r.result.status) == "denied" and str(r.result.failure_class) == "resource_limit"
        rows.append({"decision_id": d.decision_id, "weight": w["weight"], "beta_exec": w["beta_cam"],
                     "beta_exec_sd": w["beta_cam_sd"], "n_obs": w["n"], "tv": float(0.5 * (p1 - p0).abs().sum()),
                     "argmax_changed": int(p1.argmax()) != int(p0.argmax()), "chosen_ok": ok,
                     "chosen_write": bool(writes[ci]), "rate_limited": rate_limited,
                     "write_mass_prior": float(p0[writes].sum()), "write_mass_residual": float(p1[writes].sum()),
                     "p_ok_chosen": float(p_ok[ci]), "status": str(r.result.status)})
        if str(r.result.status) != "needs_approval":
            cal.observe(d.decision_id, float(z_bb[ci].clamp(-4, 4)), float(z_ex[ci].clamp(-4, 4)), 1.0 if ok else 0.0)
    rl = [x for x in rows if x["rate_limited"]]
    summ = {"n_decisions": len(rows), "epochs": a.epochs,
            "weight_final": rows[-1]["weight"] if rows else None,
            "decisions_with_weight": sum(1 for x in rows if x["weight"] > 0),
            "first_decision_with_weight": next((i for i, x in enumerate(rows) if x["weight"] > 0), None),
            "argmax_changed": sum(1 for x in rows if x["argmax_changed"]),
            "mean_tv": sum(x["tv"] for x in rows) / max(1, len(rows)),
            "rate_limited_decisions": len(rl),
            "expected_refused_writes_prior": sum(x["write_mass_prior"] for x in rl),
            "expected_refused_writes_residual": sum(x["write_mass_residual"] for x in rl),
            "auc_p_ok_chosen": None}
    from eu_common import auc
    summ["auc_p_ok_chosen"] = auc([(x["p_ok_chosen"], int(x["chosen_ok"])) for x in rows if x["status"] != "needs_approval"])
    json.dump({"summary": summ, "rows": rows}, open(a.out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
