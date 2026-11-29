"""G4-core: CAM's share of the decision in a live run's records (read-only).

For every decision of ``decisions.jsonl`` it reconstructs, from what the record itself holds:

* rule actually applied (backbone_prior / randomized experiment / fallback), CAM's residual weight and share_tv;
* the probability the floored rule gave each candidate and its provenance (backbone / schema_walker / grounded / skill);
* which offered non-backbone candidates were placed in C_t by the trainable policy's ranking (``_offer``: within each
  group the first ``top`` entries after the backbone and skill slots are the policy-ranked ones, the rest uniform
  random draws; reconstructed from ``diagnostics.offer`` and the group sizes);
* the outcome-novelty factor's effect: TV between softmax(prior_raw) and softmax(prior_raw + novelty) (= the rule's
  distribution before the floor while CAM's weight is 0) and whether the argmax changed;
* how a randomised experiment's arms related to the backbone's preference;
* the eps floor's share.

Usage: python -I decision_share.py <run_dir> [--out out.json]
Nothing is written into the run directory.
"""
import argparse
import collections
import json
import math
import os


def softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [v / s for v in e]


def tv(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))


def prov_kind(p):
    parts = (p or "").split("+")
    if "backbone" in parts:
        return "backbone"
    if parts and parts[0] in ("skill", "experience"):
        return "skill"
    if "grounded" in parts:
        return "grounded"
    return "walker"


def offer_roles(dec):
    """Role of each offered candidate: backbone, skill, policy_top, random (best-effort reconstruction of _offer)."""
    cands = dec["candidates"]
    off = (dec.get("diagnostics") or {}).get("offer") or {}
    n = len(cands)
    nb, ns = int(off.get("backbone") or 0), int(off.get("skills") or 0)
    ng = int(off.get("grounded") or 0)
    top_total, rnd_total = int(off.get("policy_ranked") or 0), int(off.get("random") or 0)
    rest = n - nb - ns
    no = rest - ng
    roles = ["backbone"] * nb + ["skill"] * ns
    # try every split of top_total over the two groups consistent with the counts (grounded first, then other)
    best = None
    for tg in range(0, ng + 1):
        to = top_total - tg
        if to < 0 or to > no:
            continue
        rg, ro = ng - tg, no - to
        if rg + ro != rnd_total:
            continue
        # _offer: a truncated group gives round(policy_share * n) top slots; a group fully included is all "top"
        okg = (rg == 0) or (tg == min(ng, int(round(0.5 * ng))))
        oko = (ro == 0) or (to == min(no, int(round(0.5 * no))))
        cand = (tg, rg, to, ro)
        if okg and oko:
            best = cand
            break
        if best is None:
            best = cand
    if best is None:
        return roles + ["unknown"] * rest, False
    tg, rg, to, ro = best
    roles += ["policy_top"] * tg + ["random"] * rg + ["policy_top"] * to + ["random"] * ro
    return roles, len(roles) == n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--out")
    a = ap.parse_args()
    decs = [json.loads(l)["data"]["decision"] for l in open(os.path.join(a.run_dir, "decisions.jsonl"))]
    res = {}
    for l in open(os.path.join(a.run_dir, "events.jsonl")):
        e = json.loads(l)
        if e.get("type") == "action_result":
            d = e.get("data") or {}
            r = d.get("result") or d
            res[d.get("decision_id") or r.get("decision_id") or ""] = r
    rows = []
    agg = collections.Counter()
    w_max, share_max = 0.0, 0.0
    nov_tv, nov_arg, nov_chosen_shift = [], 0, []
    mass = collections.defaultdict(list)
    for i, d in enumerate(decs):
        dg = d.get("diagnostics") or {}
        sel = dg.get("selection") or {}
        pr = sel.get("prior_residual") or {}
        rule = d.get("exploration")
        p = d.get("probabilities") or []
        cands = d["candidates"]
        kinds = [prov_kind(c["action"].get("provenance")) for c in cands]
        roles, ok_roles = offer_roles(d)
        ch = int(d["chosen_index"])
        row = {"i": i, "rule": rule, "chosen_op": d["chosen"]["operation"], "chosen_prov": kinds[ch],
               "chosen_role": roles[ch] if ch < len(roles) else "unknown", "roles_ok": ok_roles,
               "p_chosen": p[ch] if p else None}
        agg["rule:" + str(rule)] += 1
        agg["chosen_prov:" + kinds[ch]] += 1
        agg["chosen_role:" + row["chosen_role"]] += 1
        for k in ("backbone", "walker", "grounded", "skill"):
            mass["prov:" + k].append(sum(pp for pp, kk in zip(p, kinds) if kk == k))
        for k in ("backbone", "policy_top", "random", "skill", "unknown"):
            mass["role:" + k].append(sum(pp for pp, rr in zip(p, roles) if rr == k))
        if pr and "weight" in pr:
            w = float(pr["weight"]["weight"])
            w_max = max(w_max, w)
            share_max = max(share_max, float(pr.get("share_tv") or 0.0))
            row.update(weight=w, n_cal=pr["weight"].get("n"), beta_cam=pr["weight"].get("beta_cam"),
                       beta_cam_lcb=pr["weight"].get("beta_cam_lcb"), share_tv=pr.get("share_tv"))
            lp = pr.get("prior_logp") or []
            nv = pr.get("novelty_logp") or []
            feas = [bool(c.get("feasible", True)) for c in cands]
            if lp and nv and len(lp) == len(nv) == len(cands):
                raw = [x - (y or 0.0) for x, y in zip(lp, nv)]
                idx = [j for j in range(len(lp)) if feas[j]]
                pw = softmax([lp[j] for j in idx])
                po = softmax([raw[j] for j in idx])
                t = tv(pw, po)
                nov_tv.append(t)
                aw = idx[max(range(len(idx)), key=lambda k: pw[k])]
                ao = idx[max(range(len(idx)), key=lambda k: po[k])]
                row.update(novelty_tv=t, novelty_argmax_changed=aw != ao,
                           novelty_min=min(nv), chosen_novelty=nv[ch])
                nov_arg += int(aw != ao)
                if ch in idx:
                    k = idx.index(ch)
                    nov_chosen_shift.append(pw[k] - po[k])
            row["policy_share_tv"] = sel.get("policy_share_tv")
            im = sel.get("imagination") or {}
            row["imagination_share_tv_within_cam"] = im.get("share_tv")
            # CAM's own distribution (thompson_policy score) vs what was used
            co = pr.get("cam_only_probabilities")
            po_ = pr.get("prior_only_probabilities")
            if co and po_:
                row["tv_cam_vs_prior"] = tv(co, po_)
                row["cam_argmax_equals_prior_argmax"] = (max(range(len(co)), key=lambda k: co[k])
                                                         == max(range(len(po_)), key=lambda k: po_[k]))
        if rule == "randomized":
            arms = dg.get("arm_names") or []
            nz = [j for j, x in enumerate(p) if x > 0]
            row["arms"] = nz
            row["arm_kinds"] = [kinds[j] for j in nz]
            # where would the backbone prior have put these arms? (prior is computed for every candidate)
            pl = [c.get("extras", {}).get("prior_logp") for c in cands]
            if all(isinstance(x, (int, float)) for x in pl):
                order = sorted(range(len(pl)), key=lambda j: -pl[j])
                row["arm_prior_ranks"] = [order.index(j) for j in nz]
                row["prior_argmax_in_arms"] = order[0] in nz
                pp = softmax(pl)
                row["prior_prob_of_chosen"] = pp[ch]
        r = res.get(d.get("decision_id"), {})
        row["status"] = r.get("status")
        rows.append(row)
    n = len(rows)
    bp = [r for r in rows if r["rule"] == "backbone_prior"]

    def mean(xs):
        xs = [x for x in xs if x is not None]
        return sum(xs) / len(xs) if xs else None
    summary = {
        "decisions": n, "counts": dict(agg),
        "residual_weight_max": w_max, "residual_share_tv_max": share_max,
        "prior_calibration_n_last": bp[-1].get("n_cal") if bp else None,
        "beta_cam_last": bp[-1].get("beta_cam") if bp else None,
        "beta_cam_lcb_last": bp[-1].get("beta_cam_lcb") if bp else None,
        "mean_mass": {k: mean(v) for k, v in mass.items()},
        "novelty": {"decisions": len(nov_tv), "mean_tv": mean(nov_tv), "max_tv": max(nov_tv) if nov_tv else None,
                    "argmax_changed": nov_arg,
                    "decisions_with_nonzero_factor": sum(1 for r in bp if (r.get("novelty_min") or 0) < 0),
                    "mean_shift_of_chosen_probability": mean(nov_chosen_shift)},
        "policy_share_tv_within_cam_mean": mean([r.get("policy_share_tv") for r in bp]),
        "imagination_share_tv_within_cam_mean": mean([r.get("imagination_share_tv_within_cam") for r in bp]),
        "tv_cam_vs_prior_mean": mean([r.get("tv_cam_vs_prior") for r in bp]),
        "cam_argmax_equals_prior_argmax": sum(1 for r in bp if r.get("cam_argmax_equals_prior_argmax")),
        "roles_reconstructed": sum(1 for r in rows if r["roles_ok"]),
        "experiments": [{k: r.get(k) for k in ("i", "chosen_op", "chosen_prov", "arms", "arm_kinds", "arm_prior_ranks",
                                               "prior_argmax_in_arms", "prior_prob_of_chosen", "status")}
                        for r in rows if r["rule"] == "randomized"],
    }
    out = {"run_dir": a.run_dir, "summary": summary, "rows": rows}
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
