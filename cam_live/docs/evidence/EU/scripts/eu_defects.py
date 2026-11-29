"""EU part A: why CAM's registered ``action.succeeded`` predictions are worse than chance (CPU, no model).

From the extracted records (eu_extract.py) of every store:
 1. decomposition of each decision's registered logits into the decision level (mean over the candidates) and the
    within-decision deviation; their spread and their AUC for the chosen action's outcome;
 2. the fast Bayesian layer replayed with the real code (``nn.fast.FastBeliefState``, prior N(0, I), forgetting
    0.999) on the outcome sequence with ONE shared feature direction (phi collinear across candidates and decisions,
    as the attempt-4 posterior's spectrum shows): correlation of its increments with the recorded level increments
    and its AUC;
 3. the dependence structure that makes a momentum statistic anti-predictive: P(not ok | previous not ok) vs
    P(not ok | previous ok) and the number of the objective's successful writes in the last hour before a refusal;
 4. double counting (D-EU-1): the combination rule of ``Predictor._means`` (head logit + fast shift) with a fast
    posterior fitted WITHOUT the head logit as an offset, on outcomes drawn from the head's own correct
    probability: the combined prediction converges to sigmoid(2 logit p) instead of p.

    python eu_defects.py DS_DIR OUT.json
"""
from __future__ import annotations

import glob
import json
import math
import os
import pickle
import random
import statistics as S
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from eu_heur import auc, is_write  # noqa: E402


def lg(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def fast_replay(ys):
    from cam_live.contracts import OutcomeKind
    from cam_live.nn.fast import FastBeliefState, FastPrior
    fs = FastBeliefState(FastPrior(128), forgetting=0.999)
    phi = torch.zeros(128, dtype=torch.float64)
    phi[-1] = 1.0
    lev = []
    for y in ys:
        lev.append(float(fs.linear(phi, OutcomeKind.BINARY)[0]))
        if y is not None:
            fs.update(phi, float(y), OutcomeKind.BINARY)
    return lev


def store_analysis(d):
    rows = []
    for r in d["rows"]:
        ps = [c["p_exec"] for c in r["candidates"] if c["p_exec"] is not None]
        ch = next((c["p_exec"] for c in r["candidates"] if c["action_id"] == r["chosen"]["action_id"]), None)
        if ch is None or not ps:
            continue
        y = None if r["status"] == "needs_approval" else int(r["status"] == "ok")
        m = S.mean(lg(x) for x in ps)
        rows.append({"level": m, "dev": lg(ch) - m, "full": lg(ch), "y": y, "op": r["chosen"]["operation"],
                     "status": r["status"], "fc": r["failure_class"], "ts": r["ts"]})
    if len(rows) < 8:
        return None
    lab = [x for x in rows if x["y"] is not None]
    out = {"n": len(lab), "base_rate": S.mean(x["y"] for x in lab),
           "mean_p": S.mean(1 / (1 + math.exp(-x["full"])) for x in lab),
           "sd_level": S.pstdev([x["level"] for x in rows]), "sd_within": S.pstdev([x["dev"] for x in rows]),
           "auc_full": auc([(x["full"], x["y"]) for x in lab]), "auc_level": auc([(x["level"], x["y"]) for x in lab]),
           "auc_within": auc([(x["dev"], x["y"]) for x in lab])}
    sim = fast_replay([x["y"] for x in rows])
    dl = [rows[i + 1]["level"] - rows[i]["level"] for i in range(len(rows) - 1)]
    dsim = [sim[i + 1] - sim[i] for i in range(len(sim) - 1)]
    if S.pstdev(dl) > 0 and S.pstdev(dsim) > 0:
        out["corr_level_increments_vs_fast_replay"] = float(torch.corrcoef(torch.tensor([dl, dsim]))[0, 1])
    out["auc_fast_replay"] = auc([(s, x["y"]) for s, x in zip(sim, rows) if x["y"] is not None])
    # dependence structure of the outcomes
    pf = [(a["y"], b["y"]) for a, b in zip(lab, lab[1:])]
    n_ff = sum(1 for a, b in pf if a == 0 and b == 0)
    n_f = sum(1 for a, _ in pf if a == 0)
    n_of = sum(1 for a, b in pf if a == 1 and b == 0)
    n_o = sum(1 for a, _ in pf if a == 1)
    out["p_fail_after_fail"] = n_ff / n_f if n_f else None
    out["p_fail_after_ok"] = n_of / n_o if n_o else None
    w_ok = []
    refusal_writes = []
    for x in lab:
        if x["status"] == "denied" and x["fc"] == "resource_limit":
            refusal_writes.append(sum(1 for t in w_ok if x["ts"] - t < 3600))
        if is_write(x["op"]) and x["y"] == 1:
            w_ok.append(x["ts"])
    if refusal_writes:
        out["rate_limit_refusals"] = len(refusal_writes)
        out["successful_writes_in_last_hour_at_refusal_median"] = S.median(refusal_writes)
    return out


def double_counting(p_true=0.8, n=200, seed=0):
    """Head correct (logit p_true) and constant; outcomes ~ Bernoulli(p_true); fast layer updated as
    ``Predictor.observe_outcomes`` does (no offset); combined as ``Predictor._means`` does."""
    from cam_live.contracts import OutcomeKind
    from cam_live.nn.fast import FastBeliefState, FastPrior
    rng = random.Random(seed)
    head = lg(p_true)
    phi = torch.zeros(128, dtype=torch.float64)
    phi[-1] = 1.0
    out = {}
    for mode in ("no_offset", "offset"):
        fs = FastBeliefState(FastPrior(128), forgetting=0.999)
        ref = fs.clone()
        ref.reset()
        traj = []
        for t in range(n):
            shift = float(fs.linear(phi, OutcomeKind.BINARY)[0] - ref.linear(phi, OutcomeKind.BINARY)[0])
            traj.append(1 / (1 + math.exp(-(head + shift))))
            y = float(rng.random() < p_true)
            if mode == "no_offset":
                fs.update(phi, y, OutcomeKind.BINARY)
            else:
                fs.update(phi, y, OutcomeKind.BINARY, offset=head)
        out[mode] = {"combined_p_after": {k: traj[k - 1] for k in (10, 50, 100, n)}, "true_p": p_true}
    return out


def main(ds_dir, out_path):
    res = {"stores": {}}
    for p in sorted(glob.glob(os.path.join(ds_dir, "*.pkl"))):
        d = pickle.load(open(p, "rb"))
        a = store_analysis(d)
        if a is not None:
            res["stores"][d["name"]] = a
    try:
        res["double_counting"] = double_counting()
    except TypeError as e:          # FastBeliefState.update without the offset argument (code before the fix)
        res["double_counting"] = {"error": str(e)}
    json.dump(res, open(out_path, "w"), indent=1)
    for k, v in res["stores"].items():
        print(k.ljust(26), {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})
    print(json.dumps(res["double_counting"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
