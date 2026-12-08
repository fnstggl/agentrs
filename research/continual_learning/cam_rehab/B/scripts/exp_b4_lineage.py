#!/usr/bin/env python3
"""CAM-REHAB-B4: lineage retention baselines (Stage E).

Part 1 (replay): the live promotion attempts published in audit/CAM_LIVE_AUDIT.md §9 through (i) a faithful replica of
CAM Live's per-run gate and (ii) the lineage gate (fixed tolerance 0.1 = CAM's; noise-aware Wilson rule, n = 24).
Part 2 (synthetic lineage on the research copy): R warm-started runs, run r learns family r mod 4 with CAM's schedule;
two promotion attempts per run (mid, end). Capabilities per learned family on evaluator panels: head (-KL of the world
head), routing (argmax of the world head = true best candidate, proportion), policy (CAM's decision agreement of the
policy head with the reference frozen at the family's end), encoder (held-out R^2 of a ridge probe of the true
success logits from z). Ground truth "degraded" = a learned family's head KL or routing accuracy on a LARGE panel
(128 decisions) worse than its best over earlier attempts by > 0.02 nats / > 0.1. Conditions: cam (normal learning),
frozen (no parameter writes: negative control, false blocks), destructive (world head + trunk re-initialised at the
start of run 3: positive control).
"""
from __future__ import annotations

import argparse
import copy
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from rehab_b.camsim import CamConfig, CamLearner, RehabWorld, WorldConfig, gather_chosen, panel_batch, to_batch  # noqa: E402
from rehab_b.lineage import Capability, CamRunGate, LineageGate, LineageRegistry, replay_audit  # noqa: E402
from rehab_b.runutil import RESULTS, run_cell, write_json  # noqa: E402
from rehab_b.sim import Sim  # noqa: E402

EXP = "CAM-REHAB-B4"


@torch.no_grad()
def family_caps(L, panel, fam, ref_choice=None):
    m = L.model
    was = m.training
    m.eval()
    idx = np.where(panel["fam"] == fam)[0]
    enc = m.encode(panel_batch(panel, idx))
    p_hat = torch.sigmoid(m.world_logits(enc["z"])).double().numpy().clip(1e-6, 1 - 1e-6)
    pol = m.policy_logits(enc["z"]).argmax(-1).numpy()
    z = enc["z"].double().numpy()
    m.train(was)
    pt = panel["p_true"][idx].clip(1e-9, 1 - 1e-9)
    kl = float((pt * np.log(pt / p_hat) + (1 - pt) * np.log((1 - pt) / (1 - p_hat))).mean())
    route_vec = (p_hat.argmax(1) == pt.argmax(1)).astype(int)
    logit_true = np.log(pt / (1 - pt))
    n = len(idx)
    X = z.reshape(n * z.shape[1], -1)
    Y = logit_true.reshape(-1)
    tr = np.arange(n * z.shape[1]) < (n // 2) * z.shape[1]
    Xa = np.hstack([X, np.ones((len(X), 1))])
    lam = 1.0
    w = np.linalg.solve(Xa[tr].T @ Xa[tr] + lam * np.eye(Xa.shape[1]), Xa[tr].T @ Y[tr])
    res = Y[~tr] - Xa[~tr] @ w
    r2_vec = 1 - res ** 2 / max(Y[~tr].var(), 1e-12)           # mean of r2_vec = held-out R^2
    kl_dec = (pt * np.log(pt / p_hat) + (1 - pt) * np.log((1 - pt) / (1 - p_hat))).mean(1)
    out = {"head": {"value": -kl, "vec": (-kl_dec).tolist()},
           "routing": {"value": float(route_vec.mean()), "vec": route_vec.tolist()},
           "encoder": {"value": float(r2_vec.mean()), "vec": r2_vec.tolist()}}
    if ref_choice is not None:
        agr = (pol == ref_choice).astype(int)
        out["policy"] = {"value": float(agr.mean()), "vec": agr.tolist()}
    return out, pol


def lineage(seed: int, runs: int, block: int, condition: str):
    wc, cc = WorldConfig(), CamConfig()
    if condition == "frozen":
        cc.lr_experiential = cc.lr_heads = 0.0
        cc.meta_lr = 0.0
        cc.refresh_lr = 0.0
    if condition == "aggressive":                               # amendment 1: 10x learning rates (real interference)
        cc.lr_experiential, cc.lr_heads, cc.meta_lr = 1e-3, 3e-3, 0.05
    W = RehabWorld(wc, seed)
    gate_panel = W.panel(seed, 24, range(4))                    # n = 24 per family, as the live retention sets
    big_panel = W.panel(seed + 500, 128, range(4))              # ground truth for "degraded"
    L = CamLearner(wc, cc, seed=seed)
    reg = {m: LineageRegistry() for m in ("fixed", "noise_aware")}
    lgate = {m: LineageGate(reg[m], m) for m in reg}
    cam = CamRunGate()
    learned, ref_choice, truth_best = [], {}, {}
    rows = []
    for r in range(runs):
        fam = r % 4
        if r > 0:                                                # warm start (CAM semantics)
            ck = L.checkpoint()
            L2 = CamLearner(wc, cc, seed=seed + 1000 * r)
            L2.warm_start(ck, reset_fast=True)
            L = L2
        if condition == "destructive" and r == 3:
            fresh = CamLearner(wc, cc, seed=seed + 77)
            with torch.no_grad():
                L.model.world.load_state_dict(fresh.model.world.state_dict())
                L.model.base.trunk.load_state_dict(fresh.model.base.trunk.state_dict())
        cam.new_run(f"run{r}")
        S = Sim(L, W, seed * 100 + r, mode="raw")
        for attempt in ("mid", "end"):
            for _ in range(block // 2):
                S.decision(fam)
            if attempt == "end" and fam not in ref_choice:      # freeze the family's retention reference
                _, pol = family_caps(L, gate_panel, fam)
                ref_choice[fam] = pol
                if fam not in learned:
                    learned.append(fam)
                    for m in reg:
                        for comp, kind, tol in (("head", "continuous", 0.02), ("routing", "proportion", 0.1),
                                                ("policy", "proportion", 0.1), ("encoder", "continuous", 0.05)):
                            reg[m].register(Capability(f"{comp}/{fam}", comp, str(fam), comp, True, kind, 24, tol))
            caps = {}
            for f in learned:
                c, _ = family_caps(L, gate_panel, f, ref_choice.get(f))
                for k, v in c.items():
                    caps[f"{k}/{f}"] = v
            # ground truth on the large panel
            degraded, gt = False, {}
            for f in learned:
                c, _ = family_caps(L, big_panel, f)
                gt[f] = {"head": c["head"]["value"], "routing": c["routing"]["value"]}
                if f in truth_best:
                    if gt[f]["head"] < truth_best[f]["head"] - 0.02 or gt[f]["routing"] < truth_best[f]["routing"] - 0.1:
                        degraded = True
            for f, v in gt.items():
                tb = truth_best.setdefault(f, dict(v))
                tb["head"], tb["routing"] = max(tb["head"], v["head"]), max(tb["routing"], v["routing"])
            # CAM's own metrics: retention = policy agreement on frozen sets; validation = -world NLL on the run's
            # validation records
            val_ids = [j for j in range(len(L.store)) if L.store[j]["validation"] and L.store[j].get("matured")]
            if val_ids:
                with torch.no_grad():
                    b = to_batch([L.store[j] for j in val_ids])
                    lg = gather_chosen(L.model.world_logits(L.model.encode(b)["z"]), b["chosen"])
                    val = {"neg_world_nll": -float(F.binary_cross_entropy_with_logits(lg, b["y_out"]))}
            else:
                val = {}
            ret = {k: v["value"] for k, v in caps.items() if k.startswith("policy/")}
            d_cam = cam.decide(ret, val) if ret else None
            row = {"run": r, "family": fam, "attempt": attempt, "degraded_truth": degraded, "truth": gt,
                   "caps": {k: (v["value"] if isinstance(v, dict) else v) for k, v in caps.items()},
                   "cam_promoted": None if d_cam is None else d_cam.promoted,
                   "cam_reasons": None if d_cam is None else d_cam.reasons}
            for m in reg:
                d = lgate[m].decide(caps)
                reg[m].record(f"run{r}", attempt, caps, d.promoted)
                row[f"lineage_{m}"] = d.promoted
                row[f"lineage_{m}_reasons"] = d.reasons[:6]
            rows.append(row)
    return {"rows": rows, "condition": condition, "seed": seed, "runs": runs, "block": block}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--block", type=int, default=48)
    ap.add_argument("--conditions", nargs="*", default=["cam", "frozen", "destructive"])
    args = ap.parse_args()
    torch.set_num_threads(1)
    root = os.path.join(RESULTS, EXP)
    run_cell(os.path.join(root, "replay"), lambda: {m: replay_audit(m) for m in ("fixed", "noise_aware")})
    for seed in args.seeds:
        for cond in args.conditions:
            m = run_cell(os.path.join(root, "synthetic", cond, f"seed{seed}"),
                         lambda seed=seed, cond=cond: lineage(seed, args.runs, args.block, cond))
            if m is not None:
                rs = [x for x in m["rows"] if x["cam_promoted"] is not None]
                print(f"[{EXP}] {cond} seed{seed}: attempts {len(rs)} degraded {sum(x['degraded_truth'] for x in rs)} "
                      f"cam promoted degraded {sum(x['degraded_truth'] and x['cam_promoted'] for x in rs)} "
                      f"lineage(noise) promoted degraded {sum(x['degraded_truth'] and x['lineage_noise_aware'] for x in rs)} "
                      f"lineage false blocks {sum((not x['degraded_truth']) and (not x['lineage_noise_aware']) for x in rs)}",
                      flush=True)


if __name__ == "__main__":
    main()
