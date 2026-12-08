#!/usr/bin/env python3
"""AUDIT-1 (Q4): what CAM Live's persisted optimizer state says about how its weights move.

READ-ONLY. Loads ``optim/*.pt`` of one runtime checkpoint (torch.load, map_location=cpu, weights_only=True) and the
matching ``weights/*.safetensors`` (minimal reader from cam_param_changes.py). Never touches the backbone.

For every AdamW / Adam state it reports: hyper-parameters, step counts (do they continue across warm starts?), and per
module: ||m||, RMS of sqrt(v_hat), the fraction of coordinates whose sqrt(v_hat) is below Adam's eps (eps-dominated:
the step there is ~ lr * m_hat / eps), and the norm of the Adam direction lr * m_hat / (sqrt(v_hat) + eps) that the
next step would apply with a zero new gradient, next to the decoupled weight-decay step lr * wd * ||theta||.

Usage:
  OMP_NUM_THREADS=4 taskset -c 48-55,96-103 /workspace/venvs/clr/bin/python -I audit/scripts/cam_optimizer_state.py \
      --ckpt /workspace/agentrs/runs/cam_live/live/discord-100-live-20261206T054034Z/checkpoints/ckpt_00000266 \
      --out audit/cam_live_optimizer_state.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cam_param_changes import load_ckpt, module_of, _round  # noqa: E402

torch.set_num_threads(4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    weights = {k: v for g in load_ckpt(args.ckpt).values() for k, v in g.items()}
    odir = os.path.join(args.ckpt, "optim")
    out = {"checkpoint": args.ckpt, "optimizers": {}}
    for f in sorted(os.listdir(odir)):
        d = torch.load(os.path.join(odir, f), map_location="cpu", weights_only=True)
        groups = [{k: v for k, v in g.get("hyper", {}).items() if k in ("lr", "weight_decay", "betas", "eps")}
                  for g in d.get("groups", [])]
        st = d.get("state", {})
        mods = {}
        steps = []
        hyper = groups[0] if groups else {}
        lr = float(hyper.get("lr", 0.0))
        b1, b2 = (hyper.get("betas") or (0.9, 0.999))
        eps = float(hyper.get("eps", 1e-8))
        wd = float(hyper.get("weight_decay", 0.0))
        for name, s in st.items():
            step = float(s["step"]) if "step" in s else float("nan")
            steps.append(step)
            m, v = s.get("exp_avg"), s.get("exp_avg_sq")
            if m is None or v is None:
                continue
            m, v = m.double(), v.double()
            mh = m / (1.0 - b1 ** step)
            vh = v / (1.0 - b2 ** step)
            den = vh.sqrt() + eps
            u = lr * mh / den
            th = torch.from_numpy(weights[name].astype("float64")) if name in weights else None
            wd_here = wd if (th is not None and th.dim() >= 2) else 0.0
            mod = module_of(name)
            r = mods.setdefault(mod, {"m2": 0.0, "u2": 0.0, "wd2": 0.0, "n": 0, "eps_dom": 0, "theta2": 0.0,
                                      "sqrt_vhat_sum": 0.0})
            n = m.numel()
            r["m2"] += float((m * m).sum())
            r["u2"] += float((u * u).sum())
            r["n"] += n
            r["eps_dom"] += int((vh.sqrt() < eps).sum())
            r["sqrt_vhat_sum"] += float(vh.sqrt().sum())
            if th is not None:
                r["theta2"] += float((th * th).sum())
                r["wd2"] += float(((lr * wd_here * th) ** 2).sum())
        for mod, r in mods.items():
            r["norm_m"] = math.sqrt(r.pop("m2"))
            r["adam_step_norm_zero_grad"] = math.sqrt(r.pop("u2"))
            r["weight_decay_step_norm"] = math.sqrt(r.pop("wd2"))
            r["norm_theta"] = math.sqrt(r.pop("theta2"))
            r["mean_sqrt_vhat"] = r.pop("sqrt_vhat_sum") / max(1, r["n"])
            r["frac_eps_dominated"] = r["eps_dom"] / max(1, r["n"])
        T = {"n": sum(r["n"] for r in mods.values()),
             "adam_step_norm_zero_grad": math.sqrt(sum(r["adam_step_norm_zero_grad"] ** 2 for r in mods.values())),
             "weight_decay_step_norm": math.sqrt(sum(r["weight_decay_step_norm"] ** 2 for r in mods.values())),
             "norm_theta": math.sqrt(sum(r["norm_theta"] ** 2 for r in mods.values())),
             "frac_eps_dominated": sum(r["eps_dom"] for r in mods.values()) / max(1, sum(r["n"] for r in mods.values()))}
        fin = [s for s in steps if math.isfinite(s)]
        out["optimizers"][f[:-3]] = {"class": d.get("class"), "groups": groups, "n_param_tensors_with_state": len(st),
                                     "step_min": min(fin) if fin else None, "step_max": max(fin) if fin else None,
                                     "total": T, "modules": mods}
        print(f, d.get("class"), groups[:1], "tensors", len(st), "steps", (min(fin), max(fin)) if fin else None,
              {k: (round(v, 6) if isinstance(v, float) else v) for k, v in T.items()}, flush=True)
    with open(args.out, "w") as fh:
        json.dump(_round(out), fh, indent=1)


if __name__ == "__main__":
    main()
