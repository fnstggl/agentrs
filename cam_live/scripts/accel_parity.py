"""ACCEL: parity of two slow-step runs of accel_profile.py (``--save-grads``): per-provider adapter gradients
(pre-balance), readers' gradients and the applied update - relative error and cosine.

    python cam_live/scripts/accel_parity.py REF.pt OTHER.pt
"""
from __future__ import annotations

import json
import sys

import torch


def _flat(gs):
    xs = [x.flatten().double() for x in gs if x is not None]
    return torch.cat(xs) if xs else torch.zeros(0, dtype=torch.float64)


def compare(a, b):
    out = {}
    if a.numel() == 0 and b.numel() == 0:
        return {"both_none": True}
    if a.numel() != b.numel():
        return {"shape_mismatch": [a.numel(), b.numel()]}
    na, nb = float(a.norm()), float(b.norm())
    out["norm_ref"], out["norm_other"] = na, nb
    out["rel_err"] = float((a - b).norm()) / max(na, 1e-30)
    out["cos"] = float(torch.dot(a, b)) / max(na * nb, 1e-30)
    return out


def main() -> int:
    ref, oth = torch.load(sys.argv[1]), torch.load(sys.argv[2])
    res = {}
    for key in ("provider_grads", "protect"):
        ga, gb = ref.get(key) or {}, oth.get(key) or {}
        res[key] = {k: compare(_flat(ga[k]), _flat(gb[k])) if k in gb else "missing"
                    for k in sorted(set(ga) | set(gb)) if k in ga}
        for k in gb:
            if k not in ga:
                res[key][k] = "only in other"
    if ref.get("delta") is not None and oth.get("delta") is not None:
        res["delta"] = compare(_flat(ref["delta"]), _flat(oth["delta"]))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
