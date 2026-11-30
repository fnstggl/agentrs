"""Restore check: build the default agent (Ornith-1.5-9B + 52.7 M experiential network) and continue CAM's lifetime
from a restored run directory or checkpoint (``agent.init_from(..., "lifetime")``), then compare every loaded tensor
with the checkpoint's own files. Prints a JSON report (written to OUT when given).

    CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 HF_HOME=... PYTHONPATH=cam_live/src .venv_ornith/bin/python \
        cam_live/tools/restore_check.py SOURCE RUN_DIR [OUT] [--config FILE]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("run_dir")
    ap.add_argument("out", nargs="?", default="")
    ap.add_argument("--config", default="")
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    import torch
    from safetensors.torch import load_file
    from cam_live.agent import CamLiveAgent
    from cam_live.config import CamLiveConfig
    from cam_live.credit.checkpoint import resolve_warm_source, verify_checkpoint
    from cam_live.eval.oe_runner import apply_overrides
    from cam_live.validation import OffsetClock
    t0 = time.time()
    src = resolve_warm_source(a.source)
    rep = {"source": src.path, "manifest_problems": verify_checkpoint(src.path)}
    cfg = CamLiveConfig.load(a.config or None)
    cfg.device = "cuda" if torch.cuda.is_available() else "cpu"
    apply_overrides(cfg, a.set)
    os.makedirs(a.run_dir, exist_ok=True)
    agent = CamLiveAgent(cfg, a.run_dir, clock=OffsetClock())
    rep["build_s"] = round(time.time() - t0, 1)
    t1 = time.time()
    rep["init_from"] = agent.init_from(a.source, "lifetime")
    rep["load_s"] = round(time.time() - t1, 1)
    own = dict(agent.model.named_parameters())
    own.update(dict(agent.model.named_buffers()))
    eq = ne = miss = 0
    wdir = os.path.join(src.path, "weights")
    for fn in sorted(os.listdir(wdir)) if os.path.isdir(wdir) else []:
        if not fn.endswith(".safetensors"):
            continue
        for k, v in load_file(os.path.join(wdir, fn)).items():
            t = own.get(k)
            if t is None:
                miss += 1
            elif t.shape == v.shape and torch.equal(t.detach().cpu().to(v.dtype), v):
                eq += 1
            else:
                ne += 1
    rep["tensors"] = {"equal": eq, "different": ne, "not_in_model": miss}
    rep["trainable_parameters"] = sum(p.numel() for p in agent.model.parameters() if p.requires_grad)
    rep["experiential_parameters"] = sum(p.numel() for p in agent.model.exp.parameters())
    rep["model_version"] = agent.learner.model_version
    rep["lifetime"] = agent.lifetime
    if torch.cuda.is_available():
        rep["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    s = json.dumps(rep, default=str, indent=1)
    print(s)
    if a.out:
        with open(a.out, "w") as f:
            f.write(s)
    return 0 if not rep["manifest_problems"] and ne == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
