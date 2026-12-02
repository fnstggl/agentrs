"""ACCEL (decision inference, docs/ACCELERATION.md): where the time of one reasoning decode step goes.

    CUDA_VISIBLE_DEVICES=2 PYTHONPATH=cam_live/src .venv_ornith/bin/python cam_live/scripts/accel_decode_profile.py \\
        --config cam_live/configs/cam_live_lcl.yaml --prompt-tokens 12000 --rows 4 --think 192 --out OUT.json

Builds the live model (pretrained Ornith; LoRA and bridge at initialisation are exact no-ops, so the computation's
shapes and kernels are the live ones), prefills a synthetic prompt of the given length once, and decodes ``rows``
branched reasoning rows with ``generate_think_act`` (the live proposer's path) under torch.profiler. Reports
milliseconds per decode step, CUDA kernel time per device, the share of the float32 output layer, host-side time,
and the top kernels. A second call with the same seed checks that generation is deterministic (the bar for any exact
change to the loop)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "configs", "cam_live_lcl.yaml"))
    ap.add_argument("--prompt-tokens", type=int, default=12000)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--think", type=int, default=192)
    ap.add_argument("--act", type=int, default=32)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", default=[], help="backbone option k=json for this run")
    a = ap.parse_args()
    import torch
    from torch.profiler import ProfilerActivity, profile
    from cam_live.config import CamLiveConfig
    from cam_live.nn.model import build_model

    cfg = CamLiveConfig.load(os.path.abspath(a.config))
    for kv in a.set:
        k, v = kv.split("=", 1)
        setattr(cfg.backbone, k, json.loads(v))
    t0 = time.time()
    model = build_model(cfg)
    model.eval()
    bb = model.backbone
    load_s = time.time() - t0
    base = open(os.path.join(os.path.dirname(__file__), "..", "docs", "ACCELERATION.md")).read()
    text = base
    while len(bb._encode(text)) < a.prompt_tokens:
        text += "\n" + base
    ids = bb._encode(text)[:a.prompt_tokens]
    prompt = bb._decode(ids) + "\n<think>\n"
    g = torch.Generator().manual_seed(0)
    latent = torch.randn(1, model.d_model, generator=g)
    kw = dict(latent=latent, n=a.rows, think_tokens=a.think, act_tokens=a.act, temperature=0.7, seed=a.seed)
    bb.generate_think_act(prompt, **{**kw, "think_tokens": 8, "act_tokens": 4})          # warm-up (autotuners)
    t1 = time.time()
    th1, ac1, fin1, st1 = bb.generate_think_act(prompt, **kw)
    plain_s = time.time() - t1
    th2, ac2, fin2, st2 = bb.generate_think_act(prompt, **kw)
    deterministic = (th1 == th2 and ac1 == ac2)
    acts = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
    with profile(activities=acts, record_shapes=False) as prof:
        th3, ac3, fin3, st3 = bb.generate_think_act(prompt, **kw)
    steps = max(1, int(st3.get("decode_steps", 1)))
    ev = prof.key_averages()
    cuda_total = sum(e.self_device_time_total for e in ev) / 1e3                        # ms
    head = sum(e.self_device_time_total for e in ev
               if any(s in e.key for s in ("_HeadLogits", "aten::mm", "addmm"))) / 1e3
    top = sorted(ev, key=lambda e: -e.self_device_time_total)[:25]
    rows = [{"kernel": e.key[:90], "ms_total": round(e.self_device_time_total / 1e3, 1), "calls": e.count,
             "ms_per_step": round(e.self_device_time_total / 1e3 / steps, 3)} for e in top]
    out = {"config": os.path.basename(a.config), "set": a.set, "devices": [str(d) for d in bb.devices],
           "load_s": round(load_s, 1), "prompt_tokens": st1.get("prompt_tokens"), "rows": a.rows,
           "prefill_s": st1.get("prefill_s"), "decode_s": st1.get("decode_s"), "decode_steps": st1.get("decode_steps"),
           "ms_per_step": round(1e3 * float(st1.get("decode_s", 0)) / max(1, int(st1.get("decode_steps", 1))), 2),
           "tokens_per_s": st1.get("tokens_per_s"), "plain_call_s": round(plain_s, 2), "deterministic": deterministic,
           "profiled_steps": steps, "cuda_kernel_ms_per_step_all_devices": round(cuda_total / steps, 2),
           "matmul_like_ms_per_step": round(head / steps, 2), "top_kernels": rows,
           "think_tokens": st1.get("think_tokens"), "outputs": {"think": th1, "act": ac1, "finished": fin1},
           "peak_gib": [round(torch.cuda.max_memory_allocated(d) / 2 ** 30, 2) for d in bb.devices if d.type == "cuda"]}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("top_kernels", "outputs")}, indent=1))
    for r in rows[:12]:
        print(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
