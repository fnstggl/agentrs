"""End-to-end check of the vLLM rollout engine (CAM Reuse): server start, LoRA export + load (must change outputs),
agreement of vLLM's sampled-token log-probabilities with transformers + PEFT on the same tokens (base and LoRA),
sleep -> HF model on the GPU -> back to CPU -> wake, and rollout throughput on real ServiceLab prompts.

    python vllm_check.py --adapter DIR --prompts prompts.json --out check.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

import torch  # noqa: E402

from cam_reuse.path_a.ornith_policy import OrnithPolicy  # noqa: E402
from cam_reuse.path_a.rl import _resp_logprobs  # noqa: E402
from cam_reuse.path_a.vllm_engine import VllmPolicy, VllmServer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    res = {}
    t0 = time.time()
    hf = OrnithPolicy("cpu", adapter_path=a.adapter)                 # trainer copy, on CPU while vLLM is awake
    res["hf_load_s"] = time.time() - t0
    t0 = time.time()
    srv = VllmServer(log=str(out.with_suffix(".server.log")))
    res["server_start_s"] = time.time() - t0
    pol = VllmPolicy(srv, hf.tok)
    pol.load_lora("w0", a.adapter, str(out.parent / "vllm_loras"))   # raises if the LoRA has no effect
    prompts = json.load(open(a.prompts))["prompts"][:64]
    for name, kw in (("base", {"adapter": False}), ("lora", {"adapter_names": ["w0"] * 64})):
        t0 = time.time()
        gens = pol.generate(prompts, max_new_tokens=128, temperature=1.0, seed=1, **kw)
        res[f"{name}_64_s"] = time.time() - t0
        res[f"{name}_tokens"] = sum(len(g.token_ids) for g in gens)
        res[f"{name}_examples"] = [g.text[:120] for g in gens[:2]]
        res[f"_{name}_gens"] = [(g.token_ids, g.token_logprobs) for g in gens[:6]]
    t0 = time.time()
    srv.sleep()
    res["sleep_s"] = time.time() - t0
    t0 = time.time()
    hf.model.to("cuda")
    hf.device = "cuda"
    res["hf_to_gpu_s"] = time.time() - t0
    diffs = {}
    for name in ("base", "lora"):
        d = []
        for p, (ids, lps) in zip(prompts[:6], res.pop(f"_{name}_gens")):
            pid = hf.tok(p, add_special_tokens=False).input_ids
            with torch.no_grad():
                if name == "base":
                    with hf.model.disable_adapter():
                        lp = _resp_logprobs(hf.model, pid, ids, "cuda")
                else:
                    lp = _resp_logprobs(hf.model, pid, ids, "cuda")
            d += [abs(float(x) - y) for x, y in zip(lp.tolist(), lps)]
        diffs[name] = {"mean_abs": sum(d) / max(1, len(d)), "max_abs": max(d) if d else None, "n": len(d)}
    res["logprob_agreement_hf_vs_vllm"] = diffs
    t0 = time.time()
    hf.model.to("cpu")
    torch.cuda.empty_cache()
    hf.device = "cpu"
    res["hf_to_cpu_s"] = time.time() - t0
    t0 = time.time()
    srv.wake()
    res["wake_s"] = time.time() - t0
    t0 = time.time()
    gens = pol.generate(prompts, max_new_tokens=128, temperature=1.0, seed=2, adapter_names=["w0"] * 64)
    res["after_wake_lora_64_s"] = time.time() - t0
    srv.close()
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
