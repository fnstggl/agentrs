"""Can vLLM serve Ornith-1.5-9B with our LoRA adapters, and how much faster is it than HF generate? (CAM Reuse
infrastructure check; runs in the separate vLLM venv.)

    /workspace/cam-reuse/venvs/vllm/bin/python vllm_bench.py --prompts prompts.json --adapter DIR --out bench.json
"""
from __future__ import annotations

import argparse
import json
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--adapter", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu-mem", type=float, default=0.95)
    ap.add_argument("--max-num-seqs", type=int, default=32)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    data = json.load(open(a.prompts))
    prompts = data["prompts"]
    t0 = time.time()
    kw = dict(enable_lora=True, max_lora_rank=16, max_loras=8) if a.adapter else {}
    llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=a.gpu_mem, max_model_len=8192,
              enable_prefix_caching=True, limit_mm_per_prompt={"image": 0, "video": 0}, seed=0,
              max_num_seqs=a.max_num_seqs, max_num_batched_tokens=4096, **kw)
    res = {"load_s": time.time() - t0}
    sp = SamplingParams(temperature=1.0, max_tokens=160, logprobs=0, seed=0)
    for name, lora in [("base", None)] + ([("lora", LoRARequest("w", 1, a.adapter))] if a.adapter else []):
        t0 = time.time()
        outs = llm.generate(prompts, sp, lora_request=lora)
        dt = time.time() - t0
        toks = sum(len(o.outputs[0].token_ids) for o in outs)
        res[name] = {"seconds": dt, "gen_tokens": toks, "examples": [o.outputs[0].text[:200] for o in outs[:3]],
                     "logprob_example": [list(d.values())[0].logprob for d in (outs[0].outputs[0].logprobs or [])[:5]]}
        print(name, dt, toks, flush=True)
    t0 = time.time()
    outs = llm.generate(prompts, sp)                               # second pass: prefix cache warm
    res["base_repeat_seconds"] = time.time() - t0
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
