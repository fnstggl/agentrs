"""Team J: measure single-thread CPU cost of the operations the core demonstration needs (DEMO_DESIGN.md §9).

Measures, per model, CPU-seconds (process time, so time-sharing on the shared core does not inflate it) for:
  prefill of L tokens (L in 256, 1024, 2048)
  greedy decode of 16 tokens after a 256-token prompt (with KV cache)
  one full-parameter forward+backward on a 320-token sequence (the cost of one SGD step on one experience)
  one forward+backward with only a rank-16 low-rank adapter on q/v trainable (hand-rolled LoRA; peft is not installed)

Run (CPU 103 only, one thread):
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 HF_HUB_OFFLINE=1 \
  TRANSFORMERS_OFFLINE=1 taskset -c 103 /workspace/venvs/clr/bin/python dni/teams/J/bench_cpu_cost.py
Writes dni/teams/J/runs/bench_cpu_cost.json. No data, no training, no state is kept.
"""
from __future__ import annotations

import glob
import json
import os
import time

import torch

torch.set_num_threads(1)
torch.manual_seed(0)
from transformers import AutoModelForCausalLM  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {"SmolLM2-360M-Instruct": "models--HuggingFaceTB--SmolLM2-360M-Instruct",
          "Qwen3-0.6B": "models--Qwen--Qwen3-0.6B"}


def snap(d: str) -> str:
    return glob.glob(f"/workspace/.hf_home/hub/{d}/snapshots/*/")[0]


def cpu(fn, reps: int = 1) -> float:
    t = time.process_time()
    for _ in range(reps):
        fn()
    return (time.process_time() - t) / reps


class LoRA(torch.nn.Module):
    def __init__(self, base: torch.nn.Linear, r: int = 16):
        super().__init__()
        self.base = base
        self.a = torch.nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        self.b = torch.nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + (x @ self.a.t()) @ self.b.t()


def main() -> None:
    out = {}
    for name, d in MODELS.items():
        m = AutoModelForCausalLM.from_pretrained(snap(d), torch_dtype=torch.float32)
        m.eval()
        vocab = m.config.vocab_size
        n_params = sum(p.numel() for p in m.parameters())
        r = {"params": n_params}
        with torch.no_grad():
            for L in (256, 1024, 2048):
                ids = torch.randint(100, vocab - 100, (1, L))
                r[f"prefill_{L}_cpu_s"] = cpu(lambda: m(ids, use_cache=False))
            ids = torch.randint(100, vocab - 100, (1, 256))

            def decode16():
                o = m(ids, use_cache=True)
                pkv, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)
                for _ in range(16):
                    o = m(nxt, past_key_values=pkv, use_cache=True)
                    pkv, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)
            r["prefill256_plus_decode16_cpu_s"] = cpu(decode16)
        m.train()
        ids = torch.randint(100, vocab - 100, (1, 320))

        def fwd_bwd():
            m.zero_grad(set_to_none=True)
            m(ids, labels=ids).loss.backward()
        r["full_fwd_bwd_320_cpu_s"] = cpu(fwd_bwd)
        for p in m.parameters():
            p.requires_grad_(False)
        for mod in m.modules():
            attn = getattr(mod, "self_attn", None)
            if attn is not None and hasattr(attn, "q_proj"):
                attn.q_proj = LoRA(attn.q_proj)
                attn.v_proj = LoRA(attn.v_proj)
        r["lora_trainable_params"] = sum(p.numel() for p in m.parameters() if p.requires_grad)
        r["lora_fwd_bwd_320_cpu_s"] = cpu(fwd_bwd)
        out[name] = r
        print(name, json.dumps(r), flush=True)
        del m
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    with open(os.path.join(HERE, "runs", "bench_cpu_cost.json"), "w") as f:
        json.dump({"torch": torch.__version__, "threads": torch.get_num_threads(), "results": out}, f, indent=1)


if __name__ == "__main__":
    main()
