"""One short timing of Ornith-1.5-9B on the reference PyTorch path of its linear-attention layers (no
flash-linear-attention / causal-conv1d in the shared venv): the MECH #1 prompt of the BB dump in CAM format with
thinking off, 1 sample, prefill alone and 32 new tokens. Holds the shared GPU lock for the measurement only."""
import json, os, sys, time
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "src"))
import torch
from cam_live.runtime.gpu_cycle import GpuLease
import bb_offline as B
R = "/workspace/camlive/runs/cam_live/cb/bb"
p = [json.loads(x) for x in open(os.path.join(R, "prompts.jsonl"))][0]
lease = GpuLease(hold_s=840)
lease.acquire()
try:
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration as M
    path = B.local_snapshot("ornith-ai/Ornith-1.5-9B", "489cb97981b8654bcfcf30ce1f94ed1b62e07b53")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    lm = M.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16, device_map="cuda").eval()
    load = time.time() - t0
    la = [l for l in lm.model.language_model.layers if hasattr(l, "linear_attn")][0].linear_attn
    kernels = {k: f"{getattr(getattr(la, k, None), '__module__', '?')}.{getattr(getattr(la, k, None), '__name__', '?')}"
               for k in ("chunk_gated_delta_rule", "recurrent_gated_delta_rule", "causal_conv1d_fn",
                         "causal_conv1d_update")}
    text = B.join_sections(p["sections"])
    pr = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                                 enable_thinking=False)
    ids = tok(pr, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
    torch.cuda.synchronize(); t1 = time.time()
    with torch.no_grad():
        lm(input_ids=ids)
    torch.cuda.synchronize(); prefill = time.time() - t1
    t2 = time.time()
    with torch.no_grad():
        out = lm.generate(ids, do_sample=False, max_new_tokens=32, pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize(); gen = time.time() - t2
    n_new = int(out.shape[1] - ids.shape[1])
    res = {"model": "ornith-ai/Ornith-1.5-9B@489cb97", "prompt_tokens": int(ids.shape[1]), "load_s": round(load, 1),
           "prefill_s": round(prefill, 2), "generate_s_incl_prefill": round(gen, 2), "new_tokens": n_new,
           "decode_tokens_per_s": round(n_new / max(1e-6, gen - prefill), 3),
           "text": tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)[:300],
           "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "kernels": kernels,
           "python": sys.executable}
    print(json.dumps(res), flush=True)
    json.dump(res, open(os.path.join(R, os.environ.get("ORN_TIMING_OUT", "ornith_timing.json")), "w"), indent=1)
finally:
    lease.release()
