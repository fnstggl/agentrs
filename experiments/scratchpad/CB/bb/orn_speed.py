"""Ornith decode speed: is the cache used? generate 64 tokens with use_cache True / False on a 2.4k-token prompt."""
import json, os, sys, time
sys.path.append("/workspace/camlive/cam_live/src")
sys.path.append("/workspace/camlive/cam_live/docs/evidence/CB/scripts")
import torch
from cam_live.runtime.gpu_cycle import GpuLease
import bb_offline as B
p = [json.loads(x) for x in open("/workspace/camlive/runs/cam_live/cb/bb/prompts.jsonl")][0]
lease = GpuLease(hold_s=840); lease.acquire()
try:
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration as M
    path = B.local_snapshot("ornith-ai/Ornith-1.5-9B", "489cb97981b8654bcfcf30ce1f94ed1b62e07b53")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    lm = M.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16, device_map="cuda").eval()
    la = [l for l in lm.model.language_model.layers if hasattr(l, "linear_attn")][0].linear_attn
    print({k: (getattr(v, "__module__", "?") + "." + getattr(v, "__name__", "?")) for k, v in vars(la).items() if callable(v) and not isinstance(v, torch.nn.Module)})
    pr = tok.apply_chat_template([{"role": "user", "content": B.join_sections(p["sections"])}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(pr, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    for uc in (True, True, False):
        torch.cuda.synchronize(); t = time.time()
        with torch.no_grad():
            out = lm.generate(ids, do_sample=False, max_new_tokens=64, use_cache=uc, return_dict_in_generate=True, pad_token_id=tok.eos_token_id)
        torch.cuda.synchronize()
        n = out.sequences.shape[1] - ids.shape[1]
        print(json.dumps({"use_cache": uc, "s": round(time.time() - t, 2), "new": int(n), "cache": type(out.past_key_values).__name__ if out.past_key_values is not None else None}), flush=True)
finally:
    lease.release()
