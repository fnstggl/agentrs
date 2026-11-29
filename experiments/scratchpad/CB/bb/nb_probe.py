import os, sys, time, json
sys.path.append("/workspace/camlive/cam_live/src")
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache
from cam_live.runtime.gpu_cycle import GpuLease
if not hasattr(DynamicCache, "get_max_length"):          # 4.4x API the reviewed model code calls; None = unbounded
    DynamicCache.get_max_length = lambda self: None
p = "/workspace/.hf_home/hub/models--Nanbeige--Nanbeige4.2-3B/snapshots/b82e54bd609793562a75cbf9337970a93369eab5"
lease = GpuLease(hold_s=600); lease.acquire()
try:
    tok = AutoTokenizer.from_pretrained(p, local_files_only=True)
    m = AutoModelForCausalLM.from_pretrained(p, local_files_only=True, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    s = tok.apply_chat_template([{"role": "user", "content": "What is 17*23? Answer with the number."}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(s, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    t0 = time.time()
    with torch.no_grad():
        out = m.generate(ids, do_sample=False, max_new_tokens=24, pad_token_id=tok.eos_token_id)
    print(json.dumps({"s": round(time.time() - t0, 2), "text": tok.decode(out[0, ids.shape[1]:])}))
finally:
    lease.release()
