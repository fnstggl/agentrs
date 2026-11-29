"""Why is Ornith slow inside eval.frozen? Same FrozenLM, the first ORN decision's native prompt; time 64 new tokens
greedy / sampled, with use_cache default / explicit."""
import json, os, sys, time
sys.path.insert(0, "/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/CB/snapBB3/cam_live/src")
import torch
from cam_live.runtime.gpu_cycle import GpuLease
from cam_live.eval.frozen import FrozenLM
d = json.loads(open("/workspace/camlive/runs/cam_live/cb/bb/ORN_s0/obj00/decisions.jsonl").readline())["data"]["decision"]
prompt = d["diagnostics"]["generation"].get("prompt")
lease = GpuLease(hold_s=840); lease.acquire()
try:
    lm = FrozenLM("ornith-ai/Ornith-1.5-9B", "489cb97981b8654bcfcf30ce1f94ed1b62e07b53")
    ids = lm.tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
    print(json.dumps({"prompt_tokens": int(ids.shape[1]), "gen_config_use_cache": getattr(lm.lm.generation_config, "use_cache", None)}), flush=True)
    for name, kw in (("greedy", dict(do_sample=False)), ("greedy", dict(do_sample=False)),
                     ("sample_default", dict(do_sample=True, temperature=1.0, top_p=0.95, top_k=0)),
                     ("sample_cache", dict(do_sample=True, temperature=1.0, top_p=0.95, top_k=0, use_cache=True))):
        torch.cuda.synchronize(); t = time.time()
        with torch.no_grad():
            out = lm.lm.generate(ids, max_new_tokens=64, pad_token_id=lm.tok.eos_token_id, return_dict_in_generate=True, **kw)
        torch.cuda.synchronize()
        print(json.dumps({"run": name, "s": round(time.time() - t, 2), "new": int(out.sequences.shape[1] - ids.shape[1]),
                          "cache": type(out.past_key_values).__name__ if out.past_key_values is not None else None}), flush=True)
finally:
    lease.release()
