import os, sys, time, dataclasses
os.environ.setdefault("HF_HOME", "/workspace/.hf_home"); os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, "cam_live/src")
import torch
from cam_live.config import CamLiveConfig, BackboneConfig
from cam_live.nn.gpu import gpu_lock, free_gpu_memory
from cam_live.nn.backbone import SemanticBackbone
from cam_live.nn.presets import NNConfig
def speed(bb, latent=None, n=64, bs=1):
    p = bb.chat_prompt("Write the integers from 1 to 300 separated by commas, with no other text.")
    bb.generate([p] * bs, latent=latent, max_new_tokens=4, temperature=0.0)
    g0 = bb.stats["generated_tokens"]; torch.cuda.synchronize(); t = time.time()
    bb.generate([p] * bs, latent=latent, max_new_tokens=n, temperature=0.0)
    torch.cuda.synchronize(); return round((bb.stats["generated_tokens"] - g0) / (time.time() - t), 1)
with gpu_lock(timeout_s=900, min_free_gb=14):
    bb = SemanticBackbone(BackboneConfig(), NNConfig(), 768, "cuda")
    lat = torch.randn(1, 768, device="cuda")
    print("B=0 (skipped) no bridge", speed(bb), "with bridge", speed(bb, lat))
    # raw HF step loop without my wrapper logic
    p = bb.chat_prompt("Write the integers from 1 to 300 separated by commas, with no other text.")
    ids, attn = bb._pad([bb._prompt_ids(p)], left=True)
    with torch.no_grad():
        t = time.time(); out = bb.lm.generate(input_ids=ids, attention_mask=attn, max_new_tokens=64, do_sample=False); torch.cuda.synchronize()
        print("hf.generate tok/s", round((out.shape[1] - ids.shape[1]) / (time.time() - t), 1))
        t = time.time(); out = bb.lm.generate(input_ids=ids, attention_mask=attn, max_new_tokens=64, do_sample=False); torch.cuda.synchronize()
        print("hf.generate tok/s (2nd)", round((out.shape[1] - ids.shape[1]) / (time.time() - t), 1))
    with torch.no_grad():
        for m in bb.lora_modules: m.lora_B.normal_(0, 0.01)
    print("B!=0 no bridge", speed(bb), "with bridge", speed(bb, lat), "batch8", speed(bb, None, 64, 8))
    del bb; free_gpu_memory()
