import os, sys, time
os.environ.setdefault("HF_HOME", "/workspace/.hf_home"); os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, "cam_live/src")
import torch
from cam_live.config import CamLiveConfig
from cam_live.nn.gpu import gpu_lock, free_gpu_memory
from cam_live.nn.model import build_model
with gpu_lock(timeout_s=900, min_free_gb=14):
    t0 = time.time()
    cfg = CamLiveConfig(device="cuda")
    m = build_model(cfg)
    print("load_s", time.time() - t0, "mem GB", torch.cuda.memory_allocated() / 2**30)
    c = m.count_parameters(); print({k: v for k, v in c.items() if k not in ("by_group", "heads", "head_groups")})
    print(m.backbone.info())
    print("cal sd range", float(m.backbone.cal_sd.min()), float(m.backbone.cal_sd.median()), float(m.backbone.cal_sd.max()), "h_rms", m.backbone.bridge.h_rms.tolist())
    texts = ["The page loaded without errors.", "Click the submit button.", "def f(x): return x + 1", "HTTP 404 Not Found", "The page loaded with no errors."]
    e = m.embed_texts(texts); print("emb", e.shape, e.dtype, float(e.abs().mean()), "cos", torch.nn.functional.cosine_similarity(e[0], e[1:], -1).tolist())
    p = m.backbone.chat_prompt("Reply with the single word: hello")
    t = time.time(); out = m.generate([p], max_new_tokens=16, temperature=0.0); print("gen", out, time.time() - t)
    lat = torch.randn(1, m.d_model, device=m.device)
    with torch.no_grad():
        a = m.backbone.next_token_logits([p]); b = m.backbone.next_token_logits([p], latent=lat)
    print("noop equal", torch.equal(a, b), float((a - b).abs().max()))
    lp = m.generation_logprob([p], ["hello"], latent=lat); print("lp", lp)
    t = time.time(); (-lp.sum()).backward(); print("backward s", time.time() - t, m.grad_norms(), "peak GB", torch.cuda.max_memory_allocated() / 2**30)
    m.zero_grad()
    eg = m.embed_texts(texts[:2], with_grad=True); eg.pow(2).mean().backward(); print(m.grad_norms())
    del m; free_gpu_memory()
print("done", torch.cuda.memory_allocated() / 2**30)
