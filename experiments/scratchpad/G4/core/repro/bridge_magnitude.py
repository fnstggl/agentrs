"""G4-core: CPU proxy of the latent bridge's injection at a checkpoint (read-only): the residual-stream delta the
bridge adds per token for standardised hidden states (N(0, 1) per dimension, as the bridge standardises them) and
random unit-RMS beliefs, relative to the hooked layers' typical hidden-state norm (sqrt(sum h_sd^2)), and how much
it changes between two different beliefs. No backbone is loaded.
Usage: python bridge_magnitude.py <checkpoint weights dir> [--init] (PYTHONPATH=<copy>/cam_live/src)"""
import json, sys, torch
from safetensors.torch import load_file
from cam_live.nn.backbone import LatentBridge
wd = sys.argv[1]
a = load_file(wd + "/semantic_adapters.safetensors"); b = load_file(wd + "/buffers.safetensors")
sd = {k[len("backbone.bridge."):]: v for k, v in {**a, **b}.items() if k.startswith("backbone.bridge.")}
br = LatentBridge(768, 2560, 6, 8, 128, 4) if False else None
# infer n_heads from nothing stored; CrossAttention's heads only reshape, try the configured value
from cam_live.nn.presets import NNConfig
n_heads = getattr(NNConfig(), "bridge_heads", 4)
br = LatentBridge(768, 2560, 6, 8, 128, n_heads)
missing = br.load_state_dict(sd, strict=False)
g = torch.Generator().manual_seed(0)
T = 64
out = {"n_heads": n_heads, "missing": list(missing.missing_keys), "unexpected": list(missing.unexpected_keys), "slots": []}
with torch.no_grad():
    b1 = torch.randn(1, 768, generator=g); b2 = torch.randn(1, 768, generator=g)
    m1, m2 = br.memory(b1), br.memory(b2)
    for s in range(6):
        hq = torch.randn(1, T, 2560, generator=g)
        h = hq * br.h_sd[s] + br.h_mu[s]
        d1 = br.h_scale[s] * br.xattn[s](hq, m1); d2 = br.h_scale[s] * br.xattn[s](hq, m2)
        hn = h.norm(dim=-1).mean()
        out["slots"].append({"delta_norm_per_token": float(d1.norm(dim=-1).mean()), "hidden_norm_per_token": float(hn),
                             "rel_delta": float(d1.norm(dim=-1).mean() / hn),
                             "rel_delta_b1_vs_b2": float((d1 - d2).norm(dim=-1).mean() / hn)})
print(json.dumps(out, indent=1))
