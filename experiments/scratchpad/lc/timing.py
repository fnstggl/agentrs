import time, torch, os, sys
sys.path.insert(0, "/workspace/camlive/cam_live/docs/evidence/EU/scripts")
torch.set_num_threads(int(os.environ.get("NT", "12")))
from torch import nn
from cam_live.config import CamLiveConfig
from cam_live.nn.model import CamLiveModel
from cam_live.nn.tokens import ExperienceItem, ItemKind, Trust
class Stub(nn.Module):
    def __init__(s, d): super().__init__(); s.d_sem=d; s.n_taps=3; s.d_latent=768; s._dev=torch.device("cpu"); s.name="stub"; s.revision=""; s.n_frozen=0; s.pretrained=True
    @property
    def device(s): return s._dev
    def embed(s, texts, with_grad=False): 
        g = torch.Generator().manual_seed(len(texts))
        return torch.randn(len(texts), s.d_sem, generator=g)
    def mark_adapters_updated(s): pass
    def frozen_parameters(s): return []
    def adapter_parameters(s): return []
    def lora_parameters(s): return []
    def info(s): return {}
cfg = CamLiveConfig.load("/workspace/camlive/cam_live/configs/ornith_live6.yaml")
cfg.device = "cpu"
m = CamLiveModel(cfg, backbone=Stub(12288))
print({k: sum(p.numel() for p in v) for k, v in m.param_groups().items()})
ctx = [[ExperienceItem(kind=ItemKind.GOAL, text="goal", trust=Trust.OPERATOR)] + [ExperienceItem(kind=ItemKind.ACTION if i%2==0 else ItemKind.OBSERVATION, text=f"t{i}", ts=float(i), trust=Trust.SELF) for i in range(40)] for _ in range(32)]
t=time.time(); tok = m.tokenize(ctx); out = m.core_forward(tok); print("fwd32", time.time()-t, out.b.shape)
t=time.time(); tok = m.tokenize(ctx); out = m.core_forward(tok); b = out.b; b.pow(2).mean().backward(); print("fwdbwd32", time.time()-t)
t=time.time(); tok = m.tokenize(ctx[:1]); out = m.core_forward(tok); print("fwd1", time.time()-t)
