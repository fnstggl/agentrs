import json, os, sys, tempfile, dataclasses
root = sys.argv[1]
sys.path.insert(0, os.path.join(root, "cam_live", "src"))
import torch
from cam_live.config import CamLiveConfig
from cam_live.agent import CamLiveAgent
from cam_live.nn.model import build_model
out = {}
for f in ("qwen3_4b.yaml", "cam_live.yaml"):
    cfg = CamLiveConfig.load(os.path.join(root, "cam_live", "configs", f))
    cfg.device = "cpu"
    cfg.backbone = dataclasses.replace(CamLiveConfig.debug().backbone, max_text_tokens=48)
    cfg.backbone.tiny_vocab = 4096
    model = build_model(cfg)
    with tempfile.TemporaryDirectory(dir=os.environ["CAM_LIVE_HOME"]) as d:
        a = CamLiveAgent(cfg, d, model=model)
        c = model.count_parameters()
        heads = {n: sum(p.numel() for p in m.parameters()) for n, m in model.heads.items()}
        try: a.close()
        except Exception as e: print("close", e)
    out[f] = {"heads_total": c["heads_total"], "reward": c["reward"], "heads": heads}
print(json.dumps(out, indent=1))
