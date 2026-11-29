"""OD (2026-11-29d): the heads (and R_psi) the integrated agent registers under a configuration's sections, measured on
CPU with the tiny random backbone in place of the configured one (the head counts depend on the experiential core's
width and the sections, not on the backbone: the Qwen3-4B and Ornith-1.5-9B measurements both have 6,339,785 heads,
docs/CB.md 10.7). Compares configs/qwen3_4b.yaml with configs/cam_live.yaml (Ornith, attempt 6's sections).

    OD_CODE=<what the copy is> CAM_LIVE_HOME=<scratch> CUDA_VISIBLE_DEVICES= .venv/bin/python -I \
        <copy>/cam_live/docs/evidence/OD/scripts/default_heads.py <copy> OUT.json
"""
import dataclasses
import json
import os
import sys
import tempfile
import time

root = sys.argv[1]
sys.path.insert(0, os.path.join(root, "cam_live", "src"))
import torch  # noqa: E402
from cam_live.agent import CamLiveAgent  # noqa: E402
from cam_live.config import CamLiveConfig  # noqa: E402
from cam_live.nn.model import build_model  # noqa: E402

out = {"command": " ".join([sys.executable, "-I"] + sys.argv), "torch": torch.__version__,
       "written_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
       "code": os.environ.get("OD_CODE", root), "configs": {}}
for f in ("qwen3_4b.yaml", "cam_live.yaml"):
    cfg = CamLiveConfig.load(os.path.join(root, "cam_live", "configs", f))
    real = cfg.backbone.name
    cfg.device = "cpu"
    cfg.backbone = dataclasses.replace(CamLiveConfig.debug().backbone, tiny_vocab=4096)
    model = build_model(cfg)
    with tempfile.TemporaryDirectory(dir=os.environ.get("CAM_LIVE_HOME")) as d:
        agent = CamLiveAgent(cfg, d, model=model)
        c = model.count_parameters()
        heads = {n: sum(p.numel() for p in m.parameters()) for n, m in model.heads.items()}
        try:
            agent.close()
        except Exception as e:  # noqa: BLE001
            print("close:", e, file=sys.stderr)
    out["configs"][f] = {"configured_backbone": real, "measured_with": "tiny backbone, the file's core and sections",
                         "heads_total": c["heads_total"], "reward": c["reward"], "heads": heads}
s = json.dumps(out, indent=1)
if len(sys.argv) > 2:
    with open(sys.argv[2], "w") as fh:
        fh.write(s + "\n")
print(s)
