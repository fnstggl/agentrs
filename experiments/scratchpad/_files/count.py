import sys, time
sys.path.insert(0, "cam_live/src")
import torch, dataclasses
from cam_live.config import CoreConfig, SCALE_PRESETS
from cam_live.nn.presets import NN_PRESETS, NNConfig
from cam_live.nn.model import ExperientialNet
over = eval(sys.argv[1]) if len(sys.argv) > 1 else {}
for s, p in NN_PRESETS.items():
    p = {k: v for k, v in {**p, **over.get(s, {})}.items() if k != "nn"}
    core = dataclasses.replace(CoreConfig(), scale=s, **p)
    d_sem = 192 if s == "debug" else 7680
    t = time.time()
    nnc = NNConfig(**p.pop("nn", {})) if False else NNConfig(**over.get(s, {}).get("nn", NN_PRESETS[s].get("nn", {})))
    net = ExperientialNet(core, nnc, d_sem, 3)
    n = sum(q.numel() for q in net.parameters())
    print(f"{s:6s} d={core.d_model} L={core.n_layers} ff={core.d_ff} total={n/1e6:.3f}M target={core.target_params/1e6:.1f}M ratio={n/core.target_params:.3f}", {k: round(v/1e6,2) for k,v in net.breakdown().items()}, flush=True)
    del net
