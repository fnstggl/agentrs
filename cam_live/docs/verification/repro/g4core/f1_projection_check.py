"""G4-core: is the semantic projection of a live checkpoint still its seeded initialisation (PS F1), and how far did
the rest of the experiential network move from it? CPU only; builds the experiential net of the configuration from
its seed (nn.model.build_experiential) and compares with the checkpoint's experiential.safetensors (read-only).
Usage: PYTHONPATH=<copy>/cam_live/src python f1_projection_check.py <config.yaml> <checkpoint weights dir>"""
import json, sys, torch
from safetensors.torch import load_file
from cam_live.config import CamLiveConfig
from cam_live.nn.model import build_experiential, resolve_core
from cam_live.nn.presets import NNConfig
cfg = CamLiveConfig.load(sys.argv[1])
ck = load_file(sys.argv[2] + "/experiential.safetensors")
core = resolve_core(cfg.core)
net = build_experiential(core, NNConfig.from_cfg(cfg), 7680, 3, cfg.seed)
init = {k: v.detach().float() for k, v in net.state_dict().items()}
pref = next((p for p in ("exp.", "") if all((p + k) in ck for k in list(init)[:5])), None)
rows, tot_d, tot_n = {}, 0.0, 0.0
groups = {}
for k, v in init.items():
    kk = (pref or "") + k
    if kk not in ck:
        continue
    c = ck[kk].float()
    d = float((c - v).norm()); n = float(v.norm())
    g = k.split(".")[0] + ("." + k.split(".")[1] if k.startswith("tokenizer.") else "")
    a = groups.setdefault(g, [0.0, 0.0]); a[0] += d * d; a[1] += n * n
    if "sem_proj" in k:
        rows[k] = {"max_abs_diff": float((c - v).abs().max()), "rel_change": d / max(n, 1e-12), "bit_identical": bool(torch.equal(c, v))}
print(json.dumps({"prefix": pref, "matched": sum(1 for k in init if (pref or "") + k in ck), "init_tensors": len(init),
                  "sem_proj": rows, "rel_change_by_group": {g: (a[0] ** 0.5) / max(a[1] ** 0.5, 1e-12) for g, a in groups.items()}}, indent=1))
