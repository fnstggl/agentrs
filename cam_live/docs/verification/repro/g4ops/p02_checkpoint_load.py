"""G4-ops probe p02: load the learner checkpoint of live attempt 4 on CPU from a COPY of the run's checkpoint
directory (never the run directory) with the code on PYTHONPATH (the snapshot 7b9f026 the run used, or 2f55078).

usage: CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 CAM_LIVE_HOME=<scratch> PYTHONPATH=<code>/src \
       python p02_checkpoint_load.py <copy>/checkpoints/ckpt_00000093 <scratch run dir> OUT.json
Checks: MANIFEST intact; agent built from the default configuration on CPU; agent.load succeeds; every tensor of
the checkpoint's weight groups equals the loaded model's parameter; restore report, decisions, model version."""
import hashlib, json, os, sys, time

ck, rundir, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import torch
from safetensors.torch import load_file
import cam_live
from cam_live.config import CamLiveConfig
from cam_live.credit.checkpoint import verify_checkpoint
from cam_live.agent import build_agent

res = {"code": os.path.dirname(cam_live.__file__), "checkpoint": ck, "cuda_available": torch.cuda.is_available()}
t0 = time.time()
res["manifest_problems"] = verify_checkpoint(ck)
cfg = CamLiveConfig.load()
res["config_backbone"] = cfg.backbone.name
res["resolved_device"] = cfg.resolved_device()
agent = build_agent(cfg, run_dir=rundir)
res["build_s"] = round(time.time() - t0, 1)
t1 = time.time()
agent.load(ck)
res["load_s"] = round(time.time() - t1, 1)
res["restore_report"] = {k: (v if isinstance(v, (int, float, str, bool, type(None))) else str(v)[:300])
                         for k, v in (agent.restore_report or {}).items()}
res["n_decisions"] = getattr(agent, "n_decisions", None)
res["model_version"] = str(getattr(agent.learner, "model_version", "")) if hasattr(agent, "learner") else ""
# compare every saved tensor with the live module state
sd = {}
for mod_name in ("model",):
    m = getattr(agent, mod_name, None)
    if m is not None:
        sd.update({k: v for k, v in m.state_dict().items()})
cmp = {}
for grp in ("experiential", "semantic_adapters", "heads", "reward"):
    f = os.path.join(ck, "weights", grp + ".safetensors")
    w = load_file(f)
    n_eq = n_miss = n_diff = 0
    for k, t in w.items():
        cand = [k] + [x for x in sd if x.endswith("." + k) or x.endswith(k)]
        hit = next((c for c in cand if c in sd and tuple(sd[c].shape) == tuple(t.shape)), None)
        if hit is None:
            n_miss += 1
        elif torch.equal(sd[hit].detach().to(t.dtype).cpu(), t):
            n_eq += 1
        else:
            n_diff += 1
    cmp[grp] = {"tensors": len(w), "equal": n_eq, "different": n_diff, "not_found_by_name": n_miss,
                "params": int(sum(t.numel() for t in w.values()))}
res["weights_vs_loaded"] = cmp
st = agent.status() if hasattr(agent, "status") else {}
res["status_keys"] = sorted(list(st.keys()))[:40] if isinstance(st, dict) else str(type(st))
res["total_s"] = round(time.time() - t0, 1)
json.dump(res, open(out, "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
