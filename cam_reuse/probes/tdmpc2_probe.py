"""Import TD-MPC2 WorldModel standalone; vector obs D=4096, 'action' = candidate embedding projected to 64-d;
score K candidates with Q(z, e_k) and r(z, e_k)."""
import sys, types, torch
sys.path.insert(0, "/workspace/cam-reuse/upstream/tdmpc2/tdmpc2")
from common.world_model import WorldModel
from common import math as tmath
cfg = types.SimpleNamespace(multitask=False, tasks=["t"], task_dim=0, obs="state", obs_shape={"state": (4096,)},
    action_dim=64, latent_dim=512, mlp_dim=512, enc_dim=256, num_enc_layers=2, simnorm_dim=8, num_bins=101,
    vmin=-10, vmax=10, num_q=5, dropout=0.01, episodic=True, log_std_min=-10, log_std_max=2, compile=False)
cfg.bin_size = (cfg.vmax - cfg.vmin) / (cfg.num_bins - 1)
m = WorldModel(cfg)
print("TD-MPC2 WorldModel params:", sum(p.numel() for p in m.parameters()))
B, K = 3, 7
z = m.encode(torch.randn(B, 4096), None)
cand = torch.tanh(torch.randn(B, K, 64))                      # candidate embeddings (projected, in [-1,1])
zk = z.unsqueeze(1).expand(B, K, -1)
q = m.Q(zk, cand, None, return_type="avg")                    # [B, K, 1]
r = tmath.two_hot_inv(m.reward(zk, cand, None), cfg)          # [B, K, 1]
nz = m.next(zk, cand, None)
print("z", tuple(z.shape), "Q(z,e_k)", tuple(q.shape), "r(z,e_k)", tuple(r.shape), "next", tuple(nz.shape))
