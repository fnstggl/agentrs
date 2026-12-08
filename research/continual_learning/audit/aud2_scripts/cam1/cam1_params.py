import json, torch
from agentrs.cam.model import CAM, CAMConfig
from agentrs.cam.v2.model import CAM2, CAM2Config
m = CAM(CAMConfig(d=256, belief=512, layers=3, heads=4, n_options=8))
print("V", len(m.vocab))
print("v1", json.dumps(m.n_params()))
base = dict(d=256, deter=512, stoch=16, classes=16, hidden=512, layers=3, heads=4, n_options=8, ens=4)
m2 = CAM2(CAM2Config(**base))
print("v2_struct", json.dumps(m2.n_params()))
m2s = CAM2(CAM2Config(**dict(base, n_options=1)))
print("v2_struct_sac_nopt1", json.dumps(m2s.n_params()))
for name, dim in (("q06_2layers", 1024*2), ("q4b_2layers", 2560*2)):
    m3 = CAM2(CAM2Config(**base, obs_source="semantic", sem_dim=dim))
    print("v2_sem", name, json.dumps(m3.n_params()))
# per-module v2 breakdown
def cnt(mod): return sum(p.numel() for p in mod.parameters())
print("v2 parts", json.dumps({k: cnt(getattr(m2,k)) for k in ["emb","obs_enc","goal_enc","wm_act_enc","embed","img_in","gru","prior_net","post_net","h_feat","h_status","ens","act_emb","opt_pi","dec_init","dec_cell","dec_out","crit_emb","crit_act_enc","q1","q2","v","v_img"]}))
