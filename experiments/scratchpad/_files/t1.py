import sys, time, torch
sys.path.insert(0, "cam_live/src")
from cam_live.config import CamLiveConfig
from cam_live.nn.model import build_model
from cam_live.contracts import ActionSpec, OutcomeQuery
cfg = CamLiveConfig.debug()
model = build_model(cfg)
acts = [ActionSpec(action_id=f"a{i}", operation="lab.act", modality="api", level="intervention", arguments={"channel": c, "effort": e}) for i,(c,e) in enumerate([(0,1),(1,1),(2,1),(3,1),(0,3),(3,3)])]
with torch.no_grad():
    emb = model.embed_texts([a.render() for a in acts])
    print("sem cos", torch.nn.functional.cosine_similarity(emb[0:1], emb, dim=-1))
    e_a, m = model.encode_actions([acts])
    print("e_a cos", torch.nn.functional.cosine_similarity(e_a[0,0:1], e_a[0], dim=-1))
    qs = [OutcomeQuery("q1","lab.adopters.from.{action}","count",6*3600.,0.,"adopters attributed to this intervention within the attribution window",exposure=1.0),
          OutcomeQuery("q2","lab.adopters.from.{action}","count",2*86400.,0.,"adopters attributed to this intervention within the attribution window",exposure=3.0)]
    e_q, qm, kid, hz = model.encode_queries([qs])
    print("e_q cos", torch.nn.functional.cosine_similarity(e_q[0,0:1], e_q[0], dim=-1))
print(model.nn_cfg)
print(model.exp.fast_prior.noise_mode, model.exp.fast_prior.kinds)
print(type(model.backbone).__name__, hasattr(model.backbone, "chat_prompt"))
print(model.generate(["hello world"], max_new_tokens=16, seed=0))
