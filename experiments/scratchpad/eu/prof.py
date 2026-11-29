import sys, time, torch
sys.path.insert(0,'/workspace/camlive/runs/cam_live/eu/scripts')
from eu_common import build, open_store
from eu_replay import store_path, executed
from cam_live.config import CamLiveConfig
from cam_live.learning_api import encode_decisions
from cam_live.predict.heads import attach_heads
from cam_live.predict.content import ContentLoss, ensure_content_head
from cam_live.predict.providers import FastPriorLoss, WorldModelLoss
from cam_live.predict.consequence import ConsequenceConfig, ConsequenceLoss, ensure_consequence_head
cfg=CamLiveConfig.load(); cfg.device='cuda'
model=build(cfg,'/tmp/claude-0/-workspace/8e531f56-63d9-4df0-a584-c2fb645312ce/scratchpad/eu/fake_cache.pt')
heads=attach_heads(model); ensure_content_head(model); cc=ConsequenceConfig(enabled=True); ensure_consequence_head(model,cc)
st=open_store(store_path('live_104208Z')); recs=executed(st.all())[:16]
for rep in range(2):
    t=time.time(); b=encode_decisions(model, st, recs, with_next=True); torch.cuda.synchronize(); print('encode', time.time()-t)
    for p in [WorldModelLoss(heads), FastPriorLoss(heads), ContentLoss(heads), ConsequenceLoss(heads, cc)]:
        t=time.time(); l,m=p.loss(model,b,st); l.backward(retain_graph=True); torch.cuda.synchronize(); print(p.name, time.time()-t)
