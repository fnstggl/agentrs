import sys, json, torch, random
sys.path.insert(0, "/workspace/camlive/cam_live/scripts")
import lc_env, lc_items
from cam_live.nn.backbone import _sha
texts = lc_env.all_texts(range(32))
g = torch.Generator().manual_seed(0)
cache = {_sha(t): torch.randn(12288, generator=g).to(torch.float16) for t in texts}
torch.save({"cache": cache, "meta": {"d_sem": 12288, "n_taps": 3, "d_latent": 768, "info": {"fake": True}}}, "fake/emb_cache.pt")
r = random.Random(0)
prior = {f: {lc_items.action_spec(op, a).action_id: {"prior": r.gauss(0, 1)} for op, a in lc_env.all_actions()} for f in lc_env.FEATURE_NAMES}
json.dump({"prior": prior}, open("fake/prior.json", "w"))
print(len(texts))
