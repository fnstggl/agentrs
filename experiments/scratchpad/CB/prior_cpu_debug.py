import traceback, torch, time
from cam_live.config import CamLiveConfig
from cam_live.contracts import ActionSpec
from cam_live.nn.model import build_model
from cam_live.predict.candidates import action_prior_scores
torch.set_num_threads(4)
cfg = CamLiveConfig.load(); cfg.device = "cpu"
t0 = time.time(); model = build_model(cfg); print("load", time.time() - t0, flush=True)
bb = model.backbone
prompt = bb.chat_prompt("List one next action as JSON.", thinking=False)
acts = [ActionSpec(action_id="a1", operation="wait", arguments={"seconds": 5})]
b = torch.zeros(1, model.cfg.core.d_model if hasattr(model.cfg, "core") else 768)
try:
    print(action_prior_scores(model, prompt, acts))
except Exception:
    traceback.print_exc()
try:
    import inspect
    print(inspect.signature(bb.bridge.memory))
except Exception:
    traceback.print_exc()
