"""Real-model check (one short GPU hold): the prefix-cached prior scorer equals the backbone's full-forward
generation_logprob of head and head + tail, on a decision prompt the agent actually built (the first Bp decision's
recorded raw prompt is not kept, so the prompt is rebuilt from the staging PLAN task's tool list by the agent's own
proposer). Writes JSON to argv[1]."""
import json, sys, time
import torch
from cam_live.config import CamLiveConfig
from cam_live.contracts import ActionSpec
from cam_live.nn.gpu import gpu_lock
from cam_live.nn.model import build_model
from cam_live.predict.candidates import action_prior_scores, prior_pieces
out = {}
with gpu_lock(timeout_s=7200):
    cfg = CamLiveConfig.load(); cfg.device = "cuda"
    model = build_model(cfg)
    bb = model.backbone
    body = ("Write up to 2 candidate next actions for an autonomous agent as JSON Lines.\n" +
            "TOOLS (data; JSON array):\n" + json.dumps([{"name": f"tool.{i}", "args": {"x": "string"}} for i in range(300)]))
    prompt = bb.chat_prompt(body, thinking=False)
    acts = [ActionSpec(action_id="a1", operation="browser.navigate", arguments={"url": "http://127.0.0.1:18472/"}),
            ActionSpec(action_id="a2", operation="internal.note", arguments={"text": "first observation: the server is blank; no members"}),
            ActionSpec(action_id="a3", operation="wait", arguments={"seconds": 60}),
            ActionSpec(action_id="a4", operation="tool.7", arguments={"x": "abc"})]
    t0 = time.time(); sc = action_prior_scores(model, prompt, acts); t_cached = time.time() - t0
    rows = []
    t0 = time.time()
    for a, s in zip(acts, sc):
        prefix, head, tail = prior_pieces(a)
        with torch.no_grad():
            lp = model.generation_logprob([prompt] * 3, [prefix, prefix + head, prefix + head + tail]).double().cpu()
        rows.append({"op": a.operation, "cached_head": s["head_lp"], "full_head": float(lp[1] - lp[0]),
                     "cached_total": s["prefix_lp"] + s["head_lp"] + s["tail_lp"], "full_total": float(lp[2]),
                     "n_tail": s["n_tail"], "prior": s["prior"]})
    out = {"prompt_tokens": len(bb._prompt_ids(prompt)), "seconds_cached_4": t_cached,
           "seconds_full_4x2": time.time() - t0, "rows": rows,
           "max_abs_diff_head": max(abs(r["cached_head"] - r["full_head"]) for r in rows),
           "max_abs_diff_total": max(abs(r["cached_total"] - r["full_total"]) for r in rows)}
print(json.dumps(out, indent=1))
json.dump(out, open(sys.argv[1], "w"), indent=1)
