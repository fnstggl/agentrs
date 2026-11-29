"""EU: does the semantic content channel (Qwen3-4B bf16 states, mean-pooled, standardised, cached fp16, fixed
projection) distinguish an action item's outcome suffix ("=> ok/none" vs "=> denied/resource_limit")? Content-channel
cosine of the same rendering with different outcomes vs different renderings of the same operation vs different
operations; and the fp16 storage error."""
import collections, glob, json, os, pickle, sys
import torch
sys.path.insert(0, os.path.dirname(__file__))
from eu_common import build
from cam_live.config import CamLiveConfig
from cam_live.contracts import ExperienceItem
cfg = CamLiveConfig.load(); cfg.device = "cpu"
model = build(cfg, sys.argv[1], "cpu")
tok = model.exp.tokenizer
items = {}
for p in sorted(glob.glob("ds/live_*.pkl")):
    d = pickle.load(open(p, "rb"))
    for it in d["items"].values():
        if it["kind"] in ("action", "failure") and " => " in it["text"]:
            items[it["text"]] = it
by_render = collections.defaultdict(dict)
for t in items:
    r, _, st = t.rpartition(" => ")
    by_render[r][st] = t
texts = sorted(items)
def content(ts):
    its = [[ExperienceItem(kind="action", text=t, ts=0.0, ref=str(i))] for i, t in enumerate(ts)]
    b = tok.collate(its)
    with torch.no_grad():
        return tok.content(model._semantic(b, False), b["has_text"])[:, 0]
C = content(texts); idx = {t: i for i, t in enumerate(texts)}
Cn = torch.nn.functional.normalize(C, dim=-1)
same_render = [float(Cn[idx[a]] @ Cn[idx[b]]) for r, m in by_render.items() if len(m) > 1
               for a in m.values() for b in m.values() if a < b]
op = lambda t: t.split("(")[0]
same_op, diff_op = [], []
for i in range(len(texts)):
    for j in range(i + 1, len(texts)):
        if texts[i].rpartition(" => ")[0] == texts[j].rpartition(" => ")[0]:
            continue
        (same_op if op(texts[i]) == op(texts[j]) else diff_op).append(float(Cn[i] @ Cn[j]))
q = lambda v: {"n": len(v), "median": sorted(v)[len(v)//2] if v else None, "min": min(v) if v else None, "max": max(v) if v else None}
out = {"cos_same_rendering_different_outcome": q(same_render), "cos_different_rendering_same_operation": q(same_op),
       "cos_different_operation": q(diff_op), "n_items": len(texts)}
print(json.dumps(out, indent=1))
json.dump(out, open("out/precision.json", "w"), indent=1)
