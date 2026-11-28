import random, sys, torch, json
torch.set_num_threads(4)
from cam_live.nn import context_probe as cp
from cam_live.nn.api import GROUP_EXPERIENTIAL, GROUP_HEADS
from cam_live.contracts import ExperienceItem, ItemKind
scale, lr, steps, n_items, lag = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); CH = sys.argv[6] if len(sys.argv) > 6 else "text"
model, heads = cp.build(scale, 0, max_context=128 if n_items > 48 else 0)
rng = random.Random(1)
params = [p for g in (GROUP_EXPERIENTIAL, GROUP_HEADS) for p in model.param_groups()[g] if p.requires_grad]
opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
named0 = {n: p.detach().clone() for n, p in model.exp.named_parameters()}
def probe_texts():
    texts = [f"the calibration code is {cp.WORDS[k]}" for k in range(4)]
    items = [[ExperienceItem(kind=ItemKind.OBSERVATION, text=t, ts=1e9, ref="c")] for t in texts]
    with torch.no_grad():
        tok = model.tokenize(items)
        sem = model._semantic(model._to_device(model.exp.tokenizer.collate(items)), False)
        content = model.exp.tokenizer.content(sem, torch.ones(4, 1, dtype=torch.bool, device=sem.device))
    x = tok.x[:, 0]
    d = lambda v: float((v[0] - v[1]).norm() / v[0].norm())
    return {"sem_rel_diff": d(sem[:, 0]), "content_rel_diff": d(content[:, 0]), "token_rel_diff": d(x)}
print("before", probe_texts(), cp.sensitivity(model, random.Random(5), n_items, lag, CH, n=8, heads=heads))
for step in range(steps):
    data = [cp.make_sample(rng, n_items, lag, channel=CH) for _ in range(16)]
    loss, _, _ = cp._forward(model, heads, [c for c, _, _ in data], [y for _, y, _ in data], update_scaler=True)
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
model.eval()
print("after", probe_texts(), cp.sensitivity(model, random.Random(5), n_items, lag, CH, n=8, heads=heads))
ch = sorted(((float((p.detach() - named0[n]).norm() / (named0[n].norm() + 1e-12)), n) for n, p in model.exp.named_parameters()), reverse=True)[:12]
print("largest relative parameter changes:", [(n, round(v, 3)) for v, n in ch])
tok = model.exp.tokenizer
print("content_norm weight rms", float(tok.content_norm.weight.pow(2).mean().sqrt()) if tok.content_norm.weight is not None else None)
# norms of the paths that carry context into b
core = model.exp.core
for n in ("blocks.0.attn.out.weight", "blocks.5.attn.out.weight", "blocks.0.attn.qkv.weight", "write_attn.out.weight", "state_read.weight", "direct.weight", "gate_cand.bias"):
    try:
        p = dict(core.named_parameters())[n]; p0 = named0["core." + n]
        print(n, "norm", round(float(p0.norm()), 4), "->", round(float(p.detach().norm()), 4))
    except KeyError:
        pass
t = model.exp.tokenizer
for n in ("value_gain", "value_out.weight", "sem_proj.0.weight", "sem_proj.weight", "content_norm.weight"):
    try:
        p = dict(t.named_parameters())[n]; p0 = named0["tokenizer." + n]
        print("tokenizer", n, round(float(p0.norm()), 4), "->", round(float(p.detach().norm()), 4))
    except KeyError:
        pass
