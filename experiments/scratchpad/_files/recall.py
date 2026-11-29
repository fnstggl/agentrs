import sys, time; sys.path.insert(0, "cam_live/src")
import torch
from cam_live.config import CamLiveConfig
from cam_live.contracts import ExperienceItem, ItemKind, Quantity
from cam_live.nn.model import build_model

def run(seed=0, steps=300, n_cls=4, n_steps=8, B=32, lr=3e-3):
    torch.manual_seed(seed)
    cfg = CamLiveConfig.debug(); cfg.seed = seed
    m = build_model(cfg)
    head = torch.nn.Linear(m.d_model, n_cls)
    params = m.param_groups()["experiential"] + list(head.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    g = torch.Generator().manual_seed(seed)
    sym = [ExperienceItem(kind=ItemKind.OBSERVATION, text=f"symbol {'abcdefgh'[k]}", quantities=[Quantity("code", float(k))]) for k in range(n_cls)]
    dis = [ExperienceItem(kind=ItemKind.EVENT, text=f"distractor {w}") for w in ("red", "green", "blue", "tall", "short", "round")]
    def episode(B):
        y = torch.randint(0, n_cls, (B,), generator=g)
        state = None
        for t in range(n_steps):
            ctx = []
            for b in range(B):
                it = sym[int(y[b])] if t == 0 else dis[int(torch.randint(0, len(dis), (1,), generator=g))]
                ctx.append([ExperienceItem(kind=it.kind, text=it.text, ts=1000.0 + 60.0 * t, quantities=it.quantities)])
            out = m.core_forward(m.tokenize(ctx), state)
            state = out.state
        return head(out.b), y
    t0 = time.time()
    for i in range(steps):
        logits, y = episode(B)
        loss = torch.nn.functional.cross_entropy(logits, y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if i % 50 == 0: print(i, round(float(loss), 3), round(time.time() - t0, 1), flush=True)
    with torch.no_grad():
        logits, y = episode(256)
    acc = float((logits.argmax(-1) == y).float().mean())
    print("seed", seed, "acc", acc, "time", round(time.time() - t0, 1))
for s in (0, 1, 2):
    run(s, steps=int(sys.argv[1]) if len(sys.argv) > 1 else 300)
