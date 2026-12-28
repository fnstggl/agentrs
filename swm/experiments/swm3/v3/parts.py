"""Which part of the trunk delays reading? One change at a time towards the plain transformer, on the full mixture, 128 rows, one stage."""
import sys
sys.argv, args = [sys.argv[0]], sys.argv[1:]
exec(open(__file__.replace("parts.py", "easy.py")).read())
class Slim(nn.Module):
    """opts: letters. s slots, g gate, r two passes of 4 shared blocks (else 8 once), t the trunk's row encoder, l questions only in the last pass, d three sizes of row sets instead of 128"""
    def __init__(s, opts, d=384):
        super().__init__(); s.o = opts
        s.x = nn.Sequential(nn.Linear(32, d), nn.SiLU(), nn.Linear(d, d)); s.y = nn.Embedding(4, d)
        if "t" in opts: s.rows = WS.Rows(d, 128)
        if "s" in opts: s.slots = nn.Parameter(torch.randn(64, d))
        s.net = nn.ModuleList(WS.Block(d, 6) for _ in range(4 if "r" in opts else 8)); s.gate = WS.Gate(d); s.out = nn.Linear(d, 4)
    def forward(s, X, y, on, Q, classes):
        o = s.o
        e, q = (s.rows(X, y), s.rows(Q)) if "t" in o else (s.x(X[..., :4].flatten(2)) + s.y(y), s.x(Q[..., :4].flatten(2)))
        if "s" in o:
            e = torch.cat([s.slots[None].expand(len(X), -1, -1), e], 1); on = torch.cat([on.new_ones(len(X), 64), on], 1)
        for p in range(2):
            z = e
            for b in (s.net if "r" in o else s.net[4 * p:4 * p + 4]):
                if not ("l" in o and p == 0): q = b(q, z, on)
                z = b(z, None, on)
            e = s.gate(e, z) if "g" in o else z
        return torch.log_softmax(s.out(WS.norm(q)).float().masked_fill(~classes[:, None], -1e9), -1)
import random
def go(opts, steps, lr=4e-4, B=128):
    torch.manual_seed(0); m = Slim(opts).cuda(); par = list(m.parameters()); o = torch.optim.AdamW(par, lr=lr, betas=(.9, .98), weight_decay=.02, fused=True); h = []; t = time.time()
    for s in range(steps):
        for g in o.param_groups: g["lr"] = lr * min(1, (s + 1) / 100)
        n = random.Random(s).choice((8, 32, 128)) if "d" in opts else 128
        key, w, env, judge = T.problems(f"easy all {s}", B, fams["all"], q=64)
        X, y, on = env.rows(torch.full((B,), n, device="cuda"))
        with torch.autocast("cuda", torch.bfloat16): p = m(X, y, on, judge.X, env.classes)
        l = -p.gather(2, judge.y[..., None]).mean(); o.zero_grad(); l.backward(); nn.utils.clip_grad_norm_([q for q in par if q.grad is not None], 1.); o.step()
        if n == 128: h.append((l - torch.log(env.k.float()).mean()).detach())
        if s % 200 == 199: print(opts or "-", s + 1, round(float(torch.stack(h[-60 if "d" not in opts else -30:]).mean()), 4), round(time.time() - t), "s", flush=True)
for a in args:
    k, n = a.split(":"); go(k.replace("-", ""), int(n))
