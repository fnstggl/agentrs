import sys, time, math, torch
sys.path.insert(0, "src")
from cam_live.nn import fast
from cam_live.contracts import OutcomeKind as K
F64 = torch.float64
mu, cov = torch.zeros(5, dtype=F64), torch.eye(5, dtype=F64)
phi = torch.ones(5, dtype=F64) / 5 ** 0.5
cases = [("count 0 @1e15", K.COUNT, 0.0, dict(exposure=1e15)), ("count 0 @1e9", K.COUNT, 0.0, dict(exposure=1e9)),
         ("count 3 @1e7", K.COUNT, 3.0, dict(exposure=1e7)), ("count 1e15 @1", K.COUNT, 1e15, {}),
         ("count 5 @1e-12", K.COUNT, 5.0, dict(exposure=1e-12)), ("count 0 @0", K.COUNT, 0.0, dict(exposure=0.0)),
         ("tte cens 1y", K.TIME_TO_EVENT, 3.15e7, dict(censored=True)), ("tte event 1e-9", K.TIME_TO_EVENT, 1e-9, {}),
         ("bin 0/1e6", K.BINARY, 0.0, dict(exposure=1e6)), ("bin 1e9/1e9", K.BINARY, 1e9, dict(exposure=1e9)),
         ("bin 1/1", K.BINARY, 1.0, {}), ("bin 0/1", K.BINARY, 0.0, {}), ("count 4 @2", K.COUNT, 4.0, dict(exposure=2.0))]
for s2 in (1.0, 100.0):
    for name, kind, y, kw in cases:
        m, c, info = fast.glm_update(mu, cov * s2, phi, y, kind, **kw)
        print(f"s={s2:5} {name:16s} eta={float(info['eta']):+.6f} iters={int(info['newton_iters'])} conv={bool(info['converged'])}")
# timing of online_nll (training path) old-style vs now
g = torch.Generator().manual_seed(0)
B, T, Fd = 64, 32, 16
phi = torch.randn(B, T, Fd, generator=g, dtype=F64); phi = phi / phi.norm(dim=-1, keepdim=True)
y = torch.poisson(torch.full((B, T), 3.0, dtype=F64), generator=g)
pr = fast.FastPrior(Fd)
t0 = time.time()
for _ in range(3):
    nll = fast.online_nll(pr.prior(K.COUNT), phi, y, K.COUNT)
    nll.sum().backward()
print("online_nll count B64 T32 F16 fwd+bwd s/call", round((time.time() - t0) / 3, 3))
