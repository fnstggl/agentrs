"""F148 (R000099): recomputing a block in the backward pass must give the gradients of keeping it, for every block, tied and untied; a planted wrong block must be seen. On the processor, single precision."""
import copy
import sys
import types

import torch

from swm2.v3gpu import reviser as RE


def batch(B=3, n=16, seed=1):
    g = torch.Generator().manual_seed(seed)
    X = 1 + 4 * torch.rand(B, n, 14, generator=g)
    y, d = torch.randint(0, 3, (B, n), generator=g), torch.tensor([5, 7, 9])[:B]
    held = torch.zeros(B, 8, RE.L, dtype=torch.long)
    held[:, :, :3] = torch.tensor([20, 21, 11])                                              # x0 x1 *
    t = torch.randn(B, 8, n, generator=g)
    lo, hi, lp = t - .5, t + .7, -torch.rand(B, 8, n, generator=g)
    p = torch.zeros(B, RE.L, dtype=torch.long)
    p[:, :5] = torch.tensor([20, 22, 9, 21, 12])                                             # (x0 + x2) / x1
    return (X, y, d, held, t, lo, hi, lp, torch.ones(B, 8, dtype=torch.bool)), p, d


def net(tied, seed=0):
    torch.manual_seed(seed)
    m = RE.Reviser(w=192, grid=96, slots=8, blocks=4, hand=96, turns=2, tied=tied)
    with torch.no_grad():
        for q in m.parameters():                                                             # no output starts at zero
            if q.ndim > 1 and float(q.abs().sum()) == 0:
                q.normal_(std=.05)
    return m.train()


def one_step(m, light):
    m.light = light
    a, p, d = batch()
    l, w = m.lesson(m(*a), p, d)
    loss = (l * w).sum() / w.sum()
    loss.backward()
    grads = {k: q.grad.clone() for k, q in m.named_parameters() if q.grad is not None}
    torch.optim.SGD(m.parameters(), lr=.1).step()
    return float(loss.detach()), grads, {k: q.detach().clone() for k, q in m.named_parameters()}


def apart(A, B):
    return [k for k in A if not torch.allclose(A[k], B[k], atol=1e-6, rtol=1e-5)]


def check(tied, module=RE):
    m = net(tied)
    other = copy.deepcopy(m)
    if module is not RE:                                                                     # the same weights run by another program text
        for name in ("grid", "forward"):
            setattr(other, name, types.MethodType(getattr(module.Reviser, name), other))
    a, b = one_step(m, False), one_step(other, True)
    assert abs(a[0] - b[0]) < 1e-6 and a[1].keys() == b[1].keys()
    return apart(a[1], b[1]), apart(a[2], b[2]), len(a[1])


def test_tied():
    g, w, n = check(True)
    assert not g and not w and n > 60


def test_untied():
    g, w, n = check(False)
    assert not g and not w and n > 90


def test_a_wrong_block_is_seen():
    m, bad = net(True), None
    other = copy.deepcopy(m)
    bad = RE.checkpoint
    try:
        last = {}

        def wrong(f, x, use_reentrant=False):                                                # what the fault did: the first pass is right, the recomputation uses the modules of a later block
            last[f.__qualname__] = f                                                         # blocks over rows and blocks over slots each have their own last one
            state = dict(first=True)

            def g(x):
                h = f if state["first"] else last[f.__qualname__]
                state["first"] = False
                return h(x)
            return bad(g, x, use_reentrant=use_reentrant)
        RE.checkpoint = wrong
        a, b = one_step(m, False), one_step(other, True)
    finally:
        RE.checkpoint = bad
    assert abs(a[0] - b[0]) < 1e-6 and apart(a[1], b[1])


if __name__ == "__main__":
    for tied in (True, False):
        print("tied" if tied else "untied", "gradients apart, weights apart, compared:", *(len(v) if isinstance(v, list) else v for v in check(tied)))
    if len(sys.argv) > 1:                                                                    # an older text of the program
        import importlib.util
        spec = importlib.util.spec_from_file_location("swm2.v3gpu.older", sys.argv[1])
        old = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(old)
        old.Reviser.light = True
        for tied in (True, False):
            g, w, n = check(tied, old)
            print("older text,", "tied" if tied else "untied", "gradients apart", len(g), "of", n, g[:4])
    test_a_wrong_block_is_seen()
    print("a planted wrong block is seen")
