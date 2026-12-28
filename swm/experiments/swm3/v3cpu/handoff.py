"""AR31-01, interoperability example: python handoff.py [write]. Synthetic rows, untrained numbers from a fixed seed, double precision, no private data and no trained weight.

Shows one anchored eight-row state of the sequential learner over relations, its frozen transform, matched continuations with 24 new rows and with replayed rows, and the fresh start from all 32 rows, and
prints what a second implementation has to reproduce (tolerance 1e-6 in double precision, 2e-3 in single). ``write`` stores the expected numbers in results/swm3/v3cpu/HANDOFF_AR31-01.json; without it
the numbers are recomputed and compared."""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]
from swm2.v3cpu import coords as CO, pins, relations as RE                                   # noqa: E402

OUT = os.path.join(pins.ROOT, "swm", "results", "swm3", "v3cpu", "HANDOFF_AR31-01.json")


def rows():
    """96 rows with six inputs; two of them make the label. numpy's PCG64 gives the same numbers everywhere"""
    r = np.random.default_rng(31)
    X = r.normal(size=(96, 6)) * [1, 5, 0.2, 1, 1, 3] + [0, 10, 0, -2, 0, 0]
    y = ((X[:, 0] * (X[:, 1] - 10) / 5 > 0.2).astype(int) + (X[:, 0] > 1)).astype(np.int64)
    return X, y


def parameters(m):
    """Every number of the learner from one stream, in the order of ``named_parameters``"""
    r = np.random.default_rng(1)
    with torch.no_grad():
        for n, p in m.named_parameters():
            z = torch.as_tensor(np.asarray(r.normal(size=tuple(p.shape)))).to(torch.float64)
            base = {"a0": -2.5, "s0": -3.0, "l0": -4.0, "part0": -0.7, "noise0": -1.0}.get(n, 0.0)
            p.copy_(base + z * (0.5 if base else 0.15))
    return m


def run(rule):
    torch.set_default_dtype(torch.float64)
    m = parameters(RE.Relations(K=3, M=2, H=8, first=3, again=2, rule=rule, D=6).double())
    X, y = rows()
    mu, sd = CO.fit(X[:8])
    Z = torch.as_tensor(np.clip((X - mu) / sd, -5, 5))[None]
    Y, k = torch.as_tensor(y)[None], torch.tensor([3])
    Q, A = Z[:, 32:], Y[:, 32:]

    def go(first, then):
        """first rows read, then chunks: forecast, beliefs, revision on all distinct rows seen -> state and losses"""
        f, trace = m.start(1), []
        R = m.rows(Z[:, :first], Y[:, :first], k)
        for t in range(m.first):
            f = m.revise(f, R, False, None, t)
        seen = first
        for c in then:
            if c == "replay":                                                                # rows known already: computation, no evidence, no belief
                for t in range(m.again):
                    f = m.revise(f, R, False, None, t)
                continue
            lp = m.forecast(f, R, Z[:, seen:c])
            s = torch.gather(lp, 3, Y[:, None, seen:c, None].expand(-1, 3, -1, 1))[..., 0].sum(2)
            f = dict(f, logw=torch.log_softmax(f["logw"] + m.tau.exp() * s, 1))
            R, seen = m.rows(Z[:, :c], Y[:, :c], k), c
            for t in range(m.again):
                f = m.revise(f, R, False, None, t)
            trace.append(dict(rows=c, log_score_of_the_new_rows=s[0].tolist(), beliefs=f["logw"][0].exp().tolist()))
        q = m.forecast(f, R, Q)
        p = torch.logsumexp(q + f["logw"][:, :, None, None], 1)
        own = torch.gather(m.left_out(f, R), 3, R["y"][:, None, :, None].expand(-1, 3, -1, 1))[..., 0]
        return dict(loss=float(-RE.right(p, A).mean()), each=(-torch.gather(q, 3, A[:, None, :, None].expand(-1, 3, -1, 1))[..., 0].mean(2))[0].tolist(), left_out=own.mean(2)[0].tolist(), beliefs=f["logw"][0].exp().tolist(), trace=trace,
                    state={q_: list(f[q_].shape) for q_ in RE.FORM + ("h", "logw")}, scales_of_hypothesis_1=f["a"][0, 0].tolist())
    out = {"active8": go(8, ()), "active32": go(8, (16, 24, 32)), "replay32": go(8, ("replay",) * 3), "restart32": go(32, ())}
    torch.set_default_dtype(torch.float32)
    return dict(transform=dict(mu=mu.tolist(), sd=sd.tolist(), clip=5.0, fitted_on="rows 1 to 8, frozen in every arm"), arms=out, parameters=sum(p.numel() for p in m.parameters()))


def same(a, b, tol=1e-6):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], tol) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y, tol) for x, y in zip(a, b))
    return abs(a - b) <= tol * max(1, abs(b)) if isinstance(a, float) and isinstance(b, (int, float)) else a == b


if __name__ == "__main__":
    pins.preflight()
    torch.set_num_threads(1)
    got = json.loads(json.dumps({r: run(r) for r in ("descent", "learned")}))
    if sys.argv[1:] == ["write"]:
        json.dump(got, open(OUT, "w"), indent=1)
    ok = same(got, json.load(open(OUT)))
    for r, g in got.items():
        print(r, {a: round(v["loss"], 6) for a, v in g["arms"].items()})
    print("REPRODUCED" if ok else "DIFFERENT")
    sys.exit(not ok)
