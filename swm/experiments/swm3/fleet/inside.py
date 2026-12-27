"""What did practice invent when it wrote update functions? (follows parts.py) Development only, condition home, pool ``develop``; fits are made on pool ``near``. Nothing is learned here.
 without ...    one input of the function is cut (its column of weights is zero)
 linear         the output is replaced by the linear function of the five inputs that fits it best, fitted anew for every researcher, step, length, depth and tensor
 one linear     the same with a single linear function (five weights and an offset) per researcher for all steps, lengths, depths and tensors
Both are linear READOUTS: the memory they read is still written by the researcher's own nonlinear function (R000018/F55). With ``stateless=1`` both are fitted again without the memory, and while
they are judged the written function is never called and no memory is kept; the 12 numbers are still written by the researcher, from what it sees on the new path.
RULES, fixed before the run. An input MATTERS if cutting it costs at least 0.005, interval above 0. The function IS LINEAR IN EFFECT if ``linear`` keeps more than half of what the function
is worth (whole against no function; interval of the difference to half above 0); it is ONE FIXED FORMULA if ``one linear`` does. If ``linear`` keeps less than half (interval below 0), the
nonlinearity is what practice found. Intervals: crossed, researchers and blocks of problems.
python inside.py TAG [n=32] [stateless=1]"""
import json
import sys
import time

import numpy as np
import torch
from parts import ADDS, D
from why import AT_ONCE, B, conditions, cross, judged
from why import blocks as in_blocks

from swm2.fleet import engine as F, pool as PO, records as RD

INPUTS = ("gradient", "momentum", "memory", "weight", "second moment")
ARMS = ("whole", "no function", *(f"without {k}" for k in INPUTS), "linear", "one linear")
STATELESS = ("whole", "no function", "linear, no memory", "one linear, no memory")


def cut(who, columns):
    def f(x, h=None):
        z, h = who(x, h)
        z = z.clone()
        z[..., columns] = 0.0
        return z, h
    f.early = who.early
    return f


def seen(g, mh, vh, a, P, scale, s):
    """The five inputs as ``apply_written`` makes them, and a one [G, N, 6]."""
    r = torch.sqrt(vh)
    return torch.stack([g / r, mh / r, s, P / (scale + 1e-3), 0.3 * (torch.log(vh) - a), torch.ones_like(g)], -1)


class Linear:
    """Inside: every application of a written function is either written down (sums of squares per call, researcher and tensor) or replaced by its linear fit. Calls are counted, so the n-th
    call of a fitting run and the n-th of a judging run are the same step of the same setting; both must have the same settings in the same order."""

    def __init__(self, R, fits=None, stateless=False):
        self.R, self.fits, self.n, self.sums, self.stateless = R, fits, 0, [], stateless

    def __enter__(self):
        self.usual, F.apply_written = F.apply_written, self
        return self

    def __exit__(self, *a):
        F.apply_written = self.usual

    def __call__(self, x, size, spread, g, mh, vh, a, P, scale, s):
        o, new = (None, s) if self.stateless else self.usual(x, size, spread, g, mh, vh, a, P, scale, s)
        f, sizes = seen(g, mh, vh, a, P, scale, s), list(size)
        if self.fits is None:
            both, out = torch.cat([f, o[..., None]], -1).to(torch.float64), []
            for q in both.split(sizes, 1):
                q = q.reshape(self.R, -1, 7)
                out.append(q.transpose(1, 2) @ q)
            self.sums.append(torch.stack(out, 1))                                            # [researchers, tensors, 7, 7]
        else:
            w = self.fits[self.n] if isinstance(self.fits, list) else self.fits[:, None].expand(-1, len(sizes), -1)
            w = w.to(f.dtype).repeat_interleave(len(f) // self.R, 0)
            o = torch.cat([torch.einsum("gnk,gk->gn", q, w[:, i]) for i, q in enumerate(f.split(sizes, 1))], 1)
        self.n += 1
        return o, new


def solve(S, ridge=1e-6, without=()):
    """[..., 7, 7] sums -> [..., 6] weights; those of the inputs ``without`` are zero and the others fitted as if these inputs did not exist."""
    k = [i for i in range(6) if i not in without]
    A = S[..., k, :][..., k]
    e = torch.diag_embed(ridge * (A.diagonal(dim1=-2, dim2=-1).mean(-1, keepdim=True) + 1e-12).expand(*A.shape[:-2], len(k)))
    w = torch.zeros(*S.shape[:-2], 6, dtype=S.dtype, device=S.device)
    w[..., k] = torch.linalg.solve(A + e, S[..., k, :][..., 6:])[..., 0]
    return w


def explained(S, w):
    """Share of the output's sum of squares that the fits reproduce, everything added up."""
    left = S[..., 6, 6] - 2 * (w * S[..., :6, 6]).sum(-1) + torch.einsum("...i,...ij,...j->...", w, S[..., :6, :6], w)
    return 1 - left.sum() / S[..., 6, 6].sum()


def read(loss):
    x = {k: np.array(v) for k, v in loss.items()}
    worth = in_blocks(x["no function"] - x["whole"])
    out = {k: dict(loss=round(float(v.mean()), 4), costs=cross(in_blocks(v - x["whole"]))) for k, v in x.items() if k != "whole"}
    for k in (k for k in x if k.startswith(("linear", "one linear"))):
        d = cross(in_blocks(x["no function"] - x[k]) - worth / 2)
        out[k].update({"keeps, minus half of the worth": d, "reading": "keeps more than half" if d[1] > 0 else "keeps less than half" if d[2] < 0 else "open"})
    return dict(out, whole=round(float(x["whole"].mean()), 4))


if __name__ == "__main__":
    opt, t0 = dict(x.split("=", 1) for x in sys.argv[2:]), time.time()
    tag, home, n = sys.argv[1], conditions()[0]["home"], int(opt.get("n", 32))
    j, near, dev = json.load(open(f"{RD.RUNS}/learn_wide_{tag}.json")), PO.Pool("near"), PO.Pool("develop")
    bare = bool(opt.get("stateless"))
    arms, gone = (STATELESS, (INPUTS.index("memory"),)) if bare else (ARMS, ())
    c, W, loss, formula, share = F.Controller(j["width"], write=True), RD.load(f"learn_wide_{tag}")["P"][:n].cuda(), {k: [] for k in arms}, [], []
    for x in W.split(AT_ONCE // 2 + 2):
        w = c.bind(x, None if j["rows"][0][0] else F.sight([False] * len(x), c.nf, "cuda"))
        go = lambda who, pool, name: judged(who, home, pool, ["common"] * len(x), B, name)
        with Linear(len(x)) as L:
            go(w, near, "inside fit")
        fine = [solve(S, without=gone) for S in L.sums]
        S = torch.stack([S.sum(1) for S in L.sums]).sum(0)
        one = solve(S, without=gone)
        formula.append(one.cpu())
        share.append([float(sum(explained(a, b) * a[..., 6, 6].sum() for a, b in zip(L.sums, fine)) / sum(a[..., 6, 6].sum() for a in L.sums)), float(explained(S, one))])
        for k in arms:
            if k.startswith(("linear", "one linear")):
                with Linear(len(x), fine if k.startswith("linear") else one, stateless=bare):
                    r = go(w, dev, "why")
            else:
                r = go(w if k == "whole" else cut(w, ADDS) if k == "no function" else cut(w, [D + h * F.SEES + INPUTS.index(k[8:]) for h in range(F.HID)]), dev, "why")
            loss[k] += r.round(5).tolist()
        print(len(loss["whole"]), json.dumps(read(loss)) if len(loss["whole"]) > 1 else "", "explained", np.round(share, 3).tolist(), round(time.time() - t0), "s", flush=True)
        RD.save(f"inside_{tag}" + "_stateless" * bare, dict(tag=tag, seeds=[r[2] for r in j["rows"]][:len(loss["whole"])], loss=loss, reading=read(loss), inputs=[*INPUTS, "offset"], one_formula=torch.cat(formula).tolist(), explained=share,
                                      updates=F.MADE[0], complete=len(loss["whole"]) == n))
