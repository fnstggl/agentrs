"""One decoder for everybody who says what value an unknown operation has (R000067, F115).

A donor's readout gives every row a curve per label: log probability of the label if the operation had the value u, on a fixed grid of u. A hypothesis is a value for every row. What it says about a label must not depend on who had the hypothesis:
the same grid, only labels that occur, every hypothesis normalised after reading between the grid points, then mixed, then one floor.
  said     values -> log probabilities of the labels, for one hypothesis at a time
  mixed    hypotheses with log weights -> log probabilities of the labels
  losses   the score of a mixture on the questions
  paired   a second hand's reading of per-problem losses: mean difference with a 95% interval over blocks
Torch in, torch out, any device, precision of the input."""
import math

import torch

FLOOR = 1e-4


def between(curves, v, low=-4., high=4.):
    """curves [.., grid], v [..] -> the curve at v, linear between its points"""
    n = curves.shape[-1]
    z = (v.clamp(low, high) - low) * (n - 1) / (high - low)
    i = z.detach().long().clamp(max=n - 2)
    a = curves.gather(-1, i[..., None])[..., 0]
    return a + (z - i) * (curves.gather(-1, i[..., None] + 1)[..., 0] - a)


def said(curves, v, classes):
    """curves [.., labels, grid], v [..] one hypothesis a row, classes [.., labels] which labels occur -> [.., labels], sums to one over the labels that occur"""
    p = between(curves, v[..., None].expand(curves.shape[:-1]))
    return torch.log_softmax(p.masked_fill(~classes.expand_as(p), -math.inf), -1)


def mixed(logp, logw=None):
    """logp [hypotheses, rows, labels], logw [hypotheses] -> [rows, labels]"""
    n = len(logp)
    w = torch.full((n,), -math.log(n), dtype=logp.dtype, device=logp.device) if logw is None else torch.log_softmax(logw, 0)
    return torch.logsumexp(logp + w[:, None, None], 0)


def losses(curves, V, y, classes, logw=None, floor=FLOOR):
    """V [hypotheses, rows]: values; curves [rows, labels, grid]; y [rows]; classes [labels] -> loss of every row"""
    p = mixed(said(curves[None].expand(len(V), -1, -1, -1), V, classes), logw)
    return -p.gather(-1, y[:, None].long())[:, 0].clamp(min=math.log(floor))


def paired(rows, a, b, blocks=16):
    """rows: [{"problem": i, "arm": name, "loss": x}] of one kind and one number of labels, every problem once an arm; -> gain of ``a`` over ``b`` (positive: ``a`` is better) as [mean, low, high] over consecutive blocks of problems"""
    from . import revise as RV
    at = {}
    for r in rows:
        if r["arm"] in (a, b):
            if (r["arm"], r["problem"]) in at:
                raise ValueError(f"twice: {r['arm']} problem {r['problem']}")
            at[r["arm"], r["problem"]] = float(r["loss"])
    P = sorted({p for _, p in at})
    if len(at) != 2 * len(P) or len(P) % blocks:
        raise ValueError(f"{len(at)} losses for {len(P)} problems in {blocks} blocks")
    d = [at[b, p] - at[a, p] for p in P]
    if not all(map(math.isfinite, d)):
        raise ValueError("a loss is not finite")
    n = len(P) // blocks
    return RV.interval([sum(d[i:i + n]) / n for i in range(0, len(P), n)])
