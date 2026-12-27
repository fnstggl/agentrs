"""Scientific verdicts, recomputed from records. Filled in before the freeze; see ``EXPERIMENT_CONTRACT.json`` for the thresholds."""
from __future__ import annotations

JUDGES = {}


def judge(name, spec):
    f = JUDGES.get(spec.get("judge", name))
    if f is None:
        return {"status": "NOT TESTED", "why": "no rule for this claim"}
    return f(spec)


def verdict(ci, margin, adequate=True):
    """ci = [mean, low, high] of a gain. Supported: the whole interval above ``margin``; unsupported: the interval below it (or no gain larger than the margin possible); otherwise, or if training was still
    improving, inconclusive."""
    m, lo, hi = ci
    if lo > margin:
        return "SUPPORTED"
    if not adequate:
        return "INCONCLUSIVE"
    return "UNSUPPORTED" if hi < margin or hi <= 0 else "INCONCLUSIVE"
