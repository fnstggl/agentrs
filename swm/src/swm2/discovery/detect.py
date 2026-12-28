"""Detectors for fake learning. They read plain measurements, so the same functions judge the real learners and the deliberately broken ones in ``broken.py``.

Thresholds were fixed on 2026-12-25 before any neural learner was measured with them. Changing one is a change of an acceptance test and must be written to PROTOCOL.md.
"""
from __future__ import annotations

import numpy as np

SHARE = 0.25            # at least this share of the gain has to disappear when the evidence is made wrong
DROP = 0.10             # drop of accuracy (or of the share of the gain) that counts as reliance on a cue or on memorised worlds
SAME = 1e-9


def boot(x, n=2000, seed=0, by=None):
    """Mean and 95% interval; ``by`` = cluster labels (families, seeds) resampled as wholes."""
    x = np.asarray(x, float)
    r = np.random.default_rng(seed)
    if by is not None:
        by = np.asarray(by)
        u = np.unique(by)
        m = np.array([x[by == k].mean() for k in u])
        b = m[r.integers(0, len(u), (n, len(u)))].mean(1)
        return float(m.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))
    b = x[r.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def evidence(correct, none, wrong: dict):
    """Per-world errors (lower is better). Learning from evidence = correct beats none, and the gain is lost when outcomes are wrong."""
    gain = boot(np.asarray(none) - np.asarray(correct))
    out = {"gain": gain, "learns": gain[1] > 0, "flags": []}
    if gain[1] <= 0:
        out["flags"].append("ignores_observations")
        return out
    for k, w in wrong.items():
        lost = (np.mean(w) - np.mean(correct)) / gain[0]
        out["lost_" + k] = float(lost)
        if lost < SHARE:
            out["flags"].append("gain_without_correct_evidence")
    out["flags"] = sorted(set(out["flags"]))
    return out


def state_change(norms):
    """Size of the belief change after every observation, per world and step."""
    n = np.asarray(norms, float)
    return {"mean_change": float(n.mean()), "flags": ["updater_never_changes_state"] if n.max() <= SAME else []}


def shortcut(familiar, randomised, reversed_):
    """Accuracies per world or per seed with the cue as in training, independent of the law, and reversed."""
    a, b, c = (float(np.mean(v)) for v in (familiar, randomised, reversed_))
    return {"familiar": a, "randomised": b, "reversed": c, "flags": ["relies_on_irrelevant_cue"] if a - b > DROP or a - c > DROP else []}


def memorised(seen, fresh, none):
    """Errors on training worlds, on fresh worlds of the same law, and with no evidence (all: lower is better)."""
    g1, g2 = np.mean(none) - np.mean(seen), np.mean(none) - np.mean(fresh)
    share = float(g2 / g1) if g1 > 0 else 1.0
    return {"share_of_gain_on_fresh_worlds": share, "flags": ["retrieves_memorised_answers"] if share < 0.5 else []}


def delayed(accuracy_end, best_fixed, optimal, first_is_scan):
    """End accuracy of a two-step chooser against the best sequence that never looks at what it learned."""
    a = float(np.mean(accuracy_end))
    half = best_fixed + 0.5 * (optimal - best_fixed)
    return {"accuracy": a, "first_is_scan": float(np.mean(first_is_scan)), "flags": ["values_only_immediate_reward"] if a < half else []}


def improver(parent_digest, child_digest, gain, gain_at_equal_compute):
    """``gain``: child minus parent per fresh world; ``gain_at_equal_compute``: the same when the parent may spend what the child spent."""
    g, e = boot(gain), boot(gain_at_equal_compute)
    f = []
    if parent_digest == child_digest or np.abs(np.asarray(gain)).max() <= SAME:
        f.append("copies_its_parent")
    elif g[1] > 0 and e[1] <= 0:
        f.append("gain_is_extra_compute")
    return {"gain": g, "gain_at_equal_compute": e, "improves": g[1] > 0 and e[1] > 0, "flags": f}
