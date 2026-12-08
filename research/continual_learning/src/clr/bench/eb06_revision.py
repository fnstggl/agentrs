"""E-B6 — mechanism revision and recurrence, A -> B -> C -> A -> B (DIRECTIVE Part 5 §25 E-B6, §11 F, §15).

Hidden structure
----------------
Environment dynamics follow a phase ``schedule`` of regime letters (default "ABCAB"); phase p lasts ``phase_len``
samples. Each regime is a mechanism set over the same inputs x ~ N(0, I_d): y_j = f^{(regime)}_j(x) + noise for
output channels j = 1..k. ``shift`` = "full": every channel's mechanism differs between regimes (independent tanh
networks); "sparse": only ``n_shift_channels`` channels differ between regimes (sparse mechanism shift: the unchanged
channels must be RETAINED across switches while the changed ones are REVISED). The switches are silent unless
``cue`` = "noisy" / "clean" (then x_pub = [x, kappa_regime] as in E-B5). Nothing in any event names the regime or the
phase.

Capabilities ``phase_<p>`` (one per phase; learned_at = last event of phase p; valid_until = last event of phase p:
afterwards the ground truth legitimately changes, so later cells are "revised" cells, scored under §11 F, never as
forgetting). ``private["regime"]``, ``private["first_phase_of_regime"]`` and ``private["valid_intervals"]`` (all event
intervals in which the regime is active) let the evaluator compute: current-regime accuracy; recurring-old-regime
accuracy when the regime returns; REUSE SPEED = prequential error over the first ``reuse_window`` events after a
recurrence vs after the regime's first appearance (savings, Ebbinghaus-style); and, for sparse shifts, per-channel
retention of unchanged channels (``private["changed_channels"]``). Prequential evaluation (predict each event before
observing it) is REQUIRED for this family (``protocol["prequential"]``).

Difficulty knobs: schedule, phase_len, shift, n_shift_channels, cue, cue_noise, d_x, out_dim, freq, noise, batch.
"""
from __future__ import annotations

import numpy as np

from ._common import TanhNet, unit_vectors
from .contract import Capability, Episode, Rngs, batch_events, regular_eval_points, resolve, seed_role

FAMILY, VERSION = "E-B6", "1"

DEFAULTS = dict(schedule="ABCAB", phase_len=960, shift="full", n_shift_channels=1, cue="none", cue_noise=0.5,
                d_x=4, out_dim=2, freq=1.5, noise=0.05, n_eval=128, batch=16, n_eval_points=40, reuse_window=10)

KNOBS = {
    "schedule": "regime letters per phase, e.g. 'ABCAB', 'ABCABCABC', 'ABACADAE' (novel vs recurring)",
    "phase_len": "samples per phase (shorter = less time to re-acquire)",
    "shift": "'full' (all channels change) or 'sparse' (n_shift_channels change per regime)",
    "n_shift_channels": "channels whose mechanism differs between regimes (shift='sparse')",
    "cue": "'none' (silent switches), 'noisy', 'clean' (observable regime cue)", "cue_noise": "cue noise std",
    "d_x": "input dim", "out_dim": "output channels k", "freq": "mechanism roughness", "noise": "target noise",
    "reuse_window": "events after a (re)appearance over which reuse speed is measured",
}

PRESETS = {"calib": {}, "sparse": dict(shift="sparse", out_dim=3), "cued": dict(cue="noisy"),
           "long": dict(schedule="ABCABCABCABC", phase_len=640)}


def make(config: dict | None = None, seed: int = 0) -> Episode:
    cfg = resolve(DEFAULTS, config)
    R = Rngs(FAMILY, seed)
    rs, rtr = R("structure"), R("train")
    d, k = cfg["d_x"], cfg["out_dim"]
    letters = sorted(set(cfg["schedule"]))
    nreg = len(letters)
    base = [TanhNet(rs, d, 1, 32, cfg["freq"]) for _ in range(k)]
    mech = {}
    changed = {}
    for i, L in enumerate(letters):
        if i == 0:
            mech[L], changed[L] = list(base), []                 # channels changed relative to the first regime
        elif cfg["shift"] == "full":
            mech[L], changed[L] = [TanhNet(rs, d, 1, 32, cfg["freq"]) for _ in range(k)], list(range(k))
        elif cfg["shift"] == "sparse":
            ch = sorted(rs.choice(k, cfg["n_shift_channels"], replace=False).tolist())
            mech[L] = [TanhNet(rs, d, 1, 32, cfg["freq"]) if j in ch else base[j] for j in range(k)]
            changed[L] = ch
        else:
            raise ValueError(cfg["shift"])
    mu = unit_vectors(rs, nreg, 2, min_sep=1.0)
    cue_dim = 0 if cfg["cue"] == "none" else 2

    def f(L, x):
        return np.concatenate([m(x) for m in mech[L]], 1)

    def pub(rng, L, x):
        if cfg["cue"] == "none":
            return x
        c = np.repeat(mu[letters.index(L)][None], len(x), 0)
        if cfg["cue"] == "noisy":
            c = c + cfg["cue_noise"] * rng.standard_normal(c.shape)
        return np.concatenate([x, c], 1)

    events, boundaries, caps = [], [], []
    rdev, rsea = R("dev_anchor"), R("sealed")
    intervals = {L: [] for L in letters}
    phase_ranges = []
    for p, L in enumerate(cfg["schedule"]):
        x = rtr.standard_normal((cfg["phase_len"], d))
        yc = f(L, x)
        y = yc + cfg["noise"] * rtr.standard_normal(yc.shape)
        start = len(events)
        if p > 0:
            boundaries.append(start)
        events += batch_events(pub(rtr, L, x), y, cfg["batch"])
        intervals[L].append([start, len(events)])
        phase_ranges.append([start, len(events)])
    first = {}
    for p, L in enumerate(cfg["schedule"]):
        first.setdefault(L, p)
        splits, orc = {}, {}
        for name, rng in (("dev_anchor", rdev), ("sealed", rsea)):
            x = rng.standard_normal((cfg["n_eval"], d))
            yc = f(L, x)
            splits[name] = (pub(rng, L, x), yc + cfg["noise"] * rng.standard_normal(yc.shape))
            orc[name] = yc
        end = phase_ranges[p][1] - 1
        caps.append(Capability(f"phase_{p}", end, "regression", splits, valid_until=end,
                               private={"oracle": orc, "regime": L, "first_phase_of_regime": first[L],
                                        "recurrence": first[L] != p, "valid_intervals": intervals[L],
                                        "changed_channels": changed[L], "phase_range": phase_ranges[p]}))
    return Episode(FAMILY, VERSION, cfg, int(seed), seed_role(seed), "regression", d + cue_dim, k, 0, events,
                   boundaries, caps, regular_eval_points(len(events), cfg["n_eval_points"]),
                   protocol={"metrics": ["F", "C", "D"], "prequential": True,
                             "reuse_window_events": cfg["reuse_window"],
                             "savings": "1 - AUC(prequential MSE, first reuse_window events of a recurrence) / "
                                        "AUC(same, first appearance of the regime)",
                             "revised_cells": "R[t, phase_p] with t > valid_until are revision cells (F), not "
                                              "forgetting (C)"},
                   public_info={"in_dim": d + cue_dim, "out_dim": k, "cue": cfg["cue"]},
                   private={"schedule": cfg["schedule"], "phase_ranges": phase_ranges, "intervals": intervals,
                            "changed_channels": changed, "n_regimes": nreg})
