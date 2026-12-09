"""Declared tuning grids (EVAL-P5, registered with the R5-TUNE manifests before any tuning run).

R5-DEC-1 (reviews/R5/DECISIONS.md): every arm — baselines and candidates alike — gets EXACTLY 8 hyper-parameter
configurations, searched on dev seeds only, with the selection rule declared in the manifest before any sealed run.
R5-DEC-2: per-family choices (e.g. VCEN's query mode) are ordinary hyper-parameters inside the 8. Size knobs are NOT
tuned (byte rule, sizing.py). Hyper-parameters not listed are the library defaults. Candidate grids (REX, VCEN) follow
their implementers' READY files (REX: design §5 grid; VCEN: D_rf x b0, plus query_mode per R5-DEC-2); mech varies
RES-E's own detector / threshold / feature-width settings around its frozen configuration (which is configuration 0).
"""
from __future__ import annotations

import itertools


def _prod(**axes) -> list[dict]:
    keys = list(axes)
    return [dict(zip(keys, v)) for v in itertools.product(*[axes[k] for k in keys])]


GRIDS: dict[str, list[dict]] = {
    "replay": _prod(lr=[1e-3, 3e-3], steps_per_batch=[1, 4], replay_batch=[0, 64]),
    "derpp": [{"lr": lr, "alpha": a, "beta": b, "steps_per_batch": s}
              for lr in (1e-3, 3e-3) for a, b in ((0.1, 0.5), (0.3, 1.0)) for s in (1, 4)],
    "ridge": _prod(lam=[1e-3, 1e-1, 1.0, 10.0], scale=[1.0, 0.5]),
    "ridge_disc": _prod(gamma=[0.99, 0.995, 0.998, 0.999], lam=[1e-1, 10.0]),
    "knn": [{"k": k} for k in (1, 2, 3, 5, 7, 10, 15, 20)],
    "hashmap": [{"sig_bits": b} for b in (8, 10, 12, 14, 16, 20, 24, 28)],
    "fresh": _prod(lr=[3e-4, 1e-3, 3e-3, 1e-2], steps_per_batch=[1, 4]),
    "joint": _prod(lr=[1e-3, 3e-3], joint_epochs=[2, 5], joint_batch=[0, 64]),
    "mech": [{}] + [{"detector": d, "tau_new": t, "n_rff": n}
                    for d, t, n in itertools.product(("glr", "bocpd"), (8.0, 12.0), (64, 128))
                    if (d, t, n) != ("glr", 12.0, 128)],
    # candidates (implemented by IMPL-A; READY files of src/clr/candidates/{rex,vcen})
    "rex0": _prod(lr=[1e-3, 3e-3], lam_phi=[0.1, 10.0], steps=[1, 4]),
    "rexc": _prod(lr=[1e-3, 3e-3], lam_phi=[0.1, 10.0], steps=[1, 4]),
    "v0p": _prod(D_rf=[128, 256], b0=[1e-6, 1e-2], query_mode=["independent", "stream"]),
    "v1": _prod(D_rf=[128, 256], b0=[1e-6, 1e-2], query_mode=["independent", "stream"]),
    "v0p_schema": _prod(D_rf=[128, 256], b0=[1e-6, 1e-2], query_mode=["independent", "stream"]),
    "v1_schema": _prod(D_rf=[128, 256], b0=[1e-6, 1e-2], query_mode=["independent", "stream"]),
}
N_CONFIGS = 8
assert all(len(g) == N_CONFIGS and len({repr(sorted(c.items())) for c in g}) == N_CONFIGS for g in GRIDS.values())
