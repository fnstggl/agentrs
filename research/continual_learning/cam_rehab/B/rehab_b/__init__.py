"""REHAB-B: CAM Live learning rehabilitation components (research copy only; nothing here is deployed).

Modules
    camsim         research copy of CAM Live's learning stack built on the audit probe's CamBaseline, with every
                   parameter-writing pathway CAM Live has (frequent AdamW update, per-decision run_providers steps,
                   consequence head-only refresh with its own AdamW, meta-learner functional write of policy head +
                   trunk, KindNormaliser running statistics, EMA target network, fast Bayesian state, warm start,
                   promotion rollback) and a controlled vector world whose ground truth only the evaluator reads.
    operator       the unified transactional learning operator (snapshot -> propose -> validate -> commit/rollback,
                   audit log, bypass detection).
    evidence       target classification (verified / bootstrapped / near-zero-information), the information measure,
                   gating and weighting strategies.
    analytic_head  float64 sufficient-statistic head over a frozen, versioned feature snapshot (Stage B).
    lineage        persistent lineage registry of capability bests + promotion gate (Stage E) and a faithful replica
                   of CAM Live's per-run promotion gate for comparison.
    persistence    full-state save/load (parameters, buffers incl. non-persistent ones, optimiser moments, RNG,
                   auxiliary learned state) for fresh-process evaluation (item 8).
"""
