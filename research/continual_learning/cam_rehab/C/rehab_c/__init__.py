"""REHAB-C: CAM Live learning rehabilitation, phase 2 (research copy only; nothing here is deployed or imports live CAM).

Modules
    tasks      controlled decision tasks on REHAB-A's sealed evaluator where history / recurrence / delay matter
               (markov = REHAB-A's informative task; recurring = silent recurring regimes; delayed = delayed action
               effects + longer verification lag; sparse = REHAB-A's live-like regime)
    rehab      the "rehabilitated CAM" research variant: REHAB-A's faithful copy with REHAB-B's learning operator
               governing every write path (parameters, betting state, anchors, RNGs, new state), information-gated
               updates, a versioned float64 analytic head on a frozen feature snapshot, and a lineage promotion gate
               (on top of CAM's own gate). The authority logic (betting test) is CAM's, unchanged.
    rex        REX-CAM, SYN-SIMPLE §7's minimal CAM learner at research scale (frozen inputs, replay-trained encoder with
               a gated deployed snapshot, exact versioned ridge readouts, REX-C context library), under CAM's
               unchanged betting authority
    agents_c   condition factory (cam_live / cam_frozen with an evaluation-only "param_init" policy, rehab variants,
               rex, references) and resource accounting
    harness_c  learner process separation (as camrehab.harness, with this factory)
    mechgate   SYN-MECH §7 Stage C0 gate (sparse in-degree and recurring mechanism versions) measured on the learner's
               public transition stream with RES-E's MechLearner as the instrument
"""
