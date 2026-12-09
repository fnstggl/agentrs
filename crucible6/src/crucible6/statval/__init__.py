"""WS-STAT: empirical size validation of the discovery statistics under layout-level dependence (C6-SCI-3).

EVALUATOR-SIDE, DEVELOPMENT DATA. Pre-specification: docs/STAT_C6SCI3.md (committed before any run).

* `bank`: real rollouts on a 512-world reference bank per Family A type, through WS-DX's DiscVerifier / ControllerArm
  / replay machinery (imported, never re-implemented), stored per (world, episode, agent).
* `rule`: the DISC_D3 decision assembled from per-(seed, world) tables exactly as DiscVerifier.verify assembles it
  (verifier.compare, disc_verifier.vanish_test, verifier._intervention_summary imported); tested equal to
  DiscVerifier.verify on real world sets.
* `models`: candidate models built from the bank's real outcomes, their exact population truths and the boundary.
* `evaluate`: subsampled 32-world banks through the rule; resumable, atomic chunks.
* `report`: rates with Clopper-Pearson intervals, the pre-specified classification and the per-type verdict.

Nothing here is a learner input; nothing is returned to a learner.
"""
