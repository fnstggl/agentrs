# CAM-REHAB-C1 (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `bc6368b5366f416381c10f70988d53a1bb3216ad897c488f26173fb2c6c34f75`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** Part 6 items 6 and 10, Part 5 §30 Stage F: at matched decision budgets on controlled tasks where history / recurrence / delay matter, and on CAM's LabWorld, which learning conditions improve verified held-out returns: original frozen CAM, existing learned CAM, the rehabilitated CAM with its new learner disabled / enabled, with episodic retrieval disabled, with parametric knowledge replaced by its initial state, kNN retrieval, REX-CAM (SYN-SIMPLE §7 six-arm comparison as registered there) and, on tasks passing CAM-REHAB-C0, VMWM's mech / mech_gated?

**Hypothesis.** [HYP] H1 cam_live (learned) > cam_frozen on markov at the full-authority policy (replicates A2). H2 rehab_off = cam_live within +-0.10 normalised return (operator, information gate and lineage gate change parameters / promotions, not decisions, in informative regimes). H3 rehab - rehab with parametric knowledge at its initial state > 0 (CI excluding 0) at the learned policy on markov. H4 on recurring and delayed, cam_live's learned policy beats retrieval (the core's history integration matters where REHAB-A's tasks did not need it). REX (SYN-SIMPLE §7, verbatim): (iii) - (ii) >= 0 held-out decision success; (iii) - (iv) > 0 with CI excluding 0; (v) = (iii) and (vi) = (iii) bitwise. VMWM (SYN-MECH §7.5) where C0 passed: mech >= cam_live + 0.25 and >= parametric + 0.15 normalised return; mech_reset loses >= 0.20 (REHAB-A's `parametric` is not run: cam_live's full-authority learned policy stands in for it, a recorded deviation). ADV-CAM §5 criteria reported alongside: mech - max(REX-CAM, retrieval) >= 0.15 with CI > 0 on LabWorld and on a REHAB-A world; executed actions changed by mech_gated counted.

**Refutation criterion.** Paired over seeds (same sealed episodes), mean and 95 % t-interval. H1 refuted if the CI of cam_live(learned) - cam_frozen on markov at 120 episodes includes or is below 0; H2 holds if the CI of rehab_off - cam_live (ordinary policy) lies inside [-0.10, 0.10], is refuted if the CI excludes 0, and is inconclusive otherwise; H3 refuted if the CI of rehab(learned) - rehab(param_init) on markov includes or is below 0; H4 refuted per task if cam_live(learned) - retrieval has a CI including or below 0. REX refuted (as registered) if existing learned CAM (ii) beats REX-CAM (iii) by >= 0.05 held-out success on >= 2 of the 3 controlled tasks {markov, recurring, delayed}, or if (iii) - (iv) <= 0 (mean over the 3 tasks); evaluated on the ordinary policy (primary; the authority CAM would grant) and reported for the learned policy. VMWM refuted where run if mech - cam_live < 0.25 or mech_reset - mech > -0.20.

**Git commit at registration.** `7d8e151f58bd321e98551f0d6a97568303705fe6`

**Architecture configuration.**
```json
{
 "cam_frozen": "REHAB-A CamAgent (cam_live selection: context-proxy prior, LCL tilt, betting authority) with every parameter update disabled",
 "cam_live": "REHAB-A CamAgent, faithful schedule (existing learned CAM)",
 "code_sha256": {
  "cam_rehab/B/rehab_b/__init__.py": "b5661af2e028ad12b060d39a8727117b2a3a4c3d55a171a48d0ee6f6d21d19a9",
  "cam_rehab/B/rehab_b/adapter_a.py": "e7cdcafff2c6cf5a243e1f1ce60491f462cf92c4aa989dedf025b71d7f13d021",
  "cam_rehab/B/rehab_b/analytic_head.py": "4fce1f50613ecc3fd650ebef1e25de5cee96d766e7294db99b65ec37a11e0854",
  "cam_rehab/B/rehab_b/camsim.py": "af1b40455a56f720d35b3557fdbe29403d4b0d1af8e38f51e84c65e2d56e4899",
  "cam_rehab/B/rehab_b/evidence.py": "a48fbfcbc5281df5c8a32ee93dde94ea4ec6e07162166824030fcc2aded8695a",
  "cam_rehab/B/rehab_b/lineage.py": "1fb41de6e6f46c6b8d4b58e0a18bf70769f38f890f747e38ee35e2646b8d040e",
  "cam_rehab/B/rehab_b/operator.py": "1d339bdf18661724a3a3ed4174e720377423164360ca8f7d9f17a8f6fd694275",
  "cam_rehab/B/rehab_b/persistence.py": "27b8fd9f37c808581538a8785a2d70d1e7211292666419e208609a851ef36376",
  "cam_rehab/B/rehab_b/runutil.py": "7b8cd0180d24b7e7e9647350bccb54bc264b7faab96f0850184bd23a312f6a91",
  "cam_rehab/B/rehab_b/sim.py": "8c280653a31bad8c9ff487de0209c16c63252fed0dc996e22f2f417f11487633",
  "cam_rehab/C/rehab_c/__init__.py": "7c223859a3d266ba12c56b24f66c2e357c73de19cf9e9cc05585638bf26ae185",
  "cam_rehab/C/rehab_c/agents_c.py": "528ba69a368c1fff954735ec2feed7b1db06ca85b2207a04c70e504079db5b90",
  "cam_rehab/C/rehab_c/harness_c.py": "bc942af9e498c26f5381379030cd9d941738702e044bbbf937203198b08f7a26",
  "cam_rehab/C/rehab_c/labtask.py": "73361e6024431d630ee4b93d3a5232f4a5a04c702ba03d5c6a8ac03e9f6ed06b",
  "cam_rehab/C/rehab_c/mechagent.py": "04ab371058d701932d88e2c730ea48f27c7ab018112002afbfc46ec3c31a2172",
  "cam_rehab/C/rehab_c/mechgate.py": "62e75f8cce895dc6d532efe7465bb52c78710c7f7beb24c40f27441fc454d392",
  "cam_rehab/C/rehab_c/rehab.py": "a242e43bbeefa30880ad0c68c2e34e34679c65cf61b007a1049a3335e5571694",
  "cam_rehab/C/rehab_c/rex.py": "d26cb837705a5f7b6311eee56ca6e8f98c2625511b1cbb8178624474bc16991c",
  "cam_rehab/C/rehab_c/tasks.py": "8b71fe67b7a6ac496f9deb4a28598472dd4568de83f00b0b78478ec165d94dfb",
  "cam_rehab/C/scripts/c0_gate.py": "85311b9966a0d268fa54d583ce8cf0d9d9784d0a32c02be7073cd2abb5d823cc",
  "cam_rehab/C/scripts/c1_usefulness.py": "d646463c46bc17cf6be23e9e50f437e8081a4f863db9512f142b3c2a339af0ab",
  "cam_rehab/C/scripts/ckit.py": "121e72b354dd7c57fd643cbf01c3b9f1aa70910f0278bc2654433bed17ad7673",
  "cam_rehab/C/scripts/register.py": "00fa831f258c28221f58ef4885c214f4467e468b84c339e14a37e9445562b2d4",
  "cam_rehab/common/camrehab/__init__.py": "2a0ed6b179d06ed3871946cf2a04bc60f2b2639743a08c710fd2773e695f7101",
  "cam_rehab/common/camrehab/agents.py": "9c78d4fa6d1cdbb59eb5aa0ac9ae06c24f423e932626af0706122fb6129ab40a",
  "cam_rehab/common/camrehab/envs.py": "606257e570e329f9785c7a1a24677e35b43068b1417d77faf25c3291a74ec8f9",
  "cam_rehab/common/camrehab/harness.py": "a5896ce4db1ad69298507b6f4995f37698827f3dcd56294d2ed97e3821d89e6c",
  "cam_rehab/common/camrehab/learner.py": "a2062fda86155716aa3c9f5f6d84eacf3354e9fd8cdc1537758e85a0b924e96f",
  "cam_rehab/common/camrehab/metrics.py": "a68c525807f7f2222e56f8a9176b8fdb9fb2ac7c1cc97f47edfc73d30c28ab35",
  "cam_rehab/common/camrehab/model.py": "7351ebf574a3dcd3c9e9625c158fb30dac6520f8ec4318d71b22b2fd2f321d23",
  "cam_rehab/common/camrehab/selftest.py": "5abb689cbbc8090368f054c66e8759c16dadac743f57c8518e47f9a1c92d08be",
  "cam_rehab/common/camrehab/store.py": "7b74148b063defd94267703f6a7aecc1e1fc436e1dea65915b36a23d47063ab3"
 },
 "mech / mech_gated": "rehab_c.mechagent, run on the tasks that passed CAM-REHAB-C0 (recurring, delayed, silent_rare, labworld; known before this registration): RES-E MechLearner world model (VMWM itself is not implemented; SYN-MECH \u00a76 says to reuse RES-E's modules), particle-rollout scorer over the 6 proposals; mech = fixed authority alpha 4 (diagnostic), mech_gated = CAM's betting authority with the identification bonus only in the experiment channel (logged propensities); mech_reset = param_init policy; every write path registered with REHAB-B's operator (governed on seeds 0-4)",
 "param_init (evaluation policy)": "ordinary policy with all parametric knowledge at its initial state (network weights; analytic head prior; REX readouts W = 0), non-parametric state as trained",
 "rehab": "rehab_c.rehab: REHAB-A copy + REHAB-B operator (governed, every write path incl. betting state, anchors, RNGs, analytic head, trackers, lineage, archive; evaluation = empty write set) + information gate (tau 1e-3 nats) + versioned float64 analytic head (progress, verified return G; forgetting 1.0; re-versioned with exact backfill at granted promotions iff held-out log-lik does not drop) entering U = (2/3)(Q + P_verified + G_hat) + lineage gate added to CAM's gate; authority logic unchanged",
 "rehab_noretr": "rehab with episodic retrieval disabled (context-proxy prior replaced by uniform)",
 "rehab_off": "rehab with the analytic head maintained but not in U (new learner disabled)",
 "retrieval": "REHAB-A RetrievalAgent (kNN k = 16 over all verified decisions, tilt alpha 4)",
 "rex": "rehab_c.rex: REX-CAM (frozen 25-d public decision vector incl. last 2 transitions, psi 64 random ReLU features, encoder 25-64-64 with gated deployed snapshot, exact ridge readouts lam_x 1e-6 / lam_f 1.0, REX-C contexts with CUSUM on observation-change columns, commit gate every 50 events) under CAM's betting authority; (iv) = param_init policy; (v) = archive deleted after training; (vi) = fresh process after a hard kill + load"
}
```

**Environment configuration.**
```json
{
 "cpu": "taskset 100-103, 1 thread per process, <= 4 processes",
 "protocol": "120 learning episodes (blocks of 30; recurring R0 R1 R0 R1; silent_rare 0 0 1 1); labworld 80 episodes of 10 decisions (blocks of 20, mechanism change after 40); evaluations at 0/30/60/90/120 episodes, 48 sealed episodes (two-regime tasks 24 + 24), policies ordinary / learned / param_init; matched decision budgets: identical episode streams and objective budgets, executed decisions reported",
 "tasks": {
  "delayed": "action effects delayed by one decision (clr.worlds delay 1), verification lag 4",
  "labworld": "CAM's LabWorld through CAM's contracts (ActionSpec, LabVerifier-signed outcome measurements): typed count quantities, exponential outcome delays 1 h - 3 days, delayed dependency (unlock), noisy TV, LabWorld's own mechanism change (change_at_s: w -> -w) for the second half of the learning stream; 10 decisions per episode every 6 h, 6 proposals from LabWorld's tool menu, objective 30 adopters (LabConfig default) by the deadline; evaluation on both mechanisms (24 + 24 sealed episodes)",
  "markov": "REHAB-A informative task (camrehab.envs), one task family per seed, verification lag 2",
  "recurring": "silent recurring regimes R0 R1 R0 R1 (blocks of 30 episodes): R1 reverses every action's effect; same public label; evaluation on both regimes (24 + 24 sealed episodes)",
  "silent_rare": "60 episodes of unreachable objectives (every verified outcome 0), then 60 episodes of reachable distant objectives with a rare binary verified outcome (random policy success 0.06-0.19 on dev seeds 0-5); evaluation on the reachable objectives",
  "sparse": "REHAB-A live-like regime (objective beyond the state clip, success impossible)"
 }
}
```

**Seeds.**
```json
{
 "dev": [
  0,
  1,
  2,
  3,
  4,
  5,
  6,
  7,
  8,
  9,
  10,
  11,
  12,
  13,
  14,
  15,
  16,
  17,
  18,
  19
 ],
 "evaluator_streams": "9_200_000 + 10_000 * task_index(markov 0, recurring 1, delayed 2, silent_rare 3, labworld 4, sparse 5) + seed; family offset = seed (labworld world seed 1000 + seed); learner seed = seed",
 "sealed": 0
}
```

**Resource budget.**
```json
{
 "cpu": "4 CPUs (100-103)",
 "estimate": "~25 CPU-h for everything listed; 4 CPUs => groups run in priority order and lower-priority groups are reported only if they finish",
 "extra": "A2 cross-check: cam_live on markov with REHAB-A's exact evaluator (sealed 8_000_000 + seed, label NOT withheld), seeds 0-4, must reproduce A2's cam_live numbers bitwise",
 "priority": "decisive arms {cam_frozen, cam_live, rehab, rehab_off, rex, retrieval} (+ mech, mech_gated on C0-passing tasks) x {markov, recurring, delayed} seeds 0-9 first, then silent_rare and labworld seeds 0-9, then (after CAM-REHAB-C2) seeds 10-19 on the 3 controlled tasks; silent_rare / labworld seeds 10-19 last (optional); rehab_noretr seeds 0-4 on the 3 controlled tasks; sparse seeds 0-4 with {cam_frozen, cam_live, rex, retrieval}. Operator: rehab / rehab_off governed on seeds 0-4; seeds 5-19 ungoverned after a registered bitwise equivalence check (governed vs ungoverned, markov seeds 0-4: identical evaluation results and final weight digests); if the check fails, all rehab cells run governed and fewer seeds are reported."
}
```

**Dependencies.**
```json
{
 "cam_live_copy": "cam_rehab/common/camlive_c8db8c48a (PROVENANCE.json)",
 "imports_read_only": [
  "cam_rehab/common/camrehab (REHAB-A)",
  "cam_rehab/B/rehab_b (REHAB-B)",
  "src/clr/mech (RES-E MechLearner)"
 ],
 "labworld_copy": "cam_rehab/C/labworld_c8db8c48a (PROVENANCE.json; blob 946eba5f, byte-identical)",
 "numpy": "2.5.4",
 "python": "3.12.16",
 "scipy": "1.18.1",
 "torch": "2.14.1+cpu"
}
```

**Training command.** `REHABC_CPU=<cpu> taskset -c <cpu> python cam_rehab/C/scripts/c1_usefulness.py --lane <cpu>`

**Evaluation command.** `python cam_rehab/C/scripts/analyze_c1.py`

**Expected outputs.**
- results/cam_rehab/C/CAM-REHAB-C1/<task>/<arm>/seed<k>/result.json
- results/cam_rehab/C/CAM-REHAB-C1/summary.json

**Status at registration.** registered

**Deviations.** 
- PROTOCOL §3 sealed seeds: the evaluator's private streams derive from a fixed formula in the experiment script (seeds.evaluator_streams); the learner process never receives them or any truth.
- Code is not committed at registration (only the coordinator commits); architecture.code_sha256 identifies it.
- Coordinator instructions received before registration (after ADV-CAM R4): family label withheld from every learner (constant public label 'task'); LabWorld (CAM's diagnostics/world.py at c8db8c48a, byte-identical copy) added as a test bed; stretch-of-zeros / rare-binary condition added (task silent_rare); kNN retrieval and REX-CAM in every item-10 comparison; >= 20 seeds for the decisive comparisons; mech_gated arm; VMWM write paths in the operator. All are part of this registered design (not amendments).
