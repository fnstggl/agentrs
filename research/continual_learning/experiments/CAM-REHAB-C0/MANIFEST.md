# CAM-REHAB-C0 (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `da92498c050643befce7035f96b03491aa5d70ea53e77df0d4f4b90151896792`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** SYN-MECH §7 Stage C0 (pre-registered there): do the typed state fields of the REHAB-C tasks show sparse in-degree AND recurring mechanism versions when measured label-free on the public transition stream? If not, VMWM degenerates to Stage B on that task and its `mech` arms are not run there.

**Hypothesis.** [HYP] Passes on `recurring` only (the only task with recurring regimes); fails on markov, delayed, silent_rare (stationary mechanisms) and on labworld (one non-recurring change; count variables).

**Refutation criterion.** Decision rule (fixed here): instrument = RES-E MechLearner(6 inputs [obs 4, executed proposal 2] -> 4 outputs [observation change], default MechConfig, seed = dev seed), stream = REHAB-A's uniform `frozen` policy through each task's 120-episode learning schedule, family label withheld. sparse := every output's confirmed (else live) versions have <= 3 non-self parents; recurring := MechLearner switch count >= 1 (re-activation of a stored version) AND some output has >= 2 confirmed versions. A task PASSES iff sparse AND recurring in >= 2 of the 3 dev seeds. The hypothesis is refuted for a task whose outcome differs from the prediction.

**Git commit at registration.** `55e4f66e46958af0f87e95fa5f0ecf5e9ad0e13a`

**Architecture configuration.**
```json
{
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
  "cam_rehab/C/rehab_c/agents_c.py": "f85731f4ed036f0256e989e9361cf73051561c41e055cf0844f9aafebd9d4c7e",
  "cam_rehab/C/rehab_c/harness_c.py": "bc942af9e498c26f5381379030cd9d941738702e044bbbf937203198b08f7a26",
  "cam_rehab/C/rehab_c/labtask.py": "73361e6024431d630ee4b93d3a5232f4a5a04c702ba03d5c6a8ac03e9f6ed06b",
  "cam_rehab/C/rehab_c/mechgate.py": "62e75f8cce895dc6d532efe7465bb52c78710c7f7beb24c40f27441fc454d392",
  "cam_rehab/C/rehab_c/rehab.py": "a242e43bbeefa30880ad0c68c2e34e34679c65cf61b007a1049a3335e5571694",
  "cam_rehab/C/rehab_c/rex.py": "d26cb837705a5f7b6311eee56ca6e8f98c2625511b1cbb8178624474bc16991c",
  "cam_rehab/C/rehab_c/tasks.py": "8b71fe67b7a6ac496f9deb4a28598472dd4568de83f00b0b78478ec165d94dfb",
  "cam_rehab/C/scripts/c0_gate.py": "3cd83420ba0b00971f2d1affcd5f3312f340d271dbcf938fa233c361e2bd915c",
  "cam_rehab/C/scripts/ckit.py": "121e72b354dd7c57fd643cbf01c3b9f1aa70910f0278bc2654433bed17ad7673",
  "cam_rehab/C/scripts/register.py": "43122d48ec2ecb8a495c2fb7fea79a08705c29c78bf860aebcad74b658e531d2",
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
 "instrument": "clr.mech.learner.MechLearner (read-only import)",
 "statistic": "per output: confirmed versions, parent sets, non-self in-degree, activations; switch / spawn counts; ground truth (true parents, regime schedule) reported alongside from the evaluator"
}
```

**Environment configuration.**
```json
{
 "cpu": "taskset 100-103, 1 thread",
 "tasks": {
  "delayed": "action effects delayed by one decision (clr.worlds delay 1), verification lag 4",
  "labworld": "CAM's LabWorld through CAM's contracts (ActionSpec, LabVerifier-signed outcome measurements): typed count quantities, exponential outcome delays 1 h - 3 days, delayed dependency (unlock), noisy TV, LabWorld's own mechanism change (change_at_s: w -> -w) for the second half of the learning stream; 10 decisions per episode every 6 h, 6 proposals from LabWorld's tool menu, objective 30 adopters (LabConfig default) by the deadline; evaluation on both mechanisms (24 + 24 sealed episodes)",
  "markov": "REHAB-A informative task (camrehab.envs), one task family per seed, verification lag 2",
  "recurring": "silent recurring regimes R0 R1 R0 R1 (blocks of 30 episodes): R1 reverses every action's effect; same public label; evaluation on both regimes (24 + 24 sealed episodes)",
  "silent_rare": "60 episodes of unreachable objectives (every verified outcome 0), then 60 episodes of reachable distant objectives with a rare binary verified outcome (random policy success 0.06-0.19 on dev seeds 0-5); evaluation on the reachable objectives"
 }
}
```

**Seeds.**
```json
{
 "dev": [
  0,
  1,
  2
 ],
 "evaluator_streams": "9_100_000 + seed; family offset = seed",
 "sealed": 0
}
```

**Resource budget.**
```json
{
 "cpu": "1 CPU",
 "estimate": "< 1 min per task and seed"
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

**Training command.** `taskset -c 100 python cam_rehab/C/scripts/c0_gate.py`

**Evaluation command.** `(same script; summary in results/cam_rehab/C/CAM-REHAB-C0/summary.json)`

**Expected outputs.**
- results/cam_rehab/C/CAM-REHAB-C0/<task>/seed<k>/result.json
- results/cam_rehab/C/CAM-REHAB-C0/summary.json

**Status at registration.** registered

**Deviations.** 
- PROTOCOL §3 sealed seeds: the evaluator's private streams derive from a fixed formula in the experiment script (seeds.evaluator_streams); the learner process never receives them or any truth.
- Code is not committed at registration (only the coordinator commits); architecture.code_sha256 identifies it.
- Coordinator instructions received before registration (after ADV-CAM R4): family label withheld from every learner (constant public label 'task'); LabWorld (CAM's diagnostics/world.py at c8db8c48a, byte-identical copy) added as a test bed; stretch-of-zeros / rare-binary condition added (task silent_rare); kNN retrieval and REX-CAM in every item-10 comparison; >= 20 seeds for the decisive comparisons; mech_gated arm; VMWM write paths in the operator. All are part of this registered design (not amendments).
