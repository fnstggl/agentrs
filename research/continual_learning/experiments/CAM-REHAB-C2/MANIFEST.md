# CAM-REHAB-C2 (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `8093336d1de46b988d913ace5262467ca2874681bd688bc449591ba49835899f`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** Part 6 / REHAB-A open item: does the existing learner's parameter drift across warm starts behave like a random walk, and does the rehabilitated variant stop it?

**Hypothesis.** [HYP] In the sparse (live-like) regime cam_live's across-warm-start increments are diffusive (random-walk-like) with no capability gain; rehab (information gate + lineage gate) reduces the across-warm-start displacement by >= 50 %. In the informative regime both drift, rehab less.

**Refutation criterion.** Per seed, theta_k = all trainable parameters at the end of run k (k = 1..8), increments D_k = theta_k - theta_{k-1} for k = 2..8 (across warm starts). Statistics: mean cosine of successive increments c; diffusion ratio R = |theta_8 - theta_1|^2 / sum_k |D_k|^2; MSD exponent b (slope of log mean |theta_{1+m} - theta_1|^2 over m = 1..6); the same on the functional output U over a fixed sealed probe set; capability slope of held-out learned-policy normalised return over runs. 'Random walk' holds iff (sparse regime, cam_live) the seed-CI of c lies within [-0.2, 0.2], the CI of R includes 1 and the CI of b includes 1; refuted otherwise (and the observed form is reported: directed if R and b exceed their CIs' upper bounds, bounded if below). 'Rehab stops it' holds iff the paired CI of rehab / cam_live across-warm-start displacement (sum_k |D_k|, k >= 2) lies below 0.5 in the sparse regime; refuted otherwise.

**Git commit at registration.** `7d8e151f58bd321e98551f0d6a97568303705fe6`

**Architecture configuration.**
```json
{
 "arms": "cam_live (faithful) and rehab (C1's rehab, operator ungoverned after C1's equivalence check, else governed)",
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
  "cam_rehab/C/scripts/c2_randomwalk.py": "ca60cdc9641d31e5ebc2edcc0611e0658ddf23e04ab630d96afca28bf14dc8e5",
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
 }
}
```

**Environment configuration.**
```json
{
 "cpu": "taskset 100-103",
 "protocol": "8 warm-started runs, 4 task families cycled (family label withheld), sparse regime 24 episodes per run, informative (markov) 30 episodes per run; after every run: weight snapshot (npz), U on 48 sealed probe states per family, held-out evaluation of all 4 families (16 sealed episodes each, ordinary + learned policy)"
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
  4
 ],
 "evaluator_streams": "9_300_000 + 1000 * regime_index + seed",
 "sealed": 0
}
```

**Resource budget.**
```json
{
 "cpu": "4 CPUs",
 "estimate": "~3 CPU-h"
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

**Training command.** `REHABC_CPU=<cpu> taskset -c <cpu> python cam_rehab/C/scripts/c2_randomwalk.py --lane <cpu>`

**Evaluation command.** `python cam_rehab/C/scripts/analyze_c2.py`

**Expected outputs.**
- results/cam_rehab/C/CAM-REHAB-C2/<regime>/<arm>/seed<k>/result.json
- results/cam_rehab/C/CAM-REHAB-C2/summary.json

**Status at registration.** registered

**Deviations.** 
- PROTOCOL §3 sealed seeds: the evaluator's private streams derive from a fixed formula in the experiment script (seeds.evaluator_streams); the learner process never receives them or any truth.
- Code is not committed at registration (only the coordinator commits); architecture.code_sha256 identifies it.
- Coordinator instructions received before registration (after ADV-CAM R4): family label withheld from every learner (constant public label 'task'); LabWorld (CAM's diagnostics/world.py at c8db8c48a, byte-identical copy) added as a test bed; stretch-of-zeros / rare-binary condition added (task silent_rare); kNN retrieval and REX-CAM in every item-10 comparison; >= 20 seeds for the decisive comparisons; mech_gated arm; VMWM write paths in the operator. All are part of this registered design (not amendments).
