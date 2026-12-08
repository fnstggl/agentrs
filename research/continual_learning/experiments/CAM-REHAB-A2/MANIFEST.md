# CAM-REHAB-A2 (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `02aa0707877a5d76e3a9271fe4bf43546dc5676c8889533e4d1eeb220c486f08`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** Item 6 / Stage F: at matched decision budgets on controlled tasks with verified outcomes, which learning condition improves verified decisions: frozen, context-only (in-context proxy), retrieval-only, parametric (CAM research copy, fixed authority), combined, existing CAM (betting-test authority) and parametric knowledge at its initial state? Item 7 data: prediction accuracy and value calibration recorded at every checkpoint.

**Hypothesis.** The parametric CAM copy at fixed authority improves held-out normalised return over frozen; existing CAM (betting authority) does not differ from context-only because alpha stays ~0; param_init does not differ from frozen-with-tilt noise.

**Refutation criterion.** Parametric not better than frozen (paired difference CI includes 0 at 120 episodes) refutes the first part; cam_live differing from context-only (CI excludes 0) refutes the second.

**Git commit at registration.** `9fa12839137ed8ec22a786da9d23cc6ad1134708`

**Architecture configuration.**
```json
{
 "code_sha256": {
  "cam_rehab/A/scripts/a1_lifetime.py": "6f399b901877008b1a4aef2bb5301f9d7840c4ca35857b2c623743658b7e24b3",
  "cam_rehab/A/scripts/a2_usefulness.py": "43aeb36897690af7cc29c92568d7c80d45120c39fa54043af423304b4bfef687",
  "cam_rehab/A/scripts/a3_plasticity.py": "8dbe6ac493adc118b5f182809bc6f33e3e7e1c532446ce9f46388b60aa5197e3",
  "cam_rehab/A/scripts/a4_ablation.py": "0a648e970f4041f977aceec6e92b726d08dfc143319280edeeb6e491d9abe2af",
  "cam_rehab/A/scripts/analyze_a1.py": "abe2e29473a3c18865cb37ad8ae86730c37b815883244e6676f16da542165544",
  "cam_rehab/A/scripts/analyze_a2.py": "842cdb4445e01e63d393333d458bec742ae7542fa7f6cc260b32c4cd46ca9e1f",
  "cam_rehab/A/scripts/analyze_a3.py": "463b6c32a66fb50f1bfe70a864a598b1f0628ffa3d23b6e6cd79d9c2ff716faf",
  "cam_rehab/A/scripts/analyze_a4.py": "7526472d852c82de557005836f2fde7acd4aa2408b934af35b3fcda852ec2af1",
  "cam_rehab/A/scripts/audit_item7.py": "501c77026fead78a02058352055bc1636dd7ef561aaa4a649e460b23f57f731b",
  "cam_rehab/A/scripts/expkit.py": "1a00c45d2f296e21d8070080cdd857e612a90fa0e5af4a4e149fec585abefa0a",
  "cam_rehab/A/scripts/param_map.py": "4314d7bd93f7c7dc41c9b706f36d4d3302a4a8d81acdb7bb7ada5db15e0bd87c",
  "cam_rehab/A/scripts/register.py": "65015523263a547464d04b97379013bf4b67e0b30300d9d59483b3521ffd5df1",
  "cam_rehab/A/scripts/sanity_learnability.py": "3e8255f4b516e50927a54b51340b4f05a01a8b7cdb513bf40ef199acdec11996",
  "cam_rehab/A/scripts/test_subprocess.py": "92d0d7d1928dc10f0bdfb0f3905c2f3bd022f43f9b9fde49fd53d2959de940c5",
  "cam_rehab/common/camrehab/__init__.py": "2a0ed6b179d06ed3871946cf2a04bc60f2b2639743a08c710fd2773e695f7101",
  "cam_rehab/common/camrehab/agents.py": "d9476658ec8b31339afab50b9e092fd560777c9a4416fe745127e47f5c6f313f",
  "cam_rehab/common/camrehab/envs.py": "606257e570e329f9785c7a1a24677e35b43068b1417d77faf25c3291a74ec8f9",
  "cam_rehab/common/camrehab/harness.py": "a5896ce4db1ad69298507b6f4995f37698827f3dcd56294d2ed97e3821d89e6c",
  "cam_rehab/common/camrehab/learner.py": "a2062fda86155716aa3c9f5f6d84eacf3354e9fd8cdc1537758e85a0b924e96f",
  "cam_rehab/common/camrehab/metrics.py": "a68c525807f7f2222e56f8a9176b8fdb9fb2ac7c1cc97f47edfc73d30c28ab35",
  "cam_rehab/common/camrehab/model.py": "7351ebf574a3dcd3c9e9625c158fb30dac6520f8ec4318d71b22b2fd2f321d23",
  "cam_rehab/common/camrehab/selftest.py": "5abb689cbbc8090368f054c66e8759c16dadac743f57c8518e47f9a1c92d08be",
  "cam_rehab/common/camrehab/store.py": "7b74148b063defd94267703f6a7aecc1e1fc436e1dea65915b36a23d47063ab3"
 },
 "conditions": [
  "frozen",
  "context",
  "retrieval",
  "parametric",
  "combined",
  "cam_live",
  "param_init"
 ],
 "model": "camrehab.model.CamResearchModel(ModelConfig()) \u2014 d_model 64, 2 layers, 4 heads, d_ff 128, 4 slots, F 16, head hidden 64; CAM modules verbatim from c8db8c48a",
 "schedule": "camrehab.learner.ScheduleConfig() defaults = CAM Live values (cam_rehab/A/SYMBOLS.md \u00a73)",
 "selection": "LCL rule with RestartBetting tests (predict/lcl.py verbatim), probe 0.1, experiment 0.15"
}
```

**Environment configuration.**
```json
{
 "cpu": "taskset 102, 1 torch / BLAS thread",
 "env": "camrehab.envs.Evaluator: clr.worlds.WorldFamily(n_state 4, n_action 2, n_mech 8, leak 0.15, noise 0.02), directional-threshold objectives, 6 proposals, horizon 6, verification lag 2, sealed evaluator in the parent process, learner in a separate spawned process",
 "protocol": "one informative family per seed (family index = seed), 120 learning episodes; evaluations at 0/30/60/90/120 episodes: 48 sealed held-out episodes (common random numbers) + 48 sealed prediction states"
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
 "evaluator_streams": "8_000_000 + seed",
 "sealed": 0
}
```

**Resource budget.**
```json
{
 "cpu": "1 CPU (102)",
 "estimate": "~8 min per seed"
}
```

**Dependencies.**
```json
{
 "cam_live_copy": "cam_rehab/common/camlive_c8db8c48a (PROVENANCE.json)",
 "numpy": "2.5.4",
 "python": "3.12.16",
 "scipy": "1.18.1",
 "torch": "2.14.1+cpu"
}
```

**Training command.** `CAMREHAB_CPU=102 taskset -c 102 python cam_rehab/A/scripts/a2_usefulness.py --seeds 0,1,2,3,4`

**Evaluation command.** `python cam_rehab/A/scripts/analyze_a2.py`

**Expected outputs.**
- results/cam_rehab/A/CAM-REHAB-A2/<condition>/seed<k>/result.json
- results/cam_rehab/A/CAM-REHAB-A2/summary.json

**Status at registration.** registered

**Deviations.** 
- PROTOCOL §3 sealed seeds: the evaluator's private random streams are derived from a fixed formula in the experiment script (listed under seeds.evaluator_streams), not from a salt outside the repository; the learner process never receives them or any truth.
- code is not committed at registration (only the coordinator commits); code_sha256 under architecture identifies it
