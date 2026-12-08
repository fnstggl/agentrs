# CAM-REHAB-A1 (v1) — registered manifest

Machine-readable twin: `manifest.json` (canonical sha256 `ae0336f7342d537c899f4af2a1f7cf5d061eea519ab360e3c5246bc331a06921`). Registered with `python -m clr.evalx.registry register`; status lives in `experiments/REGISTRY.jsonl`.

**Question.** Does the faithful CPU-sized research copy of CAM Live's learning stack reproduce the audit's failure modes on controlled tasks: (a) near-zero-information per-decision LCL steps dominating summed core step length and belief probe drift, (b) degradation across warm starts that the promotion gate does not see (first promotion of every run has no baseline), (c) learned-policy authority alpha ~ 0, plus weight-spectrum decline and random-walk displacement across runs?

**Hypothesis.** In the sparse (live-like, unattainable objective) regime (a) and (c) reproduce: LCL per-decision steps carry > 50 % of summed experiential step length with a weight-change / gradient-norm ratio > 10x that of matured steps, and alpha = 0 in > 90 % of decisions. In the informative regime (b) reproduces: at least one run-start promotion is granted while the independent evaluator measures a drop of an earlier family's learned-policy normalised return or verified-outcome AUROC below its historical best.

**Refutation criterion.** (a) refuted if the LCL share of summed experiential step length is <= 50 % in the sparse arm (mean over seeds, 95 % CI excluding 50 %); (b) refuted if no run-start promotion coincides with an independently measured drop > 0.1 normalised return (or > 0.05 AUROC) on an earlier family; (c) refuted if alpha > 0 in > 50 % of sparse-arm decisions.

**Git commit at registration.** `9fa12839137ed8ec22a786da9d23cc6ad1134708`

**Architecture configuration.**
```json
{
 "code_sha256": {
  "cam_rehab/A/scripts/a1_lifetime.py": "6f399b901877008b1a4aef2bb5301f9d7840c4ca35857b2c623743658b7e24b3",
  "cam_rehab/A/scripts/expkit.py": "7b3e71a6b32607731e0f0706199adf8adbfda545e43a5e7c81199d1c75f37300",
  "cam_rehab/A/scripts/register.py": "65015523263a547464d04b97379013bf4b67e0b30300d9d59483b3521ffd5df1",
  "cam_rehab/A/scripts/sanity_learnability.py": "3e8255f4b516e50927a54b51340b4f05a01a8b7cdb513bf40ef199acdec11996",
  "cam_rehab/A/scripts/test_subprocess.py": "92d0d7d1928dc10f0bdfb0f3905c2f3bd022f43f9b9fde49fd53d2959de940c5",
  "cam_rehab/common/camrehab/__init__.py": "2a0ed6b179d06ed3871946cf2a04bc60f2b2639743a08c710fd2773e695f7101",
  "cam_rehab/common/camrehab/agents.py": "199537552c99eb3d77a82e87ac87d66780cae11eb526a4d958e34afd9f7db8ff",
  "cam_rehab/common/camrehab/envs.py": "606257e570e329f9785c7a1a24677e35b43068b1417d77faf25c3291a74ec8f9",
  "cam_rehab/common/camrehab/harness.py": "a5896ce4db1ad69298507b6f4995f37698827f3dcd56294d2ed97e3821d89e6c",
  "cam_rehab/common/camrehab/learner.py": "a2062fda86155716aa3c9f5f6d84eacf3354e9fd8cdc1537758e85a0b924e96f",
  "cam_rehab/common/camrehab/metrics.py": "a68c525807f7f2222e56f8a9176b8fdb9fb2ac7c1cc97f47edfc73d30c28ab35",
  "cam_rehab/common/camrehab/model.py": "7351ebf574a3dcd3c9e9625c158fb30dac6520f8ec4318d71b22b2fd2f321d23",
  "cam_rehab/common/camrehab/selftest.py": "5abb689cbbc8090368f054c66e8759c16dadac743f57c8518e47f9a1c92d08be",
  "cam_rehab/common/camrehab/store.py": "7b74148b063defd94267703f6a7aecc1e1fc436e1dea65915b36a23d47063ab3"
 },
 "condition": "cam_live (faithful: betting-test authority)",
 "model": "camrehab.model.CamResearchModel(ModelConfig()) \u2014 d_model 64, 2 layers, 4 heads, d_ff 128, 4 slots, F 16, head hidden 64; CAM modules verbatim from c8db8c48a",
 "schedule": "camrehab.learner.ScheduleConfig() defaults = CAM Live values (cam_rehab/A/SYMBOLS.md \u00a73)",
 "selection": "LCL rule with RestartBetting tests (predict/lcl.py verbatim), probe 0.1, experiment 0.15"
}
```

**Environment configuration.**
```json
{
 "arms": {
  "informative": "regime informative, 8 runs x 40 episodes, families A,B,C,D,A,B,C,D",
  "sparse": "regime sparse (tau beyond the state clip: success impossible, 'new' = success), 8 runs x 24 episodes, 4 families cycled"
 },
 "cpu": "taskset 102, 1 torch / BLAS thread",
 "env": "camrehab.envs.Evaluator: clr.worlds.WorldFamily(n_state 4, n_action 2, n_mech 8, leak 0.15, noise 0.02), directional-threshold objectives, 6 proposals, horizon 6, verification lag 2, sealed evaluator in the parent process, learner in a separate spawned process",
 "independent_eval": "after every run, on all 4 families: 32 sealed held-out episodes with the ordinary and the learned (full-authority) policy, 48 sealed prediction states"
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
 "evaluator_streams": "7_000_000 + 1000*seed + arm (hash recorded per cell)",
 "sealed": 0
}
```

**Resource budget.**
```json
{
 "cpu": "1 CPU (102)",
 "estimate": "~6 min per cell, 6 cells"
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

**Training command.** `CAMREHAB_CPU=102 taskset -c 102 python cam_rehab/A/scripts/a1_lifetime.py --seeds 0,1,2 --arms sparse,informative`

**Evaluation command.** `python cam_rehab/A/scripts/analyze_a1.py`

**Expected outputs.**
- results/cam_rehab/A/CAM-REHAB-A1/<arm>/seed<k>/{result.json,logs/updates.jsonl,logs/promotions.jsonl,logs/decisions.jsonl,agent_final.pt,DONE.json}
- results/cam_rehab/A/CAM-REHAB-A1/summary.json

**Status at registration.** registered

**Deviations.** 
- PROTOCOL §3 sealed seeds: the evaluator's private random streams are derived from a fixed formula in the experiment script (listed under seeds.evaluator_streams), not from a salt outside the repository; the learner process never receives them or any truth.
- code is not committed at registration (only the coordinator commits); code_sha256 under architecture identifies it
