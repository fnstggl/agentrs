# CAM-REHAB-VC2 — REX-CAM Level 6 on fresh seeds; fresh-process persistence spot check (REHAB-C-VERIFY)

Registered before any VC2 cell ran (machine manifest `manifest.json`, registry `../CAM-REHAB-VC/REGISTRY.jsonl`).
(a) REX-CAM (builder code) on fresh seeds 100-119 x {delayed, recurring, markov}, paired with CAM-REHAB-VC1's kNN
retrieval cells (same sealed episodes). Level 6 iff rex - rex(readouts reset) and rex - retrieval both have 95 %
t-CIs above 0 (normalised return primary, raw return secondary), per task and policy (ordinary / learned).
Motivation: on REHAB-C's own seeds rex / learned / delayed misses Level 6 by 0.001 in normalised return but passes in
raw return. (b) Claim 5 spot check on 3 cells: (iii) traced evaluation, (v) archive deleted, (vi) a separate OS process
loads the saved state into a new agent and re-runs the same evaluations on the unpickled post-training evaluator;
(vi-b) the same with the kNN context / retrieval memories emptied (attribution).
