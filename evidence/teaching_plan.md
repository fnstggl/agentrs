# Does a better optimizer teach a better optimizer?

Prospective development study on the evidence branch. Training inputs are the public full purchase traces from the earlier stopping study. Those traces are now development data. Evaluation uses fresh histories, seed 3124000 + 3000 i for i from 0 through 11. No held-out packet or human answers. The [source](../swm/src/swm2/v3gpu/selfteach.py) defines the update function and [the driver](teaching_study.py) defines the data splits. Frozen parameter digests, including the final stopping rules, are in teaching_lock.json. A mismatch aborts the evaluation.

## What changes

The same 97-parameter network can update a recipient policy, a new editor or a copy of itself. Given each coordinate's weight, normalized gradient, momentum, scale and agreement statistics, it adds a signed nonlinear residual to an Adam-style step. The loss integrates the probabilities of stopping at each of nine possible times times the actual query error after a fresh readout and a price of .003 per additional response. This price is an experimental preference. It does not include processor time.

An editor practices by teaching a fresh recipient over five gradient steps, then receiving a gradient from a different history through its own teaching updates. Inner gradient values are detached, leaving the direct derivative through every update. Every practice step uses a new recipient. Start with 40 ordinary teacher steps for I0. In each of three subsequent generations, freeze the parent as optimizer and let it update a copy of itself for 20 steps. Compare with continuing students taught by frozen I0 and by an ordinary optimizer. All lineages use identical examples, starting students, moment resets, model capacity, gradient calls, generation boundaries and memory. Generation one must match for self and I0 teacher. Keep every generation including failures. The editor learns a numerical update rule. The outer objective, inheritance and the available parameterization are engineered.

## Separation and tests

Use only the six original practice histories to develop the editors and feature normalization. The first six former evaluation histories train new editors. The last six train recipient policies. Use four paired lineage seeds. For each frozen snapshot directly teach a fresh policy, then separately teach a fresh editor for ten steps and let that editor teach another policy starting from the same parameters. Recipients are linear and one-hidden-layer policies. Only linear policies enter editor practice. All recipient training uses identical five batches for each paired comparison.

Each of 12 new histories has two paired nested tasks under related and changed perturbations, four recipients in all. The new live investigator uses the soft coarse-to-fine search, whose internals and worlds differ from the older stopping archive. The initial eight rows, up to eight purchases and 96 grading inputs are disjoint. The choice of row conditional on continuing is unchanged by stopping. This allows exact prefix replay of alternative stops, including their implied fit counts. Run a separate live child of generation three on each recipient, rotating lineage starts across histories and policy architecture across nests. Check the full sequence of its signals, chosen rows and fresh losses against the corresponding truncated prefix. Other arms are counterfactuals. Costs for generating the common trajectories are development costs. Do not ascribe those costs to independent live use of each arm.

Primary measure is error plus purchase price, with separate error, additional responses and search fits. For both architectures require the child of the third descendant to beat the child of generation two, both equally practised controls, I0 and ordinary optimizer across every start and with positive paired lower bounds over the 12 histories. Report 5,000 paired history resamples of mean differences averaged over starts. Require a change of decisions. Compare versus skipping the extra generation entirely and versus constant and variance policies. Report direct scores separately. A successful direct training rule does not establish improved ability to create the next trainer. One simulator, a preset update language and no matched human group preclude broad claims.

```sh
python evidence/test_teacher.py
python evidence/teaching_study.py freeze > /tmp/teaching_check.json
python evidence/teaching_study.py {0..11} > teach_panel.jsonl
python evidence/teaching_study.py read teach_panel.jsonl
```
