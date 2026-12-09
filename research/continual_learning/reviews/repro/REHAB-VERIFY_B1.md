# REHAB-VERIFY B1: unified learning operator (governance, bypass census, rollback)

Claims checked (cam_rehab/B/RESULTS.md):
- RESULTS.md:16 "Governed CAM schedule == ungoverned schedule bitwise (334 entries, 3/3 seeds), 0 bypasses, 704
  transactions per run, 2.4x wall time [EMP-ours B1]."
- RESULTS.md:18-20 "Census of the CAM schedule with only the learner's logged path governed: six other write paths
  detected in every run (consequence refresh with its own AdamW, fast state, meta-learner write of policy head + trunk,
  EMA target, anchors, KindNormaliser writes from validation losses computed with gradients)".
- RESULTS.md:21-22 "618/618 rejected transactions restored the full state bitwise, incl. optimiser moments and step
  counts and all RNGs".

## 1. Builder-code rerun, fresh seeds 3, 4, 5 [EMP-ours, builder code]

Command (CPU 96, 1 thread; `run_b.py` only redirects `rehab_b.runutil.RESULTS` to `out/B`, no builder file edited):
`python reviews/repro/code/REHAB-VERIFY/run_b.py out/B cam_rehab/B/scripts/exp_b1_operator.py --seeds 3 4 5 --block 32`

| seed | source | governed == raw (registry digests) | entries | bypasses (governed) | transactions | overhead | stress: rejected / restored | census paths | center_belief caught |
|---|---|---|---|---|---|---|---|---|---|
| 0 | builder | yes | 334 | 0 | 704 | 2.35x | 206 / 206 | 6 | yes |
| 1 | builder | yes | 334 | 0 | 704 | 2.38x | 206 / 206 | 6 | yes |
| 2 | builder | yes | 334 | 0 | 704 | 2.38x | 206 / 206 | 6 | yes |
| 3 | **fresh** | yes | 334 | 0 | 704 | 2.48x | 206 / 206 | 6 | yes |
| 4 | **fresh** | yes | 334 | 0 | 704 | 2.37x | 206 / 206 | 6 | yes |
| 5 | **fresh** | yes | 334 | 0 | 704 | 2.55x | 206 / 206 | 6 | yes |

Fresh seeds: 3/3 bitwise equal on 334 registry entries, 0 bypasses, 618/618 rejected transactions restored (registry
digests incl. unsealed RNGs), 6/6 census paths detected per run, `center_belief` undeclared write caught after 1
decision. Overhead 2.37-2.55x (builder 2.35-2.38x). Builder seeds 0-2 per the builder's files: identical pattern.

Census counts are identical on every seed (consequence refresh 110, fast 125, meta-policy 27, EMA 27, anchors 4,
validation-loss side effect 15): they are set by the schedule, not by randomness. The stress test's rejection pattern
comes from a fixed `random.Random(424242)` in the script, so 206 rejections per seed is also structural; "618/618" =
3 x 206 identical rejection schedules on 3 different learning trajectories.

## 2. Independent measurement [EMP-ours, own code `code/REHAB-VERIFY/indep_b1.py`]

The builder's equality and rollback checks compare the operator registry's OWN digests, so anything the registry does
not cover is invisible to them. `deep_digest` walks the learner object generically (every tensor; every module
parameter and buffer incl. non-persistent ones; optimiser `state_dict`s; torch / python / numpy generators; the
experience store; anchors; plain attributes of rehab_b / cam_live objects) plus the process-global RNG states.

### 2.1 Raw vs governed, own deep digest
Command: `PYTHONPATH=src taskset -c 96 python reviews/repro/code/REHAB-VERIFY/indep_b1.py out/indep_b1.json equal 3`
(global python / numpy / torch RNGs set identically before each run). Fresh seed 3, block 32, families 0-3:
**3,667 leaves (809 tensor / optimiser leaves) compared, 0 differ** between the ungoverned and the governed run
(704 committed transactions). Wall time raw 28 s, governed 69 s (2.4x).

### 2.2 Rejected transactions, own deep digest (own rejection schedule: p = 0.3, `random.Random(777)`)
Command: `... indep_b1.py out/indep_b1_stress.json stress 3`. Each pathway call is routed with probability 0.3 to a
rejecting twin (`random.Random(777)`, a different rejection schedule from the builder's 424242); deep digest of the
learner + Sim trackers + world-sampling RNG + global RNGs before and after every rejected transaction:
**191 / 191 rejected transactions restored the deep state exactly** (per_decision 102, consequence_refresh 27,
fast 32, frequent 8, meta_policy 10, EMA 12); all 191 had changed registered state before the rollback.
Method note: a first version of the digest hashed a shared object only at the first path reaching it; it reported one
"difference" (AdamW `betas` of parameter group 1) because the rollback restores hyper-parameters as deep copies, so two
groups that shared one tuple object afterwards hold equal but distinct tuples. Values are identical; the corrected
digest (every occurrence hashed) finds 0 differences (`out/indep_b1_v1_seen_set_digest.json` kept).

### 2.3 Own adversarial write paths against the operator (toy registry: Linear + BatchNorm1d + non-persistent buffer,
AdamW, aux dict, sealed torch RNG, unsealed python RNG), one committed step first, then the attack, then
`verify_sealed`:

| write outside the operator | detected? |
|---|---|
| `param.data.add_` | yes |
| in-place parameter write under `no_grad` | yes |
| `optimizer.step()` outside a transaction | yes |
| AdamW `exp_avg` tamper (1e-9) | yes |
| AdamW `step` count tamper | yes |
| `lr` hyper-parameter change | yes |
| BatchNorm forward in train mode (running-stat side effect) | yes |
| non-persistent buffer write | yes |
| auxiliary state write | yes |
| sealed torch RNG consumption | yes |
| **unsealed** python RNG consumption | **no** (by design: `add_rng(..., sealed=False)`; restored on rollback but not bypass-checked) |
| module `train()` -> `eval()` flag flip (no tensor change) | **no** (mode flags are not registered state) |

Rejected transactions, own deep digest of the toy state + global RNGs: first step (moments created lazily) restored,
after 3 committed steps restored, an undeclared aux write inside a transaction raised `UndeclaredWriteError` and the
deep state equals the pre-transaction state (3/3).

## 3. Verdict

**Reproduced** [EMP-ours]. Builder code on fresh seeds 3-5: governed == ungoverned bitwise on 334 registry entries,
0 bypasses, 618/618 rejected transactions restored, 6/6 census paths, center_belief caught. Independent measurement:
0 / 3,667 deep-state leaves differ governed vs ungoverned, and 191 / 191 rejections under an own schedule restore the
full object graph (incl. the experience store, which the registry does not cover but no pathway writes), so the
registry's coverage is not hiding a difference here. Own adversarial bypasses: 10/12 detected; the two undetected
(unsealed python RNG, module train/eval flag) are outside the registered sealed state by design.

Scope notes:
- "Six ungoverned CAM write paths" are six write paths that REHAB-B's camsim deliberately routes outside the operator
  in census mode; the seal check detects them. They were identified by code reading, and the cited live code exists at
  c8db8c48a (REHAB-VERIFY_AUDIT.md §2). This shows detection works; it is not a discovery of unknown paths in CAM.
- Bypass detection covers the registered sealed state; unsealed RNGs and module mode flags are not covered.
- Bitwise equality is on the same binary / CPU / thread count (1); not across platforms.

## Sign-off

| role | name | statement |
|---|---|---|
| builder | REHAB-B | builder statement: "Governed CAM schedule == ungoverned schedule bitwise (334 entries, 3/3 seeds), 0 bypasses" (cam_rehab/B/RESULTS.md:16), not re-signed — builders are no longer running |
| reviewer | REHAB-VERIFY | reproduced: fresh seeds 3-5 (builder code) + own deep digest (0/3,667 leaves differ; 191/191 rollbacks exact) + own bypass tests (10/12 detected; unsealed RNG and mode flags not covered) |
