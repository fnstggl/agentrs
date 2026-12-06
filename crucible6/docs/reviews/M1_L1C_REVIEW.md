# M1 independent review: L1-C (L1-C-L0-ppo_rnn-intake-v1), the candidate positive learning control for L1

Reviewer: workstream R (independent, skeptical). Date: 2026-12-06.
Subject: EXPERIMENT_REGISTRY L1-C entry, `results[0]` and amendments; ACCEPTANCE_MANIFEST L1 `criteria_history`
entry dated 14:14Z; DECISION_LOG D6-29; protocol `scripts/l1c_protocol.py` (protocol_sha256 bbeaa1e7…); raw data in
/workspace/crucible6-runs/l1c/.

## Verdict

- **L1-C: ACCEPT. The result reproduces exactly and is genuine under its registered rule.**
  - Every integrity check I could make passes, and both procedural notes are benign.
  - A re-score from a fresh clone at the registered trees, run in the evaluator role against the sealed set,
    reproduces the registered scoring bit for bit. All 16 eval arrays are byte-identical, `decision.json` is
    identical, and the verdict is PASS.
  - My own statistics code, which does not import crucible6, gives the same arm means, the same Holm p-values and
    the same per-seed deltas. My CIs differ from the registered ones by less than 0.35, because I used an independent
    bootstrap stream.
  - The credited energy is the agent's own chemistry. It cannot be produced by cycling reactions.
- **L1: recommend PASSED-SCOPED, not PASSED.** The proposed wording is in §5.
  - Dropping the WAIT-only survival gate was **preregistered for L1-C**. It was hash-pinned and pushed before any
    L1-C training, and the reflog confirms the times.
  - It was **not neutral at the acceptance level.** The gate was dropped after L1-A2 had failed, and after the
    validation pilots had explicitly predicted that L1-C would FAIL with the gate in place.
  - The acceptance manifest kept showing the old criteria text for four hours.
  - The result establishes elementary control of **resource intake**. It does not establish viability.

## 1. Process integrity

| check | result |
|---|---|
| registration before training | registry b0a77f4d6, 10:06:59Z. Amendment ae13520df, 10:12:05Z: the scripts pin moved after a one-line crash fix (d23f9c889). The diff between the scripts trees c1afc01cc and 367a927b4 is that single log line. The first launch (10:07Z) crashed before any update; its `run.log` shows the traceback at pool setup. Ref-update times from the reflogs: feat b0a77f4d6 at 10:06:59, c6/el ae13520df at 10:12:05, training started 10:12:16. |
| registered entry unchanged except as logged | Leaf diff of the L1-C entry over b0a77f4d6, ae13520df, f517d80e8 and e05675223: only `amendments` and the scripts pin, then the sealed commitment, then `results` and `status` change. The decision rule, survival status, margin, seeds and budget are byte-identical from registration on. |
| protocol | `protocol_sha256()` recomputed in the fresh clone = bbeaa1e7… (this is the hash of the `protocol()` dict, not of the file). The registry-entry sha256 at the scoring commit = 42c8a9d3…, as recorded. |
| code trees used for training | Both run manifests: commit ae13520df, `code_trees` src cc7cea275 / scripts 367a927b4, `worktree_dirty` false, signal `intake`, level 0, `--train-only`, hp_overrides []. |
| training worlds | 1,024 level-0 worlds, identical in run-A and run-B. Seeds 3,000,000-3,003,240, sorted and distinct, top bit clear, all in `train_seeds(0, 20480)`. The generator source hash and config equal the pinned src. My regeneration: 8 of 8 sampled used seeds match level 0, and 8 of 8 sampled skipped candidates are rejected. `pools ready (1024 train, 0 eval)` in both logs. |
| budget | 3,060 updates x 16,384 = 50,135,040 agent-steps per seed, for all 5 seeds (curve.json: update 3060). That is 0.27% above 50M because the update count rounds up to whole checkpoint chunks, while the registry text says 3,052 updates (minor, same for every seed). No resume and no error in either log. Training ran on CPUs 24-39 (run-A) and 40-55 (run-B), within the registered 24-55. |
| scored weights = trained weights | For every seed, all 28 parameter arrays of `learner.msgpack` (266,951 parameters, as registered) equal the update-3060 checkpoint written during training. That checkpoint's `.sha256` sidecar verifies. |
| checkpoints older than the seal | Learner mtimes are 11:18:09-13:54:11, against a seal at 14:00:02. Both training processes had finished (logs 12:18:28 and 13:54:11). The scorer refuses to run if a checkpoint is newer or if a training process is alive. |
| commitment before scoring | Commitment a0c0b42a… was committed on c6/el 1c0b35713 at 14:00:32 and on feat f517d80e8 at 14:00:48 (reflog). Scoring began at about 14:01:00 (finished 14:05:00, total wall 239.6 s) at code commit 1c0b35713. The scorer checks the sealed set against the commitment recorded at that commit. |
| sets disjoint | Training seeds have the top bit clear and sealed seeds have it set, so they are disjoint by construction; the mint checks both. Validation and sealed seeds both have the top bit set. The mint refuses on any overlap with `validation_seeds(0, 1280)` or `train_seeds(0, 20480)` (code at the pinned trees). I did not open the sealed receipt; I relied on that check. |
| SHA256SUMS | Run SHA256SUMS: 21/22 and 15/16 OK. Score SHA256SUMS: 18/19 OK. The committed copy `evidence/raw/L1C-score-20261206T1405Z/` is identical to the run directory. The local archive dc1e8925… is identical to all three directories. A **public anonymous download** of the GitHub release asset has the same sha256 dc1e8925…. |
| procedural note 1 (run.log) | Confirmed benign. `head -n 921` (run-A) and `head -n 615` (run-B) of `run.log` hash to the recorded values. The only later line is `done (train only)`. |
| procedural note 2 (score.log) | Confirmed benign, with the mechanism found. The scorer never writes `score.log`; the shell redirect created it inside the output directory. With unbuffered stdout, `_checksums()` hashed it just before the final `verdict` line was printed. `head -n -1 score.log` hashes to exactly the recorded 162f6582…. `score.stdout.lead-capture.txt` equals `score.log` plus the capture's wrapper lines. |
| hygiene | The eval npz files hold only per-agent-episode metrics; no seeds. The score manifest holds only world indices, the commitment and the pool hash. This review prints and commits neither salt nor sealed seeds. |

**Residual (low).** The checkpoint hashes were first committed at 14:14:36, after scoring. "Older than the seal"
therefore rests on file mtimes and on a single root host (the receipt says so: D6-13 not implemented). Nothing
suggests tampering. Two things support the claim: the scored weights equal the training-time checkpoint, whose
sidecar hash was written at training time; and all run artefacts are in the public archive. Recommendation: commit
the run SHA256SUMS digests before minting a seal.

## 2. Independent recomputation

**Re-score from a fresh clone** (`git clone --shared` at 1c0b35713, which has the registered trees; CPUs 48-55; no
GPU). `scripts/l1c_score.py --runs run-A run-B --out /workspace/crucible6-work/l1c-review/rescore`:

- **Before scoring**, the scorer re-verified:
  - no salt-like environment variable and no live training process;
  - the registered entry and the protocol hash;
  - the sealed set: permissions 0700/0600, salt to candidates to selection to commitment = a0c0b42a…, content hashes;
  - 8 regenerated spot checks of selected worlds and 8 of skipped candidates;
  - every checkpoint's hash and mtime.
- **Output:** all **16 of 16 eval npz files are byte-identical** to the registered ones. `decision.json` is identical
  and the verdict is PASS. The manifests differ only in `finished`, `hardware` and `wall_s` (305 s of evaluation on
  8 CPUs, against 219 s on 32).

**Registered statistics code on the committed npz.** `l1c_protocol.decide(P.scores_from_evals(...))`, run on the
eval arrays, reproduces `decision.json["decision"]` exactly.

**My own code** (`m1_l1c_evidence/l1c_recompute.py`). It does not import crucible6. Per-(seed, world) score = mean
over episodes and agents. Hierarchical bootstrap with a numpy PCG64 stream (paired worlds, seeds resampled per arm,
10,000 resamples), one-sided p for H0 delta <= 25, and Holm.

| test (ep_net_chem, margin 25) | delta | CI95 (reviewer) | CI95 (registered) | p_holm (both) | pass |
|---|---|---|---|---|---|
| trained - random | 84.39 | [63.24, 107.65] | [63.10, 107.69] | 0.0003 (bootstrap floor x 3) | yes |
| trained - frozen | 84.32 | [62.90, 107.62] | [63.04, 107.56] | 0.0003 | yes |
| trained - WAIT-only | 86.02 | [64.54, 109.56] | [64.42, 109.46] | 0.0003 | yes |

- **Arm means** (net chemical energy per agent-episode): trained 86.02, random 1.63, frozen 1.70, WAIT-only 0.00.
  Identical to the registered values.
- **Per-seed delta vs random:** 84.9, 96.7, 87.5, 71.9, 80.9. All 5 seeds positive (4 required).
- **Robustness, treating seeds as the unit.** A t-interval over the 5 seed means vs random gives [73.1, 95.6]. The
  lower bound is 2.9 times the margin.
- **Across worlds.** On 92% of the sealed worlds the trained arm (mean over seeds) beats random, and on 91% it beats
  frozen.
- **Validity, re-checked independently:**
  - every agent-episode is recorded;
  - 0 violations of the survival bound (ep_len x basal <= E0 + net chem);
  - net chem = gain + loss in every agent-episode;
  - the float and integer net-chem arrays agree exactly.

## 3. Is the learning real or gamed?

**Cycling cannot raise the metric.** Reaction energies are a state function: `gen/chemistry.py` sets
`rx_delta_e = reactants·mu - products·mu`, and admission check (a) verifies it. So any sequence of REACTs that
returns the carry to its starting composition nets exactly 0, minus cap spill, which is at least 0. A positive total
needs a net conversion of higher-mu species, grasped from the world, into lower-mu products.

**Only the agent's own successful REACTs are credited.**

- `env.signals.intake_energy` = `agent_last_denergy + basal + react_cost`, applied only when the agent's own action
  was REACT and `agent_last_ok`.
- An independent pre-tick replay (`evalx.l1a2.react_attribution`) checks it on every alive agent-tick (7,148,461
  checks) and checks the energy on every REACT attempt (363,202). There are 0 mismatches of either kind, and 0 in the
  ok and carry checks.
- These counts are larger than the recorded episodes because the checks also run after an agent's first episode.
- Cap spill is 0.16 per agent-episode. Spill not attributed to a reaction is 0.

**What the trained agents do.**

- They react about 13 times as often as the controls: 7.55 successful REACTs per episode vs 0.56-0.60.
- Gross reaction gain is 205 and loss is -119 (gain/|loss| = 1.72). The two are strongly correlated across
  agent-episodes (r = 0.92): agents that react a lot pay for endothermic reactions too.
- 0.47 of successful REACTs undo the agent's previous reaction. This is cycling-like behaviour, but by the identity
  above it can only cost energy, so the net 86 comes from conversions.
- The policy is still near-uniform (training entropy about 2.87 nats, against a maximum of 3.09). Compared with the
  controls, the fractions shift as follows:

  | action | trained | controls |
  |---|---|---|
  | REACT | 7.3% | 4.5% |
  | each GRASP | 6.0-6.9% | 4.5% |
  | APPLY_HEAT | 2.6% | 4.5% |
  | WAIT | 3.8% | 4.5% |
  | MOVE | 4.3% | 4.5% |

  So the gain comes from state-dependent choices: grasp what is in reach, then react. The marginal shifts alone are
  small.
- No gaming signature appeared.

**But the gains are concentrated.**

- Median trained agent-episode: 0 net chem.
- 49.7% score exactly 0, 12.4% are negative, 37.9% are positive, and 31.4% exceed 25.
- The top 10% of agent-episodes hold 83% of the total (95th percentile: 530).
- The mean of 86 is real and spread over worlds (§2), but within a world only a minority of agents get it.

**Generalisation.** Sealed net chem per seed is 74-98. The training-curve values at the end are 91-134. The gap is
moderate, and smaller than in the 256-world pilots.

## 4. The dropped survival gate

**Timeline** (commit dates checked against the reflog):

| time | event |
|---|---|
| 04:22 | L1-A criteria: energy AND survival vs random and frozen. |
| 05:57 | L1-A2 adds test (ii): ep_len(trained) - ep_len(WAIT-only) > 10. It was added to stop the viability-signal policy collapsing to WAIT, which raised survival. |
| 07:31 | L1-A2 FAILS. |
| 09:52 | EL's pilot report (EL_intake.md, d1b5d64af) states "**Pilot prediction under the L1-A2 rule verbatim: FAIL** (survival vs WAIT-only cannot pass under intake)" and asks the lead to decide "whether the survival gate applies to an intake experiment". |
| 10:06:59 | L1-C registered: survival "REPORTED, NOT GATING", hash-pinned in the protocol and lead notes. The same commit's manifest adds a `criteria_history` entry, "see experiment L1-C … decision rule", but leaves the `criteria` field showing the 4-test rule with (ii). |
| 14:05 | L1-C scored. |
| 14:14 | Manifest `criteria` updated and the change flagged "RECORDED LATE"; D6-29 records it. |

**Judgement.**

1. **For the experiment, it is a legitimate preregistration, not post-hoc shopping on the evidence.** The rule was
   fixed, hashed and pushed before any L1-C training. The sealed set did not exist until 14:00. Nothing in the rule
   changed afterwards. The manifest's history entry already pointed to the L1-C rule. Only the convenience `criteria`
   text was stale.
2. **At the acceptance level, it is a data-informed redefinition.**
   - The lead dropped the one gate that the validation pilots showed would fail.
   - This came together with the switch from the viability signal to the intake signal, and from default worlds to
     level-0 curriculum worlds, all after L1-A and L1-A2.
   - Each change is disclosed and individually reasoned. The registered reason is correct: test (ii) existed to block
     survival-by-inaction, and inaction cannot raise net chemical energy.
   - But the original L1 operationalisation (L1-A) treated **survival as co-primary** in "elementary control". The
     manifest rule ("changes after results need a DECISION_LOG entry") was meant to stop exactly this sequence:
     results, then a changed criterion, then a pass. That L1-C's own data came later does not make the L1-level
     change neutral.
3. **Is elementary control established without survival?** Partly.
   - Established: goal-directed control of resource **intake** that generalises to sealed worlds, 50 times the
     controls, on 5/5 seeds.
   - Not established: **viability**.
   - Survival results:

     | measure | trained | comparison |
     |---|---|---|
     | mean survival | 168.1 ticks | WAIT-only 300 (-132, CI [-139, -124]); test (ii) fails decisively |
     | median survival | 139 ticks | WAIT-only 300 |
     | survival vs random / frozen | +38 ticks (CI [31, 46]) | the original L1-A survival co-primary is met |
     | final energy vs WAIT-only (average) | +16 (CI [8, 26]) | |
     | agent-episodes reaching the 512-tick horizon | 3.2% | 0% for every control |

   - Agents spend about 202 energy on actions per episode against 86 gained.

## 5. Recommendation for L1

Mark **L1 PASSED-SCOPED**, with this wording:

> L1 PASSED-SCOPED (L1-C-L0-ppo_rnn-intake-v1, independent review M1_L1C_REVIEW): a Track A recurrent PPO learner
> from random initialisation, trained only on the declared `intake` resource signal (net chemical energy from its own
> successful REACTs) on level-0 curriculum worlds, acquires net chemical energy on 128 sealed level-0 worlds far
> beyond random, frozen and WAIT-only (86.0 vs 1.6 / 1.7 / 0.0 per agent-episode; CI lower bounds >= 63 vs a
> margin of 25; 5/5 seeds). Scope:
> - control of resource intake under a reward equal to the metric;
> - level-0 curriculum worlds only (no learning at the default level 3 in the pilots);
> - not observation-only learning;
> - NOT viability: trained agents die sooner than WAIT-only (168 vs 300 ticks), although they outlive random and
>   frozen (+38);
> - gains are concentrated: the median agent-episode acquires 0.
>
> The WAIT-only survival gate of the L1-A2 criteria was removed at L1-C registration, before any L1-C data but after
> the pilots predicted it would fail. Survival competence therefore remains an open requirement and is not claimed.

Plain PASSED would overstate the result against the requirement's original meaning. NOT PASSED would ignore a clean,
sealed, preregistered and reproduced positive control.

Follow-ups:

- **(a)** Record viability as an explicit open item (for example "L1-V"). Use a signal that prices frugality as well
  as intake, or a learner that reaches the survival bound.
- **(b)** Process rule: a registration that changes an acceptance criterion must update the manifest's `criteria`
  field in the same commit. A criterion change made after an earlier experiment on the same requirement has FAILED
  should get a DECISION_LOG entry at registration time, not at the result.
- **(c)** Commit the run SHA256SUMS digests before minting a seal. Write SHA256SUMS after the final log line. Never
  redirect stdout into a scored output directory.
- **(d)** Correct the registry's `updates_per_seed` (3,052) to the 3,060 actually run, or note the rounding.

## Files

- `m1_l1c_evidence/l1c_recompute.py`: independent statistics and diagnostics.
- `m1_l1c_evidence/l1c_extra.py`: survival tails, final energy and train-vs-sealed diagnostics.
- `m1_l1c_evidence/recompute_out.json`, `extra_out.json`: the outputs of those two scripts (no seeds and no salt).
- `m1_l1c_evidence/rescore_compare.py`, `rescore_compare.json`: the fresh-clone re-score compared with the registered
  scoring.
- Raw output (outside the repo): `/workspace/crucible6-work/l1c-review/`, with SHA256SUMS: the rescore directory and
  its stdout, plus the recomputation outputs. The fresh clone, the archive extraction and the anonymous download
  (sha256 dc1e8925…, identical to the local archive) were deleted after comparison.
