# REHAB-C-VERIFY — claim 4: "family label withheld from every learner"; no evaluator-to-learner leaks

Reviewer code: `code/REHAB-C-VERIFY/leak_audit.py` (recording handle around REHAB-A's kNN retrieval agent; one full
C1-style cell per task: 120 learning episodes (LabWorld 80) + evaluation of all three policies, seed 107 / family 47,
sealed 9_900_107), output `results/cam_rehab/VERIFY-C/leak_audit.json`; code reading of `rehab_c/tasks.py`,
`labtask.py`, `camrehab/envs.py`, `camrehab/agents.py`, `rehab_c/{agents_c,mechagent,rex}.py`, `camrehab/store.py`.
All learner arms receive exactly the same evaluator calls; arms differ only in what they do with them.

## Verdict: REPRODUCED-WITH-NARROWER-SCOPE

What holds [EMP-ours, leak_audit.json; CODE tasks.py:71-75 @ 2a3849285]:
- The family label is constant: every `begin_run` / `begin_episode` family value is "task" on all 5 tasks
  (markov, recurring, delayed, silent_rare, labworld).
- No payload key outside the public API (begin_run {run_id, family}; begin_episode {episode_id, family, goal, obs,
  time}; decide {cands, time}; result {obs, time}; verified {episode_id, t, r_obj, success, progress, new}; end_episode
  {episode_id, steps}; set_mode {learning, explore, policy}) on any task.
- Evaluation outcomes are never delivered while learning is on, and no training outcome is delivered inside an
  evaluation block (0 / 0 on every task); the evaluator restores its pending list and tick after evaluation
  [CODE camrehab/envs.py:156-161].
- Sealed evaluation episodes do not write learned state: RetrievalAgent / CamAgent skip `verified` when learning is
  off [CODE camrehab/agents.py:206-208]; MechAgent observes transitions only when learning [CODE mechagent.py:209-210];
  the governed operator's empty-write-set evaluation block was exercised by `tests/test_cam_rehab_c.py`
  (5/5 selected tests pass on CPU 98, log `logs/pytest_rehab_c_subset.log`).

What does NOT hold (counterexample, executable: `leak_audit.py`) [EMP-ours]:
- **The hidden regime id is in the public episode id during evaluation.** `TaskEvaluator.heldout_eval` builds the key
  `f"{key}-r{r}"` for multi-regime tasks [CODE rehab_c/tasks.py:143], so evaluation episodes are named
  `eval-r0-task-<i>` / `eval-r1-task-<i>` on recurring and labworld (`eval-r1-...` on silent_rare): the regime label
  reaches every learner in `begin_episode.episode_id`, `verified.episode_id`, `end_episode.episode_id`. REHAB-C's test
  `test_family_label_withheld_and_regime_silent` checks only training ids (`"r1" not in i` over `run_block` episodes)
  [CODE tests/test_cam_rehab_c.py:45-56] and misses it. The tasks.py docstring says the regime "is identifiable only
  from history".
- **The training regime is decodable from the episode counter.** Training ids are `train-task-<counter>`; on recurring
  the rule regime = ((counter - 1) // 30) % 2 decodes the hidden regime of 120/120 learning episodes (it needs the
  block schedule, which is fixed across seeds; 60/120 on silent_rare, 40/80 on labworld, i.e. chance there because
  their schedules are not alternating). `time` (= tick x 60 s) carries the same information.

Does any arm exploit these channels? Code reading [CODE camrehab/agents.py:149-152, 193, 202, 359-362;
rehab_c/mechagent.py:186; rehab_c/rex.py:227-240; rehab_c/agents_c.py:236-254]: episode ids are used only as dictionary
keys, as the seed of the evaluation action-sampling stream (`eval_rng` = sha256(episode_id)) and, in CAM's store, as
the hashed validation-split key — never parsed. So no reported number is inflated by these channels; but the
evaluation-time action randomness of every arm differs between `-r0` and `-r1` episodes through the hash (harmless for
paired comparisons, which use the same ids for every arm). The guarantee "no regime information reaches the learner"
is false as an interface property and true only as a property of the current arms' code; any future learner that
reads its episode ids (e.g. a context-keyed memory over strings) would get the regime for free at evaluation.

Other observations:
- The public goal vector (one-hot j, tau, direction) is part of REHAB-A's API for every arm. Only `mech` /
  `mech_gated` decode it with the evaluator's exact success predicate dir * (s_j - tau) >= 0 and discount 0.9
  [CODE mechagent.py:119-137; camrehab/envs.py:94-99, EnvConfig.gamma] — this is designer knowledge of the reward
  function, not a leak, and is what claim 1 tests (REHAB-C-VERIFY_MECH.md).
- `cam_live_a2rep` (REHAB-A replication arm) runs with `withhold_label=False` by design [CODE c1_usefulness.py:93];
  it is not part of any Level-6 contrast.

Recommendation: name evaluation episodes without the regime (e.g. hash the regime into the sealed key, not the public
id) and draw training ids from a sealed counter-independent stream; extend the test to evaluation ids.
