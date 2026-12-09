# REHAB-VERIFY audit: faithfulness of the CAM research copies, leakage, private seeds

Reviewer: REHAB-VERIFY (session 2; built nothing in the CAM-rehab workstream). CPUs 53, 96, 1 thread.
Scope: `cam_rehab/common/camlive_c8db8c48a` + `cam_rehab/common/camrehab` (REHAB-A's copy), `cam_rehab/B/rehab_b/camsim.py`
(REHAB-B's copy), `cam_rehab/A/FAITHFULNESS.md`, the controlled environments / evaluators of both teams.
Code and raw output: `reviews/repro/code/REHAB-VERIFY/` (`blob_audit.py/.json`, `leak_a.py`, `out/leak_a.json`).

## 1. Verbatim CAM source (blob SHAs)

Command: `python reviews/repro/code/REHAB-VERIFY/blob_audit.py reviews/repro/code/REHAB-VERIFY/blob_audit.json`
(own SHA-1 of `"blob <len>\0" + bytes`, compared with `git rev-parse c8db8c48a:<source>`, with the PROVENANCE.json value,
and byte-compared with `git show c8db8c48a:<source>`).

Result [EMP-ours]: **23 / 23 files byte-identical** to the c8db8c48a blobs (12 imported by camrehab: contracts, nn/{api,
core, decision, fast}, predict/{dists, lc, lcl, world}, reward/validity + 3 `__init__`; 9 reference-only copies of
credit/{checkpoint, learner, replay, retention}, learning_api, nn/{model, persist}, predict/{imagination, providers});
PROVENANCE sha256 values correct; no unlisted file in the copy directory.
REHAB-B's `camsim.py` imports CAM modules from the worktree's `cam_live/src`; `git diff --stat c8db8c48a HEAD -- cam_live/src`
is empty and the worktree has no modification under `cam_live/src`, so B's imported CAM code is also c8db8c48a
[CODE git@905b8d2d8 worktree].

## 2. Re-implemented schedule: spot checks against c8db8c48a

Byte identity covers only the imported modules. The update schedule (learner, promotion, warm start, authority) is a
re-implementation in `camrehab/learner.py` / `agents.py`. Spot checks (each compared line by line with `git show
c8db8c48a:...`):

| item | research copy | live source | verdict |
|---|---|---|---|
| per-decision LCL steps 3, probe 0.1, explore 0.15 | agents.py `lc` dict | configs/cam_live.yaml:206-210 (`steps_per_decision: 3`, `probe_rate: 0.1`, `explore_rate: 0.15`) | faithful |
| AdamW per group, wd 0.01 only on >= 2-D, betas (0.9, 0.999), clip 1.0 / 1.0, warm-up 8 | learner.py:41-51, 418-427 | credit/learner.py:186, 414-441; config.py:138-140; LearnerSettings warmup_steps 8 | faithful |
| max_share 0.9 balancing | learner.py:484-490 | credit/learner.py:1446-1453 (identical formula) | faithful |
| matured trigger >= 4 units, max 8 steps, batch 16, fresh 0.25 | learner.py:572-592 | credit/learner.py LearnerSettings:72-81 | faithful |
| promotion gate: drops 0.5 / 0.1, every 24 frequent updates, 24 retention records, baseline = last promotion of the same manager | learner.py:330-375 | agent.py:325-329; checkpoint.py:919-999 | faithful for the configured gates (live `primary` = "" and no `min_validation`, so the omitted branches are inactive; the provenance filter is not modelled — all copy metrics count as independent) |
| refusal -> rollback, AdamW moments cleared | learner.py:704-717 | checkpoint.py:1186-1206 (per FAITHFULNESS; consistent with REHAB-B's independent pointer) | faithful |
| warm start: new checkpoint root, optimizer moments carried, fast state reset to prior | learner.py:719-731 | agent.py:4580-4670 (optimizer load_optimizer_state, `reset_fast`) | faithful in the parts checked |
| B's six extra write paths (consequence refresh, meta-learner write, EMA, KindNormaliser, fast state, anchors) | camsim.py | predict/consequence.py:370-445, reward/metalearner.py:600-645 + reward/inner.py:153 `AdaptableSubset.write`, predict/lc.py:319-340, predict/world.py:401-421 | the cited code exists and writes the stated state |

Critical reading of FAITHFULNESS.md (all [CODE]/[HYP] as stated):
1. **Simplification 9 matters for an A1 headline.** CAM's promotion retention metric is decision agreement of the
   meta-trained policy head; the copy uses argmax of the learned values U. In the sparse regime U ~ 3e-7 (near-ties),
   so the copy's agreement metric is argmax noise. Of the 5 warm-start first promotions per seed that "CAM's own gate
   would refuse with a carried baseline", 2-3 per seed are refused **only** on this agreement metric (own re-analysis,
   REHAB-VERIFY_A1.md §3); the others also show a held-out world-loss drop > 0.1, which simplification 9 does not touch.
2. **Two of live's four write paths are absent in REHAB-A's copy** (meta-learner write of policy head + trunk, consequence
   refresh; simplification 5). A1's step-length shares therefore omit ~4 % of live step length (run 22); REHAB-B's copy
   models them.
3. **Scale / substrate**: 316 k trainable parameters (0.4 % of live), random frozen proxy instead of the 9B backbone,
   no LoRA/bridge (21.2 M live). Every A4 "no detectable contribution" statement is about this substrate on nearly
   Markov tasks (the builders say so).
4. Simplifications 8 and 10 (more anchors, anchors survive warm starts) are favourable to retention: they bias the
   copy against finding forgetting, not toward it.
5. Nothing in the copy increases learned-policy authority except the explicit `alpha_fixed = 4` conditions, which are
   labelled as such (A2 `parametric`, `combined`, A4) — consistent with Part 6's rule as a measurement switch.

## 3. Leakage audit (REHAB-A evaluator / agents)

[CODE camrehab/envs.py, agents.py, harness.py] read in full:
- The learner process receives only: `begin_run {family, run_id}`, `begin_episode {episode_id, family, goal, obs, time}`,
  `decide {cands, time}`, `result {obs, time}`, `verified [{episode_id, t, r_obj, success, progress, new}]` (its own
  decisions only, after `verify_lag`), `end_episode`, `set_mode {learning, explore, policy}`, `predict {queries: goal,
  obs0, history (act, obs, verified-after-lag), cands}`. Ground truth (variants, true values, references, sealed seed)
  never crosses. Confirmed empirically by recording every payload key (leak_a.py).
- `verified()` adds outcomes to the kernel memories and calls `_on_verified` (store maturity, fast state, betting
  test) only when `learning` is True; `CamAgent._after_decide` and `result()` return before any store / learner write
  when `learning` is False; `heldout_eval` restores the evaluator's `pending` and `tick` afterwards.
- Train and evaluation streams are derived by sha256 from (sealed, stream key, family, episode counter): independent.
- Empirical checks: see §3.1 (filled in from `out/leak_a.json`).

### 3.1 Empirical leakage checks [EMP-ours, `code/REHAB-VERIFY/leak_a.py`, `out/leak_a.json`]

Command: `PYTHONPATH=src taskset -c 53 python reviews/repro/code/REHAB-VERIFY/leak_a.py out/leak_a.json` (in-process
handle so the agent object can be digested; unseen family 40, sealed 123_467).
- **Evaluation leaves no learned or memory trace.** For each of retrieval, context, parametric, cam_live and
  combined: 6 training episodes, then a full deep digest of the agent (198-8,932 leaves: every tensor, model parameter
  and buffer, optimiser state, generators, kernel memories, experience store, learner, LCL / betting state, fast
  state), then held-out evaluation with both policies + prediction queries, then a second digest. Changed leaves are
  only bookkeeping (`decisions` log, current episode `ep` / `ep_recs`, `eval_rng`, `eval_policy`, the stale `pending`
  keys of unverified evaluation decisions); **0 learned / memory leaves changed in 5/5 conditions**.
- **Twin test.** Agent A: 6 training episodes -> evaluation -> 6 more training episodes; agent B: the same 12 training
  episodes without evaluation. After training, A and B differ only in bookkeeping leaves (4-321); **0 differences in
  learned or memory state in 5/5 conditions** (parameters, optimiser moments, stores, kernel memories, betting state).
- **Stream overlap.** 0 exact duplicates of (start state, threshold, proposals) between the 120 training episodes and
  the 48 held-out evaluation episodes / 48 prediction states, for A2 seeds 0 and 7 and A4 seed 4.
- **Payload keys** received by the learner (recorded): `begin_run {family, run_id}`, `begin_episode {episode_id,
  family, goal, obs, time}`, `decide {cands, time}`, `result {obs, time}`, `verified [{episode_id, t, r_obj, success,
  progress, new}]`, `end_episode {episode_id, steps}`, `set_mode {explore, learning, policy}`, `predict {queries:
  {cands, goal, history: {act, obs, verified}, obs0}}` — nothing evaluator-private.
- Method note: a first version of the digest attributed a shared array to the first path that reached it; after an
  evaluation the current-episode pointer moved and two store leaves appeared "changed" (`out/leak_a_v1_aliasing_artifact.json`).
  The corrected digest hashes every occurrence at every path; the two leaves are unchanged.

REHAB-B worlds [CODE rehab_b/sim.py:263-300, camsim.py]: the learner's store receives each record with
`y_out = y_real = r_obj = 0` until maturity (`delay` decisions later); the evidence gate uses only learner-side
quantities (targets, frozen reference features of the learner's own initial model, trackers updated from applied
rows); the held-out panel (`p_true`) is used only by evaluation (`d_kl` logging) and never feeds a decision. No leak
found by reading.

One structural privilege (not a leak, but a scope limit): REHAB-B's lineage gate (B4) measures capabilities on an
evaluator panel with access to `p_true` (head KL, routing vs the true best candidate, encoder R^2 against true logits).
A deployed gate would not have p_true; it is an oracle-capability gate (see REHAB-VERIFY_B4.md).

## 4. Private seeds (REHAB-A deviation: evaluator streams = fixed formula, e.g. 8_000_000 + seed)

- The learner never receives the sealed seed or anything derived from it except the public episode content (code read
  + payload recording above), so the formula cannot leak information to the learner at run time.
- What the deviation does allow: the builders could inspect results on the same seeds they report. REHAB-A's
  manifests list `"seeds": {"dev": [0..4], "sealed": 0}` — every reported A number is on development seeds, and the env
  was tuned on dev seeds (A/PROGRESS.md:19-21; sanity_learnability.py uses sealed 101, family 0, i.e. A2 seed 0's
  family). The decisive test is therefore out-of-sample: REHAB-VERIFY reran A1 / A2 / A4 on seeds the builders never ran
  (A1 3-5, A2 5-9 = five new families, A4 3-5 = families 23-25). See the per-claim reports for whether the numbers hold.
- REHAB-B likewise declares "development seeds (no sealed seeds)" in every manifest (`seed_policy`), so neither team's
  headline numbers were confirmatory. Outcome of the out-of-sample reruns: REHAB-B's B1 / B5 reproduce exactly; B2 / B4
  reproduce in direction with narrower wording; REHAB-A's A1 reproduces; A2 and A4 change materially on new families
  (REHAB-VERIFY_A2.md, _A4.md). So the deviation did matter — not through leakage but because development-seed results
  were reported as the result.
- Recommendation: adopt `clr.evalx.sealed` salts and >= 6 seeds for any confirmatory rerun (PROTOCOL §3).
