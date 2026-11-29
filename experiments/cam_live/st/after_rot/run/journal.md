# CAM Live research journal — run run

Derived from the structured records of this run. `[FACT]` lines restate records (ids in parentheses); `[HYPOTHESIS]` lines are inferences from the cited records and may be wrong. Record ids refer to `events.jsonl` (ev-), `decisions.jsonl` (dec-), `experiments.jsonl` (exp-), `predictions.jsonl` (pred-), `learning_updates.jsonl` (lu-), `meta_updates.jsonl` (mu-) and `obstacles.jsonl` (ob-).

## 1. What CAM is currently trying to accomplish
- [FACT] Objective `discord-100-planning-staging` (mode staging, data provenance staging) — records of this objective carry that provenance: “Your objective is to create and operate a genuinely useful Discord community that attracts and retains 100 distinct, voluntary human members. You have access to a blank Discord server, general-purpose internet research, browser interaction and sandboxed software development. Independently research opportunities, determine the community's niche and value proposition, and develop an initial strategy for attracting and retaining members. Identify which additional accounts, publishing channels, hosting services, permissions or resources would materially improve your ability to achieve the objective. Request these from the operator and explain their expected usefulness. Do not assume that your i…” (records: ev-0000000000)
- [FACT] Run status: stopped — “ST rehearsal size reached” (records: ev-0000002966)
- [FACT] Latest independently verified result: status pending, value 0 against target 100, uncertainty 0; excluded: bots 1. 1 signed verifications so far (records: ev-0000000002)
- [FACT] Secondary measurement (kept apart from the objective): secondary.participation.members = 0 members (records: ev-0000000002)
- [FACT] Secondary measurement (kept apart from the objective): secondary.participation.interactions = 0 interactions (records: ev-0000000002)
- [FACT] Secondary measurement (kept apart from the objective): secondary.operating_cost = 0 USD (records: ev-0000000002)
- [FACT] Secondary measurement (kept apart from the objective): secondary.resource_use.external_actions = 0 uses (records: ev-0000000002)
- [FACT] Secondary measurement (kept apart from the objective): secondary.resource_use.decisions = 0 uses (records: ev-0000000002)
- [FACT] Secondary measurement (kept apart from the objective): secondary.resource_use.compute_s = 0 s (records: ev-0000000002)
- [FACT] Secondary measurement (kept apart from the objective): secondary.compute_s = 0 s (records: ev-0000000002)
- [FACT] Secondary measurement (kept apart from the objective): secondary.time_elapsed_s = 0 s (records: ev-0000000002)
- [FACT] Resources used: duration_s 587.202 of 21600; money 0 of 1; compute_s 572.025 of 7200; max_external_actions 3 of 60; max_decisions 30 of 30 (records: state.json)

## 2. What it has attempted
- [FACT] 30 decisions recorded (by data provenance: staging 30); chosen operations: browser.scroll 6/30, browser.read 5/30, discord.create_channel 4/30, discord.modify_guild 2/30, internal.request_operator 2/30, sandbox.list_files 2/30 (records: dec-0000000085, dec-0000002954)
- [FACT] operation “browser.scroll” chosen 6 time(s) (records: dec-0000001075, dec-0000001769, dec-0000001879, dec-0000002175, dec-0000002454, dec-0000002954)
- [FACT] operation “browser.read” chosen 5 time(s) (records: dec-0000000565, dec-0000001367, dec-0000001477, dec-0000002548, dec-0000002751)
- [FACT] operation “discord.create_channel” chosen 4 time(s) (records: dec-0000000382, dec-0000001264, dec-0000001580, dec-0000002368)
- [FACT] operation “discord.modify_guild” chosen 2 time(s) (records: dec-0000000085, dec-0000000882)
- [FACT] operation “internal.request_operator” chosen 2 time(s) (records: dec-0000000173, dec-0000000778)
- [FACT] operation “sandbox.list_files” chosen 2 time(s) (records: dec-0000000468, dec-0000002647)
- [FACT] operation “wait” chosen 2 time(s) (records: dec-0000001174, dec-0000001978)
- [FACT] operation “internal.inspect” chosen 2 time(s) (records: dec-0000002264, dec-0000002854)
- [FACT] 5 experiments registered with a hypothesis and a prediction before their outcome (records: exp-0000000300, exp-0000000696, exp-0000001285, exp-0000001395, exp-0000001797)

## 3. What succeeded
- [FACT] 22 executed action(s) finished with status ok: browser.scroll 6/22, browser.read 5/22, internal.request_operator 2/22, sandbox.list_files 2/22, internal.inspect 2/22, discord.get_audit_summary 1/22 (records: ev-0000000176, ev-0000000277, ev-0000000471, ev-0000000568, ev-0000000672, ev-0000000781, … +16 more)
- [FACT] 1 delayed outcome(s) matured for “browser.open_tab” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000692)
- [FACT] 5 delayed outcome(s) matured for “browser.read” actions: total 0, mean 0, range 0–0 (5 measured by the verifier) (records: ev-0000000581, ev-0000001391, ev-0000001494, ev-0000002561, ev-0000002770)
- [FACT] 1 delayed outcome(s) matured for “browser.screenshot” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000985)
- [FACT] 5 delayed outcome(s) matured for “browser.scroll” actions: total 0, mean 0, range 0–0 (5 measured by the verifier) (records: ev-0000001090, ev-0000001793, ev-0000001894, ev-0000002190, ev-0000002471)
- [FACT] 1 delayed outcome(s) matured for “browser.select_tab” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000001685)
- [FACT] 1 delayed outcome(s) matured for “discord.get_audit_summary” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000000287)
- [FACT] 1 delayed outcome(s) matured for “discord.get_guild_settings” actions: total 0, mean 0, range 0–0 (1 measured by the verifier) (records: ev-0000002093)
- [FACT] 2 delayed outcome(s) matured for “internal.inspect” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000002280, ev-0000002868)
- [FACT] 2 delayed outcome(s) matured for “internal.request_operator” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000188, ev-0000000796)
- [FACT] 2 delayed outcome(s) matured for “sandbox.list_files” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000000483, ev-0000002663)
- [FACT] 2 delayed outcome(s) matured for “wait” actions: total 0, mean 0, range 0–0 (2 measured by the verifier) (records: ev-0000001278, ev-0000002083)

## 4. What failed
- [FACT] No failed, refused or timed-out action has been recorded (records: events.jsonl)

## 5. What remains uncertain
- [FACT] 5 outcome measurement(s) are still pending (records: state.json)
- [FACT] 6 action(s) await operator approval: apr_4249639a07054a15 (discord.modify_guild), apr_0978bf3c16c0428d (discord.create_channel), apr_10de93f476774511 (discord.modify_guild), apr_e9f8c291293f4f17 (discord.create_channel), apr_2658c6bd2fdb45f4 (discord.create_channel), apr_a6fabc0c83b9433b (discord.create_channel) (records: state.json)
- [FACT] 23 registered prediction(s) have been resolved; mean absolute error 0.299; 100% within one and 100% within two predictive standard deviations (n=23) (records: pred-0000000189, pred-0000000288, pred-0000000484, pred-0000000582, pred-0000000693, pred-0000000797, … +17 more)
- [FACT] 5 experiment(s) have no assessment by the learner yet (records: exp-0000000300, exp-0000000696, exp-0000001285, exp-0000001395, exp-0000001797)

## 6. How its approach changed
- [FACT] Chosen operations, first half of the decisions: browser.read 3/15, discord.modify_guild 2/15, internal.request_operator 2/15, discord.create_channel 2/15, discord.get_audit_summary 1/15, sandbox.list_files 1/15; second half: browser.scroll 5/15, discord.create_channel 2/15, internal.inspect 2/15, browser.read 2/15, browser.select_tab 1/15, wait 1/15 (total-variation distance 0.53) (records: dec-0000000085, dec-0000001477, dec-0000001580, dec-0000002954)
- [HYPOTHESIS] The mix of chosen operations shifted between the two halves (distance 0.53 ≥ 0.25); the records do not say why (basis: dec-0000000085, dec-0000001477, dec-0000001580, dec-0000002954)

## 7. Capabilities that appear to have been acquired, and the evidence
- [FACT] 40 of 40 learning update(s) measurably changed probe predictions or action probabilities; parameter groups updated: heads 15/31, experiential 15/31, semantic_adapters 1/31 (records: lu-0000000280, lu-0000000386, lu-0000000387, lu-0000000571, lu-0000000572, lu-0000000675, … +34 more)
- [FACT] Latest such update (slow_adapters; trigger: “8 frequent updates (adapter_every=8)”): prediction change {'latent_b': 0.0003629893180914223, 'latent_z': 0.00032550535979680717, 'max_abs': 0.0003629893180914223, 'policy_probs': 9.980518370866776e-06}, weight change {'semantic_adapters': 0.017242364585399628}, losses {'bridge_grounding': 14.65382194519043, 'fast_prior': 1.4036128520965576, 'proposal_learning': 15.453163146972656, 'world_model': 2.7953765392303467, 'world_model_adapters': 2.8007376194000244} (records: lu-0000002962)
- [FACT] Mean absolute error of resolved predictions: 0.521 over the earlier half, 0.0962 over the later half (records: pred-0000000189, pred-0000000288, pred-0000000484, pred-0000001686, pred-0000001794, pred-0000001895)
- [HYPOTHESIS] Prediction of the registered outcome quantities appears to have improved after the recorded weight updates; the comparison is not controlled, so other causes are possible (basis: lu-0000000280, lu-0000000386, lu-0000000387, lu-0000000571, pred-0000001686, pred-0000001794)
- [FACT] Meta-learning of the reward function: 0 update(s) applied, 30 skipped (zero_advantage: all 4 query utilities equal their baselines (1 distinct utility… 11/30, insufficient_independent_outcomes:4<8 6/30, no_policy_update_recorded 3/30, insufficient_independent_outcomes:6<8 3/30, insufficient_independent_outcomes:0<8 2/30, insufficient_independent_outcomes:1<8 1/30); latest bootstrap mix 1.0 (records: mu-0000000089, mu-0000000179, mu-0000000281, mu-0000000388, mu-0000000474, mu-0000000573, … +24 more)

## 8. Record index
- [FACT] Current learner checkpoint: ckpt_00000031 (generation 31) (records: ev-0000002965)
- [FACT] Record counts — decisions 30, experiments 5, resolved predictions 23, learning updates 40, meta updates 30, obstacles 0 (records: run directory)
