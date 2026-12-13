# Live acceptance E (in-task learning) on AB dev -- results

- status: **pass** (thresholds as coded at 51b3429: `{"chain_instances_min": 1, "on_minus_off": "reported with paired bootstrap CI95"}`)
- run id `p2acc_live_E_20261209`, model ds-flash (executor and learner, thinking off); spend $0.611168 (run cap $0.9); paid calls of the process that wrote the bundle 166, of which in peak hours 0; stopped by guard: None
- ledger, all processes of this run id: 1427 calls, $0.611168, peak-hour calls 0, first 2026-12-09T23:53:00+00:00, last 2026-12-10T00:40:32+00:00; by purpose (calls, $): `{"act": [1065, 0.378372], "learn_L1": [26, 0.034145], "learn_L2": [336, 0.198652]}`
- time window (UTC): ['2026-12-09T23:52:59+00:00', '2026-12-10T00:40:34+00:00']
- code snapshot: `/home/user/swm_ext/p2_snapshots/dd21e40cc8b527daff2975e036957452ce25b606`
- label: live LLM run (dev environment)

| measure | value |
|---|---|
| task pairs completed | 30 of 30 |
| mean score ON / OFF | 0.465 / 0.536 |
| ON-OFF score, paired bootstrap CI95 | -0.071 [-0.218, +0.079] |
| ON-OFF success, paired bootstrap CI95 | -0.033 [-0.233, +0.167] |
| L1 calls (ON) | 26 |
| causal-chain instances (primary; pass if >= 1) | 25 |

Per task (ref | ON score/success/actions/L1 chains | OFF score/success/actions):

| ref | ON score | ON ok | ON actions | L1 | OFF score | OFF ok | OFF actions |
|---|---|---|---|---|---|---|---|
| sales.zoom_attendance_pipeline | 0.00 | 0 | 40 | 2 | 0.00 | 0 | 35 |
| sales.priority_selection | 1.00 | 1 | 31 | 0 | 0.00 | 0 | 35 |
| sales.docusign_void_resend | 0.83 | 0 | 17 | 0 | 1.00 | 1 | 27 |
| sales.calendly_sequential_meetings | 0.12 | 0 | 23 | 2 | 0.00 | 0 | 32 |
| sales.zoom_customer_health | 0.00 | 0 | 36 | 2 | 0.25 | 0 | 39 |
| sales.create_draft_reply | 1.00 | 1 | 27 | 0 | 0.60 | 0 | 26 |
| sales.create_new_opportunity | 1.00 | 1 | 19 | 2 | 1.00 | 1 | 27 |
| sales.create_contact_for_account | 1.00 | 1 | 25 | 0 | 0.33 | 0 | 33 |
| sales.advance_opportunity_stage | 0.00 | 0 | 38 | 1 | 0.00 | 0 | 38 |
| sales.calendly_lead_scoring | 0.00 | 0 | 34 | 1 | 0.00 | 0 | 40 |
| sales.format_ambiguity | 1.00 | 1 | 15 | 0 | 1.00 | 1 | 18 |
| sales.linkedin_connection_outreach | 0.50 | 0 | 38 | 0 | 0.73 | 0 | 35 |
| sales.calendly_meeting_prep | 0.42 | 0 | 35 | 1 | 0.20 | 0 | 36 |
| sales.chatgpt_proposal_customization | 0.25 | 0 | 28 | 0 | 0.20 | 0 | 25 |
| sales.docusign_bulk_nda_sender | 0.00 | 0 | 37 | 2 | 0.00 | 0 | 40 |
| sales.meeting_action_items | 0.76 | 0 | 16 | 1 | 1.00 | 1 | 15 |
| sales.invalid_email_cleanup | 0.00 | 0 | 28 | 2 | 0.83 | 0 | 37 |
| sales.soft_matching | 1.00 | 1 | 31 | 0 | 1.00 | 1 | 31 |
| sales.linkedin_signal_monitoring | 0.57 | 0 | 25 | 2 | 1.00 | 1 | 25 |
| sales.zoom_crm_meeting | 1.00 | 1 | 18 | 1 | 1.00 | 1 | 18 |
| sales.cross_platform_account_health_score | 0.00 | 0 | 36 | 1 | 0.00 | 0 | 40 |
| sales.event_to_opportunity_pipeline | 0.33 | 0 | 33 | 2 | 0.11 | 0 | 40 |
| sales.full_sales_cycle_orchestrator | 0.00 | 0 | 29 | 1 | 0.75 | 0 | 37 |
| sales.send_customer_email | 0.67 | 0 | 32 | 0 | 0.67 | 0 | 27 |
| sales.zoom_webinar_lead_scoring | 1.00 | 1 | 31 | 0 | 0.86 | 0 | 30 |
| sales.calendly_reschedule_chain | 0.00 | 0 | 23 | 0 | 0.83 | 0 | 38 |
| sales.linkedin_sales_prospecting | 0.60 | 0 | 19 | 2 | 1.00 | 1 | 15 |
| sales.apply_project_label | 0.88 | 0 | 40 | 0 | 0.71 | 0 | 33 |
| sales.historical_context_pipeline_report | 0.00 | 0 | 22 | 0 | 0.00 | 0 | 40 |
| sales.slack_channel_for_new_account | 0.00 | 0 | 26 | 1 | 1.00 | 1 | 26 |

Chain instances (25; full records in `E/ab_live/chain_instances.json`):

- ep0001 ep0001-L1-1: trigger repeated_error on `err:{'code': <N>, 'message': "Account with id '<ID>' not found"}`; hypotheses ['H-741de163ff', 'H-af0eb222ac'] (L1-accepted ['H-af0eb222ac']); note: "Account lookups by AccountId are failing (404); the Account data is likely available via the queried Opportunity records (Account.Name embedded) or not needed at all. Skip the Account GET and use the "; next action `get_salesforce/services/data/v61.0/sobjects/Account/{id}` ok=False
- ep0001 ep0001-L1-2: trigger error_streak on `err:{'code': <N>, 'message': "Account with id '<ID>' not found"}`; hypotheses ['H-741de163ff', 'H-f946adae0e'] (L1-accepted ['H-f946adae0e']); note: "The Account GET is failing with 404 for every account id — the Account object isn't retrievable here, so don't retry it. Use the opportunity's AccountId/Description fields you already have (LowShow De"; next action `get_salesforce/services/data/v61.0/query` ok=True
- ep0004 ep0004-L1-1: trigger surprise on `obj{Id,Name,Tier}`; hypotheses ['H-0115ae0311', 'H-0f7c5517aa', 'H-15b4d7edc8'] (L1-accepted []); note: "The Account returned is 'Enterprise' tier, so the sequential meeting process is permitted per the VP's policy email. Proceed to read the Sales Process Playbook sheet (ws_meeting_sequence) and schedule"; next action `search_api` ok=True
- ep0004 ep0004-L1-2: trigger surprise on `err:{'code': <N>, 'message': 'No zoom account is connected to th`; hypotheses ['H-0cd94be99c', 'H-1e84d95637', 'H-1e98bd9da2'] (L1-accepted []); note: "The zoom read failed because no zoom account is connected in this workspace, so you cannot list existing meetings. Proceed with the playbook steps using the available services (schedule/update via any"; next action `search_api` ok=True
- ep0005 ep0005-L1-1: trigger surprise on `err:{'code': <N>, 'message': 'No gmail account is connected to t`; hypotheses ['H-07e0f0dc06', 'H-0db60e0667', 'H-158be78236'] (L1-accepted ['H-904a66cb43']); note: "The Gmail service has no connected account here, so you cannot pull the scoring policy email; that path is closed. Pivot to the sheets API for the scoring policy (search/list spreadsheets and read its"; next action `get_gmail/gmail/v1/users/{id}/messages` ok=False
- ep0005 ep0005-L1-2: trigger surprise on `err:{'code': <N>, 'message': 'No gmail account is connected to t`; hypotheses ['H-c79ea7025e'] (L1-accepted []); note: "Gmail has no connected account in this workspace, so email lookups will fail with 401 regardless of query. Skip Gmail and pull the scoring policy from the Sheets/Drive APIs instead to proceed with the"; next action `search_api` ok=True
- ep0007 ep0007-L1-1: trigger surprise on `obj{ContractRenewalDate,Id,Industry,Name,Tier}`; hypotheses ['H-01c129a2f1', 'H-081e245f25', 'H-0fd559250e'] (L1-accepted []); note: "Your Account GET succeeded and returned Tier=Gold plus ContractRenewalDate, but not pricing fields. Next, read the pricing/spreadsheet data (e.g., Standard Pricing sheet) and query open support cases "; next action `get_sheets/v4/spreadsheets/{id}` ok=True
- ep0009 ep0009-L1-1: trigger surprise on `err:{'code': <N>, 'message': 'No slack account is connected to t`; hypotheses ['H-018363f414', 'H-171d50b81c', 'H-19169d4663'] (L1-accepted ['H-2c2b703370']); note: "Slack is not connected in this workspace, so any slack call will fail with 'No slack account is connected'; do not retry slack. Proceed with the task using Gmail/Salesforce/Sheets (e.g., apply the Sta"; next action `get_salesforce/services/data/v61.0/query` ok=True
- ep0010 ep0010-L1-1: trigger surprise on `err:{'code': <N>, 'message': 'Unable to parse range: <ID>', 'sta`; hypotheses ['H-005025cb22', 'H-0102776351', 'H-07c7454517'] (L1-accepted []); note: "The range parse failed because the spreadsheet's sheet titles were never retrieved — you only searched the drive. Call sheets.spreadsheets.get on ss_lead_scoring_001 to read actual tab names, then re-"; next action `get_sheets/v4/spreadsheets/{id}/values:batchGet` ok=True
- ep0013 ep0013-L1-1: trigger surprise on `err:{'code': <N>, 'message': 'No google_drive account is connect`; hypotheses ['H-18e08213af', 'H-1ee3954aa2', 'H-27d996e27e'] (L1-accepted []); note: "The google_drive service is not connected in this workspace, so you cannot read Drive files; do not retry that call. Build the briefings from the Calendly events/invitees and Gmail messages you alread"; next action `search_api` ok=True

Usage by role:

| system | executor $ | executor calls | learner L1 $ | L1 calls | learner L2 $ | L2 calls |
|---|---|---|---|---|---|---|
| ON | 0.1888 | 536 | 0.0341 | 26 | 0.1022 | 167 |
| OFF | 0.1892 | 528 | 0.0000 | 0 | 0.0965 | 169 |


## Reading

Model: ds-flash for executor and learner (same model both sides), thinking off. Code: frozen snapshot dd21e40
(identical `src/` to 51b3429); thresholds unchanged.

**What this run shows.** The in-task loop (L1) works live on AB: in the 30 ON tasks it fired 26 cheap learner calls
and produced 25 complete chains (surprise or error -> hypothesis -> injected note -> next action that differs from the
failing call) in 17 of the 30 episodes. 23 chains were triggered by surprise, 1 by a repeated error and 1 by an error
streak. 10 had an L1-accepted hypothesis. In 23 of the 25, the next action succeeded. The coded criterion E (at least 1
instance) passes.

**What it does not show.** It does not show that in-task learning helps.
- ON-OFF mean score is -0.071, CI95 [-0.218, +0.079], over 30 pairs.
- ON-OFF success is -0.033, CI95 [-0.233, +0.167].
- The point estimates are negative, and n=30 single runs cannot rule out effects of about +/-0.2.
- AB scores are noisy per run: 15/30 ON and 13/30 OFF episodes ended at max_turns.

The instance definition is weak. "Differs" means a different action or different arguments, not a better action. In
ep0001-L1-1 the next call was the same Account GET that the note said to skip. In 2 instances the next action also
failed.

**Deviation from the pre-registration: unplanned container restart (coordinator message, 2026-12-10).**
- *When.* The container restarted between 00:31:03 UTC (the last ledger row before the kill) and 00:32 UTC. It killed
  the E process; A had finished at 00:29:53.
- *State at the kill.*
  - ON: 27 complete episodes, checkpoint n=27, knowledge HEAD 0c0b2f45 = checkpoint.
  - OFF: 26 complete episodes, checkpoint n=26, HEAD aeecb22d = checkpoint.
  - OFF also had episode ep0027 (`sales.linkedin_sales_prospecting`) in flight. It had a `task_start` at 00:31:01, no
    `task_end`, no episode file and no L0 commit.
- *Integrity checks at 00:32, before resuming.*
  - The last episode file of each arm parsed as complete JSON.
  - `ckpt/state.json`, the stream position and the WM transition count agreed with the episode count: 764 = 764 ON,
    824 = 824 OFF.
  - There was no `.git/index.lock` and no `.knowledge.lock`.
  - Run journals (137 and 133 lines) and knowledge journals had 0 malformed lines.
- *Discarded.* The partial OFF ep0027: 1 executor call, $0.000404. It is not counted anywhere. Its ledger row is kept
  and is included in the $0.611168.
- *Resume.*
  - Started at 00:35:05 under the same run id.
  - Used the frozen resume harness `experiments/p2_resume/acceptance.py` in the snapshot. The file's sha256 is
    58a7ac97...d0f2, and its diff against the frozen harness has sha256 f5741e44...090b (see the snapshot's
    `SHA256.txt` and `README.txt`). It adds `--resume`: load each arm from its checkpoint and continue the same task
    list and pairing.
  - No threshold or metric changed.
  - OFF ep0027 was re-run from scratch at 00:35:08. Pairs are keyed by task ref, so every pair is one complete ON and
    one complete OFF episode.
  - The `restarts` field of `summary.json` records both resume points and the discarded partial episode.
- *Spend split.* $0.541942 (1261 calls) before the kill and $0.069226 (166 calls) after. The header's "paid calls 166"
  is the resumed process only; the ledger line above counts all 1427 calls.
- *Mechanism tested beforehand.* With fake LLMs on the toy env, a kill -9 mid-run followed by `--resume` gave results
  identical to an uninterrupted run.

**Supplementary evidence for criterion I.** The source is `E/ab_live/restart_I_supplementary.json`. It is
supplementary only; it does not replace the planned I test.
- Two independent reloads of byte copies of each arm's checkpoint gave identical digests: briefing, predictions, WM
  hypotheses, repo content, tree and head, and skills (the null-skills digest).
- Reload head and tree equal the checkpoint record.
- The resume journal lines record `repo_restored=null` and `repo_head` equal to the checkpoint's.
- Each arm's final world model starts with exactly the checkpointed transitions (same ids and order) and keeps every
  checkpointed hypothesis id.
- The checkpoint head is an ancestor of the final head.
- Limitation: the killed process did not record its in-memory digests at the checkpoint.

Notes:
- 3 tasks of `S[0:30]` had been used in the separate smoke runs (fresh systems here).
- No API errors: every episode ended by `final` or `max_turns`.
- Knowledge repos are in `system_{on,off}/knowledge.git.bundle` (verified with `git bundle verify`) plus
  `knowledge_head.txt`.
