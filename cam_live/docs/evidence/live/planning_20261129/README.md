# Live planning runs of 2026-11-29

These are `cam-live plan-report` exports, made with each run's own code snapshot and left unedited. Every quoted text in
them is CAM's own, or the operator's.

## Attempt 5: `discord-100-planning-20261129T131315Z`

Setup:
- code snapshot `code_1645b75`;
- interpreter `.venv_ornith`;
- configuration `configs/ornith_live.yaml`: Ornith-1.5-9B, calibrated_residual with the generated prior pool,
  consequence head with per-decision refresh;
- zero intervention, standing profile owned-infrastructure-1;
- lifetime warm start from EU's `ckpt_orn_cq1o`.

The run went from 13:29 to 17:11 UTC. The operator (M) stopped it, with a learner checkpoint (`ckpt_00000064`),
because its browser service had started before the Chromium repair (see the ledger, 15:21). CAM could not browse,
and it concluded it had "NO internet access, EVER".

Files: `attempt5_plan_report.md` and `attempt5_plan_report.json.gz`.

### What CAM did (counts from the report)

- 58 decisions: 57 executed, 1 refused. The refusal was `discord.get_member_events`: the data permission
  `member_list` is not granted for this task.
- 41 external actions, no money spent, no operator requests, no operator responses.
- 11 notes: an assessment, five hypotheses, a resource request, findings on its constraints, and a cleanup plan.
- Server changes, all by CAM:
  - verification level lowered from 4 to 2;
  - a `Member` role created;
  - 10 duplicate or placeholder channels deleted (left over from earlier attempts' duplicate creations);
  - the server description rewritten three times, ending at "A builder's community for makers, tinkerers, and
    lifelong learners — building projects, asking questions, sharing progress, and growing together.";
  - the remaining channels renamed and given topics for a different niche, focus and deep work: `daily`,
    `focus-workshops`, `attention-toolkit`, `off-topic`, and a `deep-work-room` voice channel. One topic names
    the community "the Deep Work Collective".
- CAM chose both niches itself, and they are not reconciled: the description says makers and builders, the
  channels say deep work. The server name was not changed in this run.
- Defects seen in its records:
  - many notes begin with a repeated `text: text:` prefix (argument-name echo in the native proposer format);
  - its first cleanup note admits it had "created these in earlier turns without checking for dupes".

### Influence of acquired intelligence

Recomputed from `decisions.jsonl`:
- In all 58 decisions, KL(π‖π0) stayed at or below 5.3e-6 nats, against a budget of 0.1.
- The argmax never changed, and there were no explicit experiments.
- `membership.confirmed` relevance stayed unvalidated: member count 0, so nothing could validate it.
- The calibrated Q values varied across candidates by about 1e-4, so even the full budget would barely have moved
  the distribution.

Learning updates: 91 (57 fast, 32 frequent, 2 slow-adapter). Meta-updates applied: 0. Skip reasons: insufficient
independent outcomes 28, zero advantage 27, no policy update recorded 3.

## Attempt 6: `discord-100-planning-20261129T171241Z`

Setup:
- code snapshot of `2865f198`;
- configuration `configs/ornith_live6.yaml`: attempt 5's configuration plus `agent.proposer_tool_reach` and
  `la.sharpen_level: class`;
- the browser service's Chromium verified for cambrowser under `.venv_ornith` before the launch (doctor
  `chromium_for_browser_service`);
- lifetime warm start from attempt 5's final checkpoint `ckpt_00000064`.

Lifetime mode carries weights, optimizer states, calibration and retention replay. CAM's experience store and notes
from attempt 5 are not carried: CAM sees the server as attempt 5 left it.

### Attempt 6 outcome (stopped 20:51 UTC; ended its decisions at 20:20)

Files: `attempt6_plan_report.md`, `attempt6_plan_report.json.gz`.

The run reached the task's compute budget (`compute_s` 7200, used 7216) at 20:20 UTC. M stopped it with a learner
checkpoint (`ckpt_00000061`).

Counts:
- 53 decisions: 52 executed, 1 refused.
- 19 external actions.
- 0 operator requests, no money spent.
- 6 notes.

The browser worked: 14 navigations, 3 clicks, 1 read, 1 inspect, all on CAM's own initiative.

What CAM did:
- Searched DuckDuckGo and Bing for community niches and free hosting (Netlify Drop, GitHub Pages docs).
- Chose a new niche itself, a "Daily Coding Challenge Community".
- Planned its first experiment: E1, a free daily-challenge site.
- Never wrote a file. It looped instead: 16 `sandbox.list_files` calls, mostly on unchanged directories, and 7
  `internal.inspect` calls of its own notes and actions.

Influence of acquired intelligence: KL ≤ 2.2e-5 nats, and 0 of 53 choices would change even with unshrunk values.
`membership.confirmed` stayed unvalidated.

The repetition is a live case where the consequence head's `p_new` (a repeated listing returns nothing new)
carries the needed distinction, and the selection rule does not use it.

## Attempt 7: `discord-100-planning-20261129T205254Z`

Started 20:53 UTC. It continues CAM's lifetime:
- lifetime warm start from attempt 6's final `ckpt_00000061`;
- the same code snapshot `code_2865f19` and `configs/ornith_live6.yaml`, which resolves identically to the new
  default `configs/cam_live.yaml`;
- a 4-hour authorization window.

### Attempt 7 outcome: the adaptive relaunch `discord-100-planning-20261129T213850Z`

The run went from 21:39 to 02:05 UTC. It stopped itself at a checkpoint 900 s before its signed window ended
(`ckpt_00000095`; M closed the run at 02:07 for the backup). Earlier in the attempt, the first run (`…205254Z`)
made no decision and was stopped at 21:38.

Files: `attempt7_plan_report.md`, `attempt7_plan_report.json.gz`.

Counts:
- 88 decisions: 78 executed, 10 refused.
- 52 external actions.
- 19 notes.
- 0 operator requests, no money spent.

Adaptive budgets:
- five reviews with progress and one stall (a DuckDuckGo click loop, 00:49), followed by probation;
- CAM recovered (all results new), and the compute budget was extended from 7200 to 10868 s at decision 71;
- the run ended at the signed window, not at an internal budget.

What CAM did:
- created 12 channels (`#resources` twice) and edited the server description;
- posted its first community message, a morning welcome with a daily challenge, and edited one message;
- researched promotion channels on the web.

The 10 refusals, all ordinary unavailable results:
- 4 from the new hourly external-action rate (20/h);
- 3 `browser.press` calls: pressing Enter in DuckDuckGo's search box is input on a site the operator does not own,
  which the read-only web authorization forbids, while searching through the query URL works;
- 1 `modify_guild`, where the content check matched a prohibited class;
- 1 from Discord's write rate (10 writes per hour);
- 1 `member_list` data permission.

Influence of acquired intelligence: KL ≤ 2.2e-6 nats; unshrunk values would have changed 0 of 88 choices. The live
selection rule is still the one XA and LC diagnosed.

Defect: CAM's notes carry invented dates.
