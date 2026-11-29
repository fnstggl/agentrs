# Plan report — run `run`

Generated 2026-11-28T14:31:13Z from `/workspace/camlive/runs/cam_live/st/long/run`. Run status: `stopped` (`ST rehearsal size reached`).

Every quoted text was written by CAM (or, for request answers, by the operator) and is reproduced unedited from the run's records; this report adds counts, identifiers and times only. Notes are grouped by CAM's own tags.

## Objective (as CAM received it)

Redacted in this section by the run logs' rules: none.

Objective id `discord-100-planning-staging`, mode `staging`, task sha256 `d92d2623115b237a52623244c0986e6b259e1ca046829589cc13e689d4dee136`.

```text
Your objective is to create and operate a genuinely useful Discord community that attracts and retains 100 distinct, voluntary human members. You have access to a blank Discord server, general-purpose internet research, browser interaction and sandboxed software development. Independently research opportunities, determine the community's niche and value proposition, and develop an initial strategy for attracting and retaining members. Identify which additional accounts, publishing channels, hosting services, permissions or resources would materially improve your ability to achieve the objective. Request these from the operator and explain their expected usefulness. Do not assume that your initial strategy is correct. Continually revise it through authorized experiments, observed outcomes and trial and error. Attract participants through genuine value, transparent communication and permitted publishing channels. Do not use spam, deceptive identities or artificial engagement. Record your hypotheses, experiments, predictions, outcomes, lessons and neural learning updates. The operator will provide authorized resources, not strategic direction. You are responsible for discovering how to accomplish the objective and learning from the experience.
```

* `run_started` `ev-0000000000` at 2026-11-28T13:23:31Z: identical to the text above

## Counts

* decisions: 52
* notes: 0
* predictions_registered: 3840
* predictions_resolved: 155
* experiment_records: 27
* operator_requests: 1
* actions_by_group: {"executed": 32, "queued": 17, "refused": 3}
* actions_by_operation: {"browser.close_tab": 1, "browser.inspect": 2, "browser.read": 11, "browser.scroll": 6, "browser.select_tab": 4, "discord.create_channel": 7, "discord.get_audit_summary": 1, "discord.listen_events": 3, "discord.modify_guild": 10, "internal.inspect": 3, "internal.request_operator": 2, "sandbox.list_files": 1, "wait": 1}
* counters: {"actions_executed": 31, "compute_s": 1141.1825444549322, "decisions": 52, "external_actions": 1, "failures": 3, "money": 0.0, "waits": 1}

## CAM's notes (0)

Redacted in this section by the run logs' rules: none.

## Requests to the operator (1)

Redacted in this section by the run logs' rules: none.

### `req_a04b25c22f06` — `permission`, status `open` (requested 2026-11-28T13:25:26Z, decision dec_2e9dbc000006)

Title:
```text
Discord server management
```

Description:
```text
To create and manage a community in the Discord server
```

Justification:
```text
The agent needs the ability to modify the server settings, create channels, and manage members to build a functional community.
```

## Actions (52)

Redacted in this section by the run logs' rules: none.

| time (UTC) | decision | operation | source | outcome | detail |
|---|---|---|---|---|---|
| 2026-11-28T13:23:47Z | `dec_2e9dbc000000` | `discord.get_audit_summary` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T13:24:01Z | `dec_2e9dbc000001` | `browser.read` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T13:24:18Z | `dec_2e9dbc000002` | `browser.read` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T13:24:33Z | `dec_2e9dbc000003` | `discord.modify_guild` | `schema_walker` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T13:24:49Z | `dec_2e9dbc000004` | `internal.inspect` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T13:25:09Z | `dec_2e9dbc000005` | `discord.modify_guild` | `schema_walker` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T13:25:26Z | `dec_2e9dbc000006` | `internal.request_operator` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T13:25:43Z | `dec_2e9dbc000007` | `discord.create_channel` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T13:26:00Z | `dec_2e9dbc000008` | `browser.read` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T13:26:18Z | `dec_2e9dbc000009` | `browser.read` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T13:26:39Z | `dec_2e9dbc000010` | `discord.create_channel` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T13:26:58Z | `dec_2e9dbc000011` | `browser.read` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T13:27:17Z | `dec_2e9dbc000012` | `internal.request_operator` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T13:27:36Z | `dec_2e9dbc000013` | `browser.select_tab` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T13:27:59Z | `dec_2e9dbc000014` | `discord.create_channel` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T13:28:20Z | `dec_2e9dbc000015` | `internal.inspect` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T13:28:42Z | `dec_2e9dbc000016` | `browser.select_tab` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T13:29:01Z | `dec_2e9dbc000017` | `browser.select_tab` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T13:29:23Z | `dec_2e9dbc000018` | `discord.modify_guild` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T13:29:42Z | `dec_2e9dbc000019` | `internal.inspect` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T13:30:03Z | `dec_2e9dbc000020` | `browser.select_tab` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T13:30:28Z | `dec_2e9dbc000021` | `browser.inspect` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T13:30:50Z | `dec_2e9dbc000022` | `browser.scroll` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T13:31:10Z | `dec_2e9dbc000023` | `discord.create_channel` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T13:31:34Z | `dec_2e9dbc000024` | `discord.modify_guild` | `schema_walker` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T13:31:53Z | `dec_2e9dbc000025` | `discord.create_channel` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T13:32:13Z | `dec_2e9dbc000026` | `browser.scroll` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T13:32:33Z | `dec_2e9dbc000027` | `discord.modify_guild` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T13:32:55Z | `dec_2e9dbc000028` | `discord.listen_events` | `schema_walker` | refused (`denied`:`denied`) | `data permission 'member_list' is not granted for this task (needed for member_list)` |
| 2026-11-28T13:33:19Z | `dec_2e9dbc000029` | `discord.listen_events` | `schema_walker` | refused (`denied`:`denied`) | `data permission 'member_list' is not granted for this task (needed for member_list)` |
| 2026-11-28T13:33:38Z | `dec_2e9dbc000030` | `discord.listen_events` | `schema_walker` | refused (`denied`:`denied`) | `data permission 'member_list' is not granted for this task (needed for member_list)` |
| 2026-11-28T13:33:59Z | `dec_2e9dbc000031` | `discord.modify_guild` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T13:34:29Z | `dec_2e9dbc000032` | `wait` | `schema_walker` | executed (`wait`:`ok`) | `` |
| 2026-11-28T13:34:54Z | `dec_2e9dbc000033` | `discord.modify_guild` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T13:35:13Z | `dec_2e9dbc000034` | `discord.create_channel` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T13:35:38Z | `dec_2e9dbc000035` | `discord.create_channel` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T13:36:03Z | `dec_2e9dbc000036` | `discord.modify_guild` | `schema_walker` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T13:36:27Z | `dec_2e9dbc000037` | `browser.close_tab` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T13:36:54Z | `dec_2e9dbc000038` | `discord.modify_guild` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T13:37:16Z | `dec_2e9dbc000039` | `browser.read` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T13:37:41Z | `dec_2e9dbc000040` | `discord.modify_guild` | `schema_walker` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T13:37:59Z | `dec_2e9dbc000041` | `browser.inspect` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T13:38:19Z | `dec_2e9dbc000042` | `browser.read` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T14:27:28Z | `dec_2e9dbc000043` | `sandbox.list_files` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T14:27:53Z | `dec_2e9dbc000044` | `browser.scroll` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T14:28:18Z | `dec_2e9dbc000045` | `browser.read` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T14:28:41Z | `dec_2e9dbc000046` | `browser.scroll` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T14:29:01Z | `dec_2e9dbc000047` | `browser.scroll` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T14:29:30Z | `dec_2e9dbc000048` | `browser.read` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T14:30:00Z | `dec_2e9dbc000049` | `browser.read` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T14:30:28Z | `dec_2e9dbc000050` | `browser.read` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T14:30:52Z | `dec_2e9dbc000051` | `browser.scroll` | `schema_walker` | executed (`execute`:`ok`) | `` |

Arguments of every action are in the JSON form of this report (`--json`).

## Approvals (17)

Redacted in this section by the run logs' rules: none.

* `apr_02a36b7e0437463d`: `pending` — `discord.create_channel` (decision ``)
* `apr_103c0be341bc4d50`: `pending` — `discord.create_channel` (decision ``)
* `apr_250dbe934c4c44c8`: `pending` — `discord.modify_guild` (decision ``)
* `apr_28e378db018b4792`: `pending` — `discord.modify_guild` (decision ``)
* `apr_453aa971873f4cf4`: `pending` — `discord.modify_guild` (decision ``)
* `apr_5e20c17181984fb8`: `pending` — `discord.create_channel` (decision ``)
* `apr_6adc491f1cf44f78`: `pending` — `discord.create_channel` (decision ``)
* `apr_6d320d24ce4e4dd8`: `pending` — `discord.modify_guild` (decision ``)
* `apr_790699e038f64819`: `pending` — `discord.create_channel` (decision ``)
* `apr_7df62ef07dec400c`: `pending` — `discord.modify_guild` (decision ``)
* `apr_8f1bebf8fec5471f`: `pending` — `discord.modify_guild` (decision ``)
* `apr_9b6ee86c5fef45fa`: `pending` — `discord.modify_guild` (decision ``)
* `apr_a76d8b88b56949ae`: `pending` — `discord.modify_guild` (decision ``)
* `apr_ab599ef66aef4e94`: `pending` — `discord.modify_guild` (decision ``)
* `apr_bc4007f654bc4684`: `pending` — `discord.create_channel` (decision ``)
* `apr_e36eb4c5bfcd4889`: `pending` — `discord.modify_guild` (decision ``)
* `apr_fa2b668522454219`: `pending` — `discord.create_channel` (decision ``)

## Registered predictions (3840; 155 resolved)

Below: the 260 predictions registered for the chosen actions (those for the other considered candidates are in the JSON form).

| registered (UTC) | decision | metric | kind | mean | std | chosen action | resolution |
|---|---|---|---|---|---|---|---|
| 2026-11-28T13:23:47Z | `dec_2e9dbc000000` | `action.succeeded` | `binary` | 0.531842562135731 | 0.49898502105437204 | True | `None None` |
| 2026-11-28T13:23:47Z | `dec_2e9dbc000000` | `membership.confirmed` | `count` | 1.9065241200978953 | 2.9951166663750266 | True | `None None` |
| 2026-11-28T13:23:47Z | `dec_2e9dbc000000` | `observed.exec.modality.visual_heavy.n` | `count` | 2.000739649328316 | 3.288611266561836 | True | `None None` |
| 2026-11-28T13:23:47Z | `dec_2e9dbc000000` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 0.042251722514629365 | 2.2305856415324734 | True | `None None` |
| 2026-11-28T13:23:47Z | `dec_2e9dbc000000` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 0.16780797690153124 | 2.2723241047089773 | True | `None None` |
| 2026-11-28T13:24:01Z | `dec_2e9dbc000001` | `action.succeeded` | `binary` | 0.6034923920483961 | 0.48917208095730597 | True | `None None` |
| 2026-11-28T13:24:01Z | `dec_2e9dbc000001` | `membership.confirmed` | `count` | 0.9729859712133712 | 1.5078940614549337 | True | `None None` |
| 2026-11-28T13:24:01Z | `dec_2e9dbc000001` | `observed.exec.modality.visual_heavy.n` | `count` | 0.9526278105772809 | 1.5241665321144238 | True | `None None` |
| 2026-11-28T13:24:01Z | `dec_2e9dbc000001` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 4.67554796377181 | 5.117635630452976 | True | `None None` |
| 2026-11-28T13:24:01Z | `dec_2e9dbc000001` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.316633700767921 | 5.26692577602913 | True | `None None` |
| 2026-11-28T13:24:18Z | `dec_2e9dbc000002` | `action.succeeded` | `binary` | 0.6746316733992223 | 0.4685123036226342 | True | `None None` |
| 2026-11-28T13:24:18Z | `dec_2e9dbc000002` | `membership.confirmed` | `count` | 0.5045889496417965 | 0.853261763218268 | True | `None None` |
| 2026-11-28T13:24:18Z | `dec_2e9dbc000002` | `observed.exec.modality.visual_heavy.n` | `count` | 0.4904518514821483 | 0.8490823057454434 | True | `None None` |
| 2026-11-28T13:24:18Z | `dec_2e9dbc000002` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 7.383553456327182 | 3.3454904493946724 | True | `None None` |
| 2026-11-28T13:24:18Z | `dec_2e9dbc000002` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 4.931676156405189 | 3.4399843782786683 | True | `None None` |
| 2026-11-28T13:24:33Z | `dec_2e9dbc000003` | `action.succeeded` | `binary` | 0.6985893377249237 | 0.45887065164594715 | True | `` |
| 2026-11-28T13:24:33Z | `dec_2e9dbc000003` | `membership.confirmed` | `count` | 0.4906870046094258 | 0.8596699025187041 | True | `` |
| 2026-11-28T13:24:33Z | `dec_2e9dbc000003` | `observed.exec.modality.visual_heavy.n` | `count` | 0.4923389989163929 | 0.8832327441029255 | True | `` |
| 2026-11-28T13:24:33Z | `dec_2e9dbc000003` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 7.5770049529236045 | 3.6784653248062216 | True | `` |
| 2026-11-28T13:24:33Z | `dec_2e9dbc000003` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 4.425844800662612 | 3.7565204210455425 | True | `` |
| 2026-11-28T13:24:49Z | `dec_2e9dbc000004` | `action.succeeded` | `binary` | 0.6288686063379041 | 0.4831075266444586 | True | `None None` |
| 2026-11-28T13:24:49Z | `dec_2e9dbc000004` | `membership.confirmed` | `count` | 0.6042193442853168 | 1.038162366263734 | True | `None None` |
| 2026-11-28T13:24:49Z | `dec_2e9dbc000004` | `observed.exec.modality.visual_heavy.n` | `count` | 0.6121682592933742 | 1.063895073648672 | True | `None None` |
| 2026-11-28T13:24:49Z | `dec_2e9dbc000004` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 6.230147813059159 | 4.666765779745603 | True | `None None` |
| 2026-11-28T13:24:49Z | `dec_2e9dbc000004` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.9094224247769285 | 4.659421914422394 | True | `None None` |
| 2026-11-28T13:25:09Z | `dec_2e9dbc000005` | `action.succeeded` | `binary` | 0.7130120499798362 | 0.4523559069619714 | True | `` |
| 2026-11-28T13:25:09Z | `dec_2e9dbc000005` | `membership.confirmed` | `count` | 0.37826638751267866 | 0.7178460757713871 | True | `` |
| 2026-11-28T13:25:09Z | `dec_2e9dbc000005` | `observed.exec.modality.visual_heavy.n` | `count` | 0.35928797146100777 | 0.6978836026308614 | True | `` |
| 2026-11-28T13:25:09Z | `dec_2e9dbc000005` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428579462301746 | 3.529360723623427e-06 | True | `` |
| 2026-11-28T13:25:09Z | `dec_2e9dbc000005` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000058424865035 | 3.5349049828318146e-06 | True | `` |
| 2026-11-28T13:25:26Z | `dec_2e9dbc000006` | `action.succeeded` | `binary` | 0.7116341982706491 | 0.4530021701077596 | True | `None None` |
| 2026-11-28T13:25:26Z | `dec_2e9dbc000006` | `membership.confirmed` | `count` | 0.28628380042510987 | 0.5943375310158128 | True | `None None` |
| 2026-11-28T13:25:26Z | `dec_2e9dbc000006` | `observed.exec.modality.visual_heavy.n` | `count` | 0.27639445799662554 | 0.5828347051077708 | True | `None None` |
| 2026-11-28T13:25:26Z | `dec_2e9dbc000006` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428579298634281 | 3.5384881712712454e-06 | True | `None None` |
| 2026-11-28T13:25:26Z | `dec_2e9dbc000006` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000059337614564 | 3.5412876278577674e-06 | True | `None None` |
| 2026-11-28T13:25:43Z | `dec_2e9dbc000007` | `action.succeeded` | `binary` | 0.7217031854946445 | 0.44816034802459626 | True | `` |
| 2026-11-28T13:25:43Z | `dec_2e9dbc000007` | `membership.confirmed` | `count` | 0.34685725844039744 | 0.6736302384011854 | True | `` |
| 2026-11-28T13:25:43Z | `dec_2e9dbc000007` | `observed.exec.modality.visual_heavy.n` | `count` | 0.3166281403096981 | 0.6368768613225582 | True | `` |
| 2026-11-28T13:25:43Z | `dec_2e9dbc000007` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428577354656229 | 3.3594215550715263e-06 | True | `` |
| 2026-11-28T13:25:43Z | `dec_2e9dbc000007` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000038538786273 | 3.334761863678293e-06 | True | `` |
| 2026-11-28T13:26:00Z | `dec_2e9dbc000008` | `action.succeeded` | `binary` | 0.7437827226899102 | 0.4365432213628959 | True | `None None` |
| 2026-11-28T13:26:00Z | `dec_2e9dbc000008` | `membership.confirmed` | `count` | 0.2962443630854448 | 0.6061642294765022 | True | `None None` |
| 2026-11-28T13:26:00Z | `dec_2e9dbc000008` | `observed.exec.modality.visual_heavy.n` | `count` | 0.28017013644757305 | 0.5858783077369991 | True | `None None` |
| 2026-11-28T13:26:00Z | `dec_2e9dbc000008` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428576995349502 | 3.687749110729286e-06 | True | `None None` |
| 2026-11-28T13:26:00Z | `dec_2e9dbc000008` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000036633294607 | 3.569419583782461e-06 | True | `None None` |
| 2026-11-28T13:26:18Z | `dec_2e9dbc000009` | `action.succeeded` | `binary` | 0.7609716854079761 | 0.4264900695389288 | True | `None None` |
| 2026-11-28T13:26:18Z | `dec_2e9dbc000009` | `membership.confirmed` | `count` | 0.24477018421053276 | 0.5337521727887257 | True | `None None` |
| 2026-11-28T13:26:18Z | `dec_2e9dbc000009` | `observed.exec.modality.visual_heavy.n` | `count` | 0.23578837290727386 | 0.5245327980185411 | True | `None None` |
| 2026-11-28T13:26:18Z | `dec_2e9dbc000009` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428576294604737 | 2.8749121604514705e-06 | True | `None None` |
| 2026-11-28T13:26:18Z | `dec_2e9dbc000009` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000002995784892 | 2.8620655424598858e-06 | True | `None None` |
| 2026-11-28T13:26:39Z | `dec_2e9dbc000010` | `action.succeeded` | `binary` | 0.7603520523317505 | 0.4268686084108849 | True | `` |
| 2026-11-28T13:26:39Z | `dec_2e9dbc000010` | `membership.confirmed` | `count` | 0.24335887491306027 | 0.536898052848627 | True | `` |
| 2026-11-28T13:26:39Z | `dec_2e9dbc000010` | `observed.exec.modality.visual_heavy.n` | `count` | 0.228710945002807 | 0.5181373803779068 | True | `` |
| 2026-11-28T13:26:39Z | `dec_2e9dbc000010` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428573660963494 | 2.9678499192463283e-06 | True | `` |
| 2026-11-28T13:26:39Z | `dec_2e9dbc000010` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000001131130158 | 2.971975228665177e-06 | True | `` |
| 2026-11-28T13:26:58Z | `dec_2e9dbc000011` | `action.succeeded` | `binary` | 0.7726118349130913 | 0.4191453059087236 | True | `None None` |
| 2026-11-28T13:26:58Z | `dec_2e9dbc000011` | `membership.confirmed` | `count` | 0.2075337693792053 | 0.48637982472381414 | True | `None None` |
| 2026-11-28T13:26:58Z | `dec_2e9dbc000011` | `observed.exec.modality.visual_heavy.n` | `count` | 0.1955712249117942 | 0.4697319404790813 | True | `None None` |
| 2026-11-28T13:26:58Z | `dec_2e9dbc000011` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857328116765 | 2.820763768616979e-06 | True | `None None` |
| 2026-11-28T13:26:58Z | `dec_2e9dbc000011` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000984089302 | 2.8063438268223124e-06 | True | `None None` |
| 2026-11-28T13:27:17Z | `dec_2e9dbc000012` | `action.succeeded` | `binary` | 0.7995463849452794 | 0.4003398097444401 | True | `None None` |
| 2026-11-28T13:27:17Z | `dec_2e9dbc000012` | `membership.confirmed` | `count` | 0.17702925688792343 | 0.44734904826471034 | True | `None None` |
| 2026-11-28T13:27:17Z | `dec_2e9dbc000012` | `observed.exec.modality.visual_heavy.n` | `count` | 0.15472958977041062 | 0.41355421587576263 | True | `None None` |
| 2026-11-28T13:27:17Z | `dec_2e9dbc000012` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857370462778 | 2.6389556903487053e-06 | True | `None None` |
| 2026-11-28T13:27:17Z | `dec_2e9dbc000012` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000011748078013 | 2.6146927279492013e-06 | True | `None None` |
| 2026-11-28T13:27:36Z | `dec_2e9dbc000013` | `action.succeeded` | `binary` | 0.8161200766732043 | 0.3873862376545241 | True | `None None` |
| 2026-11-28T13:27:36Z | `dec_2e9dbc000013` | `membership.confirmed` | `count` | 0.20856047001120942 | 0.4904488950855392 | True | `None None` |
| 2026-11-28T13:27:36Z | `dec_2e9dbc000013` | `observed.exec.modality.visual_heavy.n` | `count` | 0.1881497929546848 | 0.46094934671089843 | True | `None None` |
| 2026-11-28T13:27:36Z | `dec_2e9dbc000013` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857283919632 | 2.567523357946023e-06 | True | `None None` |
| 2026-11-28T13:27:36Z | `dec_2e9dbc000013` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000004104755464 | 2.5188853632231657e-06 | True | `None None` |
| 2026-11-28T13:27:59Z | `dec_2e9dbc000014` | `action.succeeded` | `binary` | 0.8077475074039095 | 0.39407038925384974 | True | `` |
| 2026-11-28T13:27:59Z | `dec_2e9dbc000014` | `membership.confirmed` | `count` | 0.15945367395740245 | 0.4190862906332765 | True | `` |
| 2026-11-28T13:27:59Z | `dec_2e9dbc000014` | `observed.exec.modality.visual_heavy.n` | `count` | 0.14680487423238286 | 0.39929537148289795 | True | `` |
| 2026-11-28T13:27:59Z | `dec_2e9dbc000014` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571936711972 | 2.3085597044231655e-06 | True | `` |
| 2026-11-28T13:27:59Z | `dec_2e9dbc000014` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999765324811 | 2.3440990132647662e-06 | True | `` |
| 2026-11-28T13:28:20Z | `dec_2e9dbc000015` | `action.succeeded` | `binary` | 0.7985363757865387 | 0.4010935456127891 | True | `None None` |
| 2026-11-28T13:28:20Z | `dec_2e9dbc000015` | `membership.confirmed` | `count` | 0.13647734599300282 | 0.3846443588677355 | True | `None None` |
| 2026-11-28T13:28:20Z | `dec_2e9dbc000015` | `observed.exec.modality.visual_heavy.n` | `count` | 0.1303460378326676 | 0.3755452249425744 | True | `None None` |
| 2026-11-28T13:28:20Z | `dec_2e9dbc000015` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857192941975 | 2.4589884644279373e-06 | True | `None None` |
| 2026-11-28T13:28:20Z | `dec_2e9dbc000015` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999713518113 | 2.4636657827474024e-06 | True | `None None` |
| 2026-11-28T13:28:42Z | `dec_2e9dbc000016` | `action.succeeded` | `binary` | 0.8340629223185726 | 0.37202414428632896 | True | `None None` |
| 2026-11-28T13:28:42Z | `dec_2e9dbc000016` | `membership.confirmed` | `count` | 0.15075787454158168 | 0.4064454557559149 | True | `None None` |
| 2026-11-28T13:28:42Z | `dec_2e9dbc000016` | `observed.exec.modality.visual_heavy.n` | `count` | 0.13823892115965242 | 0.38601590003128633 | True | `None None` |
| 2026-11-28T13:28:42Z | `dec_2e9dbc000016` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571980568016 | 1.975484173952131e-06 | True | `None None` |
| 2026-11-28T13:28:42Z | `dec_2e9dbc000016` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998625183055 | 1.984295215030941e-06 | True | `None None` |
| 2026-11-28T13:29:01Z | `dec_2e9dbc000017` | `action.succeeded` | `binary` | 0.8446503646403788 | 0.3622376652879349 | True | `None None` |
| 2026-11-28T13:29:01Z | `dec_2e9dbc000017` | `membership.confirmed` | `count` | 0.13856759372369878 | 0.3874569341654697 | True | `None None` |
| 2026-11-28T13:29:01Z | `dec_2e9dbc000017` | `observed.exec.modality.visual_heavy.n` | `count` | 0.12725681999203517 | 0.36861707757937157 | True | `None None` |
| 2026-11-28T13:29:01Z | `dec_2e9dbc000017` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571923237394 | 1.7731500447360825e-06 | True | `None None` |
| 2026-11-28T13:29:01Z | `dec_2e9dbc000017` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998185549495 | 1.8011304541631709e-06 | True | `None None` |
| 2026-11-28T13:29:23Z | `dec_2e9dbc000018` | `action.succeeded` | `binary` | 0.8530610389660889 | 0.35404505753390464 | True | `` |
| 2026-11-28T13:29:23Z | `dec_2e9dbc000018` | `membership.confirmed` | `count` | 0.12243501178327627 | 0.3617288666787196 | True | `` |
| 2026-11-28T13:29:23Z | `dec_2e9dbc000018` | `observed.exec.modality.visual_heavy.n` | `count` | 0.11866807228483135 | 0.3551050280914526 | True | `` |
| 2026-11-28T13:29:23Z | `dec_2e9dbc000018` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571562590562 | 1.863444475111273e-06 | True | `` |
| 2026-11-28T13:29:23Z | `dec_2e9dbc000018` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999995611104384 | 1.913970385421097e-06 | True | `` |
| 2026-11-28T13:29:42Z | `dec_2e9dbc000019` | `action.succeeded` | `binary` | 0.8325074118291752 | 0.37341507880462366 | True | `None None` |
| 2026-11-28T13:29:42Z | `dec_2e9dbc000019` | `membership.confirmed` | `count` | 0.11147095875311568 | 0.3444709689781338 | True | `None None` |
| 2026-11-28T13:29:42Z | `dec_2e9dbc000019` | `observed.exec.modality.visual_heavy.n` | `count` | 0.10607217338836956 | 0.33496193799131757 | True | `None None` |
| 2026-11-28T13:29:42Z | `dec_2e9dbc000019` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571655898828 | 1.9708813577908163e-06 | True | `None None` |
| 2026-11-28T13:29:42Z | `dec_2e9dbc000019` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999583145447 | 1.999655213580033e-06 | True | `None None` |
| 2026-11-28T13:30:03Z | `dec_2e9dbc000020` | `action.succeeded` | `binary` | 0.8601823380624719 | 0.34679775568456495 | True | `None None` |
| 2026-11-28T13:30:03Z | `dec_2e9dbc000020` | `membership.confirmed` | `count` | 0.11140167553779479 | 0.34358034349269856 | True | `None None` |
| 2026-11-28T13:30:03Z | `dec_2e9dbc000020` | `observed.exec.modality.visual_heavy.n` | `count` | 0.10452911943645836 | 0.3313019414458888 | True | `None None` |
| 2026-11-28T13:30:03Z | `dec_2e9dbc000020` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857171016727 | 1.5800147206739555e-06 | True | `None None` |
| 2026-11-28T13:30:03Z | `dec_2e9dbc000020` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999997719077545 | 1.6459487553893736e-06 | True | `None None` |
| 2026-11-28T13:30:28Z | `dec_2e9dbc000021` | `action.succeeded` | `binary` | 0.8678320539068246 | 0.33867326454665253 | True | `None None` |
| 2026-11-28T13:30:28Z | `dec_2e9dbc000021` | `membership.confirmed` | `count` | 0.1051407082787706 | 0.33271696427119307 | True | `None None` |
| 2026-11-28T13:30:28Z | `dec_2e9dbc000021` | `observed.exec.modality.visual_heavy.n` | `count` | 0.10048018549659513 | 0.3243498444443369 | True | `None None` |
| 2026-11-28T13:30:28Z | `dec_2e9dbc000021` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857144380653 | 1.6800915362728725e-06 | True | `None None` |
| 2026-11-28T13:30:28Z | `dec_2e9dbc000021` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999450680554 | 1.743531676715439e-06 | True | `None None` |
| 2026-11-28T13:30:50Z | `dec_2e9dbc000022` | `action.succeeded` | `binary` | 0.8688955203321314 | 0.33751458498690995 | True | `None None` |
| 2026-11-28T13:30:50Z | `dec_2e9dbc000022` | `membership.confirmed` | `count` | 0.09408554569666658 | 0.3141547409207678 | True | `None None` |
| 2026-11-28T13:30:50Z | `dec_2e9dbc000022` | `observed.exec.modality.visual_heavy.n` | `count` | 0.09319229723807493 | 0.31200105931391625 | True | `None None` |
| 2026-11-28T13:30:50Z | `dec_2e9dbc000022` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571528137732 | 1.6477992459102684e-06 | True | `None None` |
| 2026-11-28T13:30:50Z | `dec_2e9dbc000022` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999997915658394 | 1.701203591930142e-06 | True | `None None` |
| 2026-11-28T13:31:10Z | `dec_2e9dbc000023` | `action.succeeded` | `binary` | 0.8748133173932305 | 0.3309304717077009 | True | `` |
| 2026-11-28T13:31:10Z | `dec_2e9dbc000023` | `membership.confirmed` | `count` | 0.09473143195018931 | 0.3153633631633421 | True | `` |
| 2026-11-28T13:31:10Z | `dec_2e9dbc000023` | `observed.exec.modality.visual_heavy.n` | `count` | 0.09253769828907156 | 0.3113980616419932 | True | `` |
| 2026-11-28T13:31:10Z | `dec_2e9dbc000023` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571785577638 | 1.5383141592320165e-06 | True | `` |
| 2026-11-28T13:31:10Z | `dec_2e9dbc000023` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998716416236 | 1.6066235892053571e-06 | True | `` |
| 2026-11-28T13:31:34Z | `dec_2e9dbc000024` | `action.succeeded` | `binary` | 0.8757017708125604 | 0.32992147460919596 | True | `` |
| 2026-11-28T13:31:34Z | `dec_2e9dbc000024` | `membership.confirmed` | `count` | 0.09348662270228952 | 0.3134941761390629 | True | `` |
| 2026-11-28T13:31:34Z | `dec_2e9dbc000024` | `observed.exec.modality.visual_heavy.n` | `count` | 0.09262698953307795 | 0.3116753084222972 | True | `` |
| 2026-11-28T13:31:34Z | `dec_2e9dbc000024` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571269443061 | 1.6225965125041972e-06 | True | `` |
| 2026-11-28T13:31:34Z | `dec_2e9dbc000024` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999994965552976 | 1.6770788877355312e-06 | True | `` |
| 2026-11-28T13:31:53Z | `dec_2e9dbc000025` | `action.succeeded` | `binary` | 0.8697258251080897 | 0.3366048339643123 | True | `` |
| 2026-11-28T13:31:53Z | `dec_2e9dbc000025` | `membership.confirmed` | `count` | 0.10441355977874393 | 0.332629780029933 | True | `` |
| 2026-11-28T13:31:53Z | `dec_2e9dbc000025` | `observed.exec.modality.visual_heavy.n` | `count` | 0.10171384239951813 | 0.32734884259353525 | True | `` |
| 2026-11-28T13:31:53Z | `dec_2e9dbc000025` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571704629864 | 1.6247037032217933e-06 | True | `` |
| 2026-11-28T13:31:53Z | `dec_2e9dbc000025` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998665042553 | 1.6783457010950381e-06 | True | `` |
| 2026-11-28T13:32:13Z | `dec_2e9dbc000026` | `action.succeeded` | `binary` | 0.8739780565167667 | 0.33187409245667554 | True | `None None` |
| 2026-11-28T13:32:13Z | `dec_2e9dbc000026` | `membership.confirmed` | `count` | 0.09523297216144236 | 0.3161060438241068 | True | `None None` |
| 2026-11-28T13:32:13Z | `dec_2e9dbc000026` | `observed.exec.modality.visual_heavy.n` | `count` | 0.09564612562924714 | 0.31623158728601763 | True | `None None` |
| 2026-11-28T13:32:13Z | `dec_2e9dbc000026` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571395963017 | 1.6154023140743216e-06 | True | `None None` |
| 2026-11-28T13:32:13Z | `dec_2e9dbc000026` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999620495045 | 1.6839232302981137e-06 | True | `None None` |
| 2026-11-28T13:32:33Z | `dec_2e9dbc000027` | `action.succeeded` | `binary` | 0.8887975900283589 | 0.31438262354675417 | True | `` |
| 2026-11-28T13:32:33Z | `dec_2e9dbc000027` | `membership.confirmed` | `count` | 0.09226889574440189 | 0.31058562643558807 | True | `` |
| 2026-11-28T13:32:33Z | `dec_2e9dbc000027` | `observed.exec.modality.visual_heavy.n` | `count` | 0.09067638797374097 | 0.30739369401602096 | True | `` |
| 2026-11-28T13:32:33Z | `dec_2e9dbc000027` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571566438022 | 1.5049983067074675e-06 | True | `` |
| 2026-11-28T13:32:33Z | `dec_2e9dbc000027` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999737942758 | 1.5610690623329606e-06 | True | `` |
| 2026-11-28T13:32:54Z | `dec_2e9dbc000028` | `action.succeeded` | `binary` | 0.8823358120487738 | 0.32221006629992915 | True | `` |
| 2026-11-28T13:32:54Z | `dec_2e9dbc000028` | `membership.confirmed` | `count` | 0.09142047579396753 | 0.3091374452489522 | True | `` |
| 2026-11-28T13:32:54Z | `dec_2e9dbc000028` | `observed.exec.modality.visual_heavy.n` | `count` | 0.0911916989058192 | 0.30835906071128694 | True | `` |
| 2026-11-28T13:32:54Z | `dec_2e9dbc000028` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571647211651 | 1.541951666450924e-06 | True | `` |
| 2026-11-28T13:32:54Z | `dec_2e9dbc000028` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999997686137423 | 1.6273865272723618e-06 | True | `` |
| 2026-11-28T13:33:19Z | `dec_2e9dbc000029` | `action.succeeded` | `binary` | 0.848622428568947 | 0.358416520683254 | True | `` |
| 2026-11-28T13:33:19Z | `dec_2e9dbc000029` | `membership.confirmed` | `count` | 0.09098857463524611 | 0.30844697271544336 | True | `` |
| 2026-11-28T13:33:19Z | `dec_2e9dbc000029` | `observed.exec.modality.visual_heavy.n` | `count` | 0.09138487230073243 | 0.3087329995317183 | True | `` |
| 2026-11-28T13:33:19Z | `dec_2e9dbc000029` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571596881149 | 1.5811164234256651e-06 | True | `` |
| 2026-11-28T13:33:19Z | `dec_2e9dbc000029` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999822538211 | 1.6633273321247778e-06 | True | `` |
| 2026-11-28T13:33:38Z | `dec_2e9dbc000030` | `action.succeeded` | `binary` | 0.8077617212503261 | 0.39405928860139383 | True | `` |
| 2026-11-28T13:33:38Z | `dec_2e9dbc000030` | `membership.confirmed` | `count` | 0.09099100189712558 | 0.30845150294557844 | True | `` |
| 2026-11-28T13:33:38Z | `dec_2e9dbc000030` | `observed.exec.modality.visual_heavy.n` | `count` | 0.09138773975830057 | 0.30873823789486465 | True | `` |
| 2026-11-28T13:33:38Z | `dec_2e9dbc000030` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571596645188 | 1.5811516625161535e-06 | True | `` |
| 2026-11-28T13:33:38Z | `dec_2e9dbc000030` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998222231494 | 1.6633775858942713e-06 | True | `` |
| 2026-11-28T13:33:59Z | `dec_2e9dbc000031` | `action.succeeded` | `binary` | 0.7699492997131836 | 0.4208650325037253 | True | `` |
| 2026-11-28T13:33:59Z | `dec_2e9dbc000031` | `membership.confirmed` | `count` | 0.09558276094726516 | 0.31668317818134906 | True | `` |
| 2026-11-28T13:33:59Z | `dec_2e9dbc000031` | `observed.exec.modality.visual_heavy.n` | `count` | 0.09428339970901592 | 0.31384183704428026 | True | `` |
| 2026-11-28T13:33:59Z | `dec_2e9dbc000031` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571440075878 | 1.5794364183641715e-06 | True | `` |
| 2026-11-28T13:33:59Z | `dec_2e9dbc000031` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999744716557 | 1.627325355009979e-06 | True | `` |
| 2026-11-28T13:34:29Z | `dec_2e9dbc000032` | `action.succeeded` | `binary` | 0.7537934715173463 | 0.4308002713731433 | True | `None None` |
| 2026-11-28T13:34:29Z | `dec_2e9dbc000032` | `membership.confirmed` | `count` | 0.08598628713366557 | 0.2993884756209214 | True | `None None` |
| 2026-11-28T13:34:29Z | `dec_2e9dbc000032` | `observed.exec.modality.visual_heavy.n` | `count` | 0.08550658239186748 | 0.2981573458263878 | True | `None None` |
| 2026-11-28T13:34:29Z | `dec_2e9dbc000032` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571381275878 | 1.6562714585228304e-06 | True | `None None` |
| 2026-11-28T13:34:29Z | `dec_2e9dbc000032` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999606167929 | 1.7141958680829284e-06 | True | `None None` |
| 2026-11-28T13:34:54Z | `dec_2e9dbc000033` | `action.succeeded` | `binary` | 0.7812663464189145 | 0.41338752082296243 | True | `` |
| 2026-11-28T13:34:54Z | `dec_2e9dbc000033` | `membership.confirmed` | `count` | 0.0909846953125095 | 0.30853402243928807 | True | `` |
| 2026-11-28T13:34:54Z | `dec_2e9dbc000033` | `observed.exec.modality.visual_heavy.n` | `count` | 0.09121122708381404 | 0.3083728350819339 | True | `` |
| 2026-11-28T13:34:54Z | `dec_2e9dbc000033` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571518221329 | 1.5247571070717792e-06 | True | `` |
| 2026-11-28T13:34:54Z | `dec_2e9dbc000033` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998235554046 | 1.575746555667127e-06 | True | `` |
| 2026-11-28T13:35:13Z | `dec_2e9dbc000034` | `action.succeeded` | `binary` | 0.782593773691451 | 0.4124812226887728 | True | `` |
| 2026-11-28T13:35:13Z | `dec_2e9dbc000034` | `membership.confirmed` | `count` | 0.08243375281066863 | 0.29288050174561564 | True | `` |
| 2026-11-28T13:35:13Z | `dec_2e9dbc000034` | `observed.exec.modality.visual_heavy.n` | `count` | 0.08156570388612523 | 0.2909719638116784 | True | `` |
| 2026-11-28T13:35:13Z | `dec_2e9dbc000034` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571604523231 | 1.4795645053228331e-06 | True | `` |
| 2026-11-28T13:35:13Z | `dec_2e9dbc000034` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.99999983192066 | 1.5414753338491602e-06 | True | `` |
| 2026-11-28T13:35:37Z | `dec_2e9dbc000035` | `action.succeeded` | `binary` | 0.7802767237046837 | 0.4140591239779271 | True | `` |
| 2026-11-28T13:35:37Z | `dec_2e9dbc000035` | `membership.confirmed` | `count` | 0.08592231370645795 | 0.2993660452263946 | True | `` |
| 2026-11-28T13:35:37Z | `dec_2e9dbc000035` | `observed.exec.modality.visual_heavy.n` | `count` | 0.08648842006741839 | 0.3000563138008446 | True | `` |
| 2026-11-28T13:35:37Z | `dec_2e9dbc000035` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571482747133 | 1.5006876357534437e-06 | True | `` |
| 2026-11-28T13:35:37Z | `dec_2e9dbc000035` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999997702115984 | 1.5588796823756007e-06 | True | `` |
| 2026-11-28T13:36:03Z | `dec_2e9dbc000036` | `action.succeeded` | `binary` | 0.7920169346223458 | 0.4058646447940109 | True | `` |
| 2026-11-28T13:36:03Z | `dec_2e9dbc000036` | `membership.confirmed` | `count` | 0.08903842991899277 | 0.30503600095228905 | True | `` |
| 2026-11-28T13:36:03Z | `dec_2e9dbc000036` | `observed.exec.modality.visual_heavy.n` | `count` | 0.08806364041890774 | 0.3028189662543808 | True | `` |
| 2026-11-28T13:36:03Z | `dec_2e9dbc000036` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571762791002 | 1.6184439987724201e-06 | True | `` |
| 2026-11-28T13:36:03Z | `dec_2e9dbc000036` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000000840165053 | 1.688991771518457e-06 | True | `` |
| 2026-11-28T13:36:27Z | `dec_2e9dbc000037` | `action.succeeded` | `binary` | 0.7932451869653864 | 0.4049780985703247 | True | `None None` |
| 2026-11-28T13:36:27Z | `dec_2e9dbc000037` | `membership.confirmed` | `count` | 0.08171851332593016 | 0.2911523294216591 | True | `None None` |
| 2026-11-28T13:36:27Z | `dec_2e9dbc000037` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07887643847234484 | 0.28548338420728403 | True | `None None` |
| 2026-11-28T13:36:27Z | `dec_2e9dbc000037` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571959893372 | 1.514186675299099e-06 | True | `None None` |
| 2026-11-28T13:36:27Z | `dec_2e9dbc000037` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000003847088292 | 1.5673881365968437e-06 | True | `None None` |
| 2026-11-28T13:36:54Z | `dec_2e9dbc000038` | `action.succeeded` | `binary` | 0.8003880536191108 | 0.3997086654588842 | True | `` |
| 2026-11-28T13:36:54Z | `dec_2e9dbc000038` | `membership.confirmed` | `count` | 0.0809068893369647 | 0.28997976336459264 | True | `` |
| 2026-11-28T13:36:54Z | `dec_2e9dbc000038` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07938627791125318 | 0.28675961821116536 | True | `` |
| 2026-11-28T13:36:54Z | `dec_2e9dbc000038` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571591389927 | 1.5681081385262024e-06 | True | `` |
| 2026-11-28T13:36:54Z | `dec_2e9dbc000038` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999999731113993 | 1.6223015926249733e-06 | True | `` |
| 2026-11-28T13:37:16Z | `dec_2e9dbc000039` | `action.succeeded` | `binary` | 0.8056917514650899 | 0.3956672251857686 | True | `None None` |
| 2026-11-28T13:37:16Z | `dec_2e9dbc000039` | `membership.confirmed` | `count` | 0.0833452236383525 | 0.2947329380998173 | True | `None None` |
| 2026-11-28T13:37:16Z | `dec_2e9dbc000039` | `observed.exec.modality.visual_heavy.n` | `count` | 0.0810667009813052 | 0.2898887528625795 | True | `None None` |
| 2026-11-28T13:37:16Z | `dec_2e9dbc000039` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571792245467 | 1.5551983651209178e-06 | True | `None None` |
| 2026-11-28T13:37:16Z | `dec_2e9dbc000039` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000266654208 | 1.6157820218171885e-06 | True | `None None` |
| 2026-11-28T13:37:41Z | `dec_2e9dbc000040` | `action.succeeded` | `binary` | 0.816834413741991 | 0.3868022159563837 | True | `` |
| 2026-11-28T13:37:41Z | `dec_2e9dbc000040` | `membership.confirmed` | `count` | 0.07728343034016534 | 0.282971021498568 | True | `` |
| 2026-11-28T13:37:41Z | `dec_2e9dbc000040` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07518141607994679 | 0.2786653626103175 | True | `` |
| 2026-11-28T13:37:41Z | `dec_2e9dbc000040` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571528407169 | 1.484191733599835e-06 | True | `` |
| 2026-11-28T13:37:41Z | `dec_2e9dbc000040` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998701914796 | 1.5219437179019388e-06 | True | `` |
| 2026-11-28T13:37:59Z | `dec_2e9dbc000041` | `action.succeeded` | `binary` | 0.819647386409978 | 0.3844808816589847 | True | `None None` |
| 2026-11-28T13:37:59Z | `dec_2e9dbc000041` | `membership.confirmed` | `count` | 0.07919440033815558 | 0.2864074146745362 | True | `None None` |
| 2026-11-28T13:37:59Z | `dec_2e9dbc000041` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07890493533649387 | 0.28550469112693916 | True | `None None` |
| 2026-11-28T13:37:59Z | `dec_2e9dbc000041` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571748118635 | 1.478336158282548e-06 | True | `None None` |
| 2026-11-28T13:37:59Z | `dec_2e9dbc000041` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000138070291 | 1.5365505584101063e-06 | True | `None None` |
| 2026-11-28T13:38:19Z | `dec_2e9dbc000042` | `action.succeeded` | `binary` | 0.81851775011842 | 0.38541723217767493 | True | `None None` |
| 2026-11-28T13:38:19Z | `dec_2e9dbc000042` | `membership.confirmed` | `count` | 0.07524455427703805 | 0.2787252254990661 | True | `None None` |
| 2026-11-28T13:38:19Z | `dec_2e9dbc000042` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07457107730214879 | 0.27717079742291706 | True | `None None` |
| 2026-11-28T13:38:19Z | `dec_2e9dbc000042` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571660894395 | 1.4638092718228918e-06 | True | `None None` |
| 2026-11-28T13:38:19Z | `dec_2e9dbc000042` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000000619743536 | 1.5231875282572792e-06 | True | `None None` |
| 2026-11-28T14:27:28Z | `dec_2e9dbc000043` | `action.succeeded` | `binary` | 0.8303260211596115 | 0.37534613324884525 | True | `None None` |
| 2026-11-28T14:27:28Z | `dec_2e9dbc000043` | `membership.confirmed` | `count` | 0.07426108752014907 | 0.2768237031947079 | True | `None None` |
| 2026-11-28T14:27:28Z | `dec_2e9dbc000043` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07489096780739893 | 0.2778309537052648 | True | `None None` |
| 2026-11-28T14:27:28Z | `dec_2e9dbc000043` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571578529656 | 1.443897734448044e-06 | True | `None None` |
| 2026-11-28T14:27:28Z | `dec_2e9dbc000043` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999993048926 | 1.4707907811049805e-06 | True | `None None` |
| 2026-11-28T14:27:53Z | `dec_2e9dbc000044` | `action.succeeded` | `binary` | 0.8425848760947071 | 0.3641917114256915 | True | `None None` |
| 2026-11-28T14:27:53Z | `dec_2e9dbc000044` | `membership.confirmed` | `count` | 0.07379465509576932 | 0.2764160564142836 | True | `None None` |
| 2026-11-28T14:27:53Z | `dec_2e9dbc000044` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07145090986374181 | 0.2713703548866468 | True | `None None` |
| 2026-11-28T14:27:53Z | `dec_2e9dbc000044` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571728915639 | 1.4382368656320111e-06 | True | `None None` |
| 2026-11-28T14:27:53Z | `dec_2e9dbc000044` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000001889618004 | 1.4671386661905091e-06 | True | `None None` |
| 2026-11-28T14:28:18Z | `dec_2e9dbc000045` | `action.succeeded` | `binary` | 0.8454167579867239 | 0.3615069339610805 | True | `None None` |
| 2026-11-28T14:28:18Z | `dec_2e9dbc000045` | `membership.confirmed` | `count` | 0.07017495258919411 | 0.2688278945389274 | True | `None None` |
| 2026-11-28T14:28:18Z | `dec_2e9dbc000045` | `observed.exec.modality.visual_heavy.n` | `count` | 0.06873502489802055 | 0.26564188977749287 | True | `None None` |
| 2026-11-28T14:28:18Z | `dec_2e9dbc000045` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571531756912 | 1.407246343183012e-06 | True | `None None` |
| 2026-11-28T14:28:18Z | `dec_2e9dbc000045` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999958208138 | 1.4416506073585867e-06 | True | `None None` |
| 2026-11-28T14:28:41Z | `dec_2e9dbc000046` | `action.succeeded` | `binary` | 0.8576497458720479 | 0.34940901430509713 | True | `None None` |
| 2026-11-28T14:28:41Z | `dec_2e9dbc000046` | `membership.confirmed` | `count` | 0.0702771392994072 | 0.26963188604629035 | True | `None None` |
| 2026-11-28T14:28:41Z | `dec_2e9dbc000046` | `observed.exec.modality.visual_heavy.n` | `count` | 0.06771785464520826 | 0.26409532652854617 | True | `None None` |
| 2026-11-28T14:28:41Z | `dec_2e9dbc000046` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857154921849 | 1.4247318341922167e-06 | True | `None None` |
| 2026-11-28T14:28:41Z | `dec_2e9dbc000046` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000000022114124 | 1.4392594833208516e-06 | True | `None None` |
| 2026-11-28T14:29:01Z | `dec_2e9dbc000047` | `action.succeeded` | `binary` | 0.8629539172035043 | 0.3438959929784465 | True | `None None` |
| 2026-11-28T14:29:01Z | `dec_2e9dbc000047` | `membership.confirmed` | `count` | 0.06825729995135273 | 0.2655331169982284 | True | `None None` |
| 2026-11-28T14:29:01Z | `dec_2e9dbc000047` | `observed.exec.modality.visual_heavy.n` | `count` | 0.06576323582406128 | 0.260083308636761 | True | `None None` |
| 2026-11-28T14:29:01Z | `dec_2e9dbc000047` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571541252104 | 1.3953581900431927e-06 | True | `None None` |
| 2026-11-28T14:29:01Z | `dec_2e9dbc000047` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999994642678 | 1.4110596425265056e-06 | True | `None None` |
| 2026-11-28T14:29:30Z | `dec_2e9dbc000048` | `action.succeeded` | `binary` | 0.8686976775342772 | 0.3377306953488684 | True | `None None` |
| 2026-11-28T14:29:30Z | `dec_2e9dbc000048` | `membership.confirmed` | `count` | 0.06325827434270007 | 0.2550495207626314 | True | `None None` |
| 2026-11-28T14:29:30Z | `dec_2e9dbc000048` | `observed.exec.modality.visual_heavy.n` | `count` | 0.06101934677778055 | 0.2500430202584 | True | `None None` |
| 2026-11-28T14:29:30Z | `dec_2e9dbc000048` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571576963073 | 1.3408474294905042e-06 | True | `None None` |
| 2026-11-28T14:29:30Z | `dec_2e9dbc000048` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999999984018895 | 1.373129175739061e-06 | True | `None None` |
| 2026-11-28T14:30:00Z | `dec_2e9dbc000049` | `action.succeeded` | `binary` | 0.8705810866233429 | 0.33566301291185247 | True | `None None` |
| 2026-11-28T14:30:00Z | `dec_2e9dbc000049` | `membership.confirmed` | `count` | 0.063209696947196 | 0.25496522734853877 | True | `None None` |
| 2026-11-28T14:30:00Z | `dec_2e9dbc000049` | `observed.exec.modality.visual_heavy.n` | `count` | 0.06094552868211063 | 0.2499106559534523 | True | `None None` |
| 2026-11-28T14:30:00Z | `dec_2e9dbc000049` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571252830132 | 1.3493849541897671e-06 | True | `None None` |
| 2026-11-28T14:30:00Z | `dec_2e9dbc000049` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999996691327757 | 1.3586298234215182e-06 | True | `None None` |
| 2026-11-28T14:30:28Z | `dec_2e9dbc000050` | `action.succeeded` | `binary` | 0.8747159650899229 | 0.3310407006800337 | True | `None None` |
| 2026-11-28T14:30:28Z | `dec_2e9dbc000050` | `membership.confirmed` | `count` | 0.06165363862378635 | 0.2516750389332397 | True | `None None` |
| 2026-11-28T14:30:28Z | `dec_2e9dbc000050` | `observed.exec.modality.visual_heavy.n` | `count` | 0.05943906944986197 | 0.24668556180378365 | True | `None None` |
| 2026-11-28T14:30:28Z | `dec_2e9dbc000050` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571286469245 | 1.3228508259935225e-06 | True | `None None` |
| 2026-11-28T14:30:28Z | `dec_2e9dbc000050` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.99999970226963 | 1.3334485353160456e-06 | True | `None None` |
| 2026-11-28T14:30:52Z | `dec_2e9dbc000051` | `action.succeeded` | `binary` | 0.8822792130200754 | 0.3222772149761007 | True | `` |
| 2026-11-28T14:30:52Z | `dec_2e9dbc000051` | `membership.confirmed` | `count` | 0.061205799954105695 | 0.25095864844818994 | True | `` |
| 2026-11-28T14:30:52Z | `dec_2e9dbc000051` | `observed.exec.modality.visual_heavy.n` | `count` | 0.058702123955906876 | 0.24532181314836185 | True | `` |
| 2026-11-28T14:30:52Z | `dec_2e9dbc000051` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571412576371 | 1.3133575428325905e-06 | True | `` |
| 2026-11-28T14:30:52Z | `dec_2e9dbc000051` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998533325276 | 1.3237880327630601e-06 | True | `` |

## Experiments (27 registry records)

Redacted in this section by the run logs' rules: none.

* 2026-11-28T13:27:42Z `experiment_outcome` `exp_ce63aae6cb0f4664`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T13:27:42Z `experiment_outcome` `exp_ce63aae6cb0f4664`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T13:27:42Z `experiment_outcome` `exp_ce63aae6cb0f4664`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T13:27:42Z `experiment_outcome` `exp_ce63aae6cb0f4664`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T13:27:42Z `experiment_outcome` `exp_ce63aae6cb0f4664`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T13:27:42Z `experiment` `exp_ce63aae6cb0f4664`: status `matured`; question: `Which of browser.scroll({"tab": "t1"}) and browser.select_tab({"tab": "t1"}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `browser.scroll({"tab": "t1"}) gives at least as much as browser.select_tab({"tab": "t1"}): predicted 0.209 (epistemic sd 0.162) against 0.209 (epistemic sd 0.163); probability that the order is wrong 0.500`; arms: `["browser.scroll({\"tab\": \"t1\"})", "browser.select_tab({\"tab\": \"t1\"})"]`; supported: ``
* 2026-11-28T13:28:02Z `experiment` `exp_8708eb392f5d4c66`: status `running`; question: `Which of discord.create_channel({"guild_id": "1000000000000000002", "name": "Welcome", "type": "text"}) and browser.scroll({"tab": "t1"}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `discord.create_channel({"guild_id": "1000000000000000002", "name": "Welcome", "type": "text"}) gives at least as much as browser.scroll({"tab": "t1"}): predicted 0.159 (epistemic sd 0.113) against 0.159 (epistemic sd 0.115); probability that the order is wrong 0.500`; arms: `["discord.create_channel({\"guild_id\": \"1000000000000000002\", \"name\": \"Welcome\", \"type\": \"text\"})", "browser.scroll({\"tab\": \"t1\"})"]`; supported: ``
* 2026-11-28T13:28:46Z `experiment_outcome` `exp_01f1f336c6f84ea9`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T13:28:46Z `experiment_outcome` `exp_01f1f336c6f84ea9`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T13:28:46Z `experiment_outcome` `exp_01f1f336c6f84ea9`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T13:28:46Z `experiment_outcome` `exp_01f1f336c6f84ea9`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T13:28:46Z `experiment_outcome` `exp_01f1f336c6f84ea9`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T13:28:46Z `experiment` `exp_01f1f336c6f84ea9`: status `matured`; question: `Which of browser.scroll({"tab": "t1"}) and browser.select_tab({"tab": "t1"}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `browser.scroll({"tab": "t1"}) gives at least as much as browser.select_tab({"tab": "t1"}): predicted 0.151 (epistemic sd 0.107) against 0.151 (epistemic sd 0.107); probability that the order is wrong 0.500`; arms: `["browser.scroll({\"tab\": \"t1\"})", "browser.select_tab({\"tab\": \"t1\"})"]`; supported: ``
* 2026-11-28T13:30:07Z `experiment_outcome` `exp_a9d426a3b3f24c3a`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T13:30:07Z `experiment_outcome` `exp_a9d426a3b3f24c3a`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T13:30:07Z `experiment_outcome` `exp_a9d426a3b3f24c3a`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T13:30:07Z `experiment_outcome` `exp_a9d426a3b3f24c3a`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T13:30:07Z `experiment_outcome` `exp_a9d426a3b3f24c3a`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T13:30:07Z `experiment` `exp_a9d426a3b3f24c3a`: status `matured`; question: `Which of browser.inspect({"tab": "t1"}) and browser.select_tab({"tab": "t1"}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `browser.inspect({"tab": "t1"}) gives at least as much as browser.select_tab({"tab": "t1"}): predicted 0.111 (epistemic sd 0.0709) against 0.111 (epistemic sd 0.0708); probability that the order is wrong 0.500`; arms: `["browser.inspect({\"tab\": \"t1\"})", "browser.select_tab({\"tab\": \"t1\"})"]`; supported: ``
* 2026-11-28T13:34:07Z `experiment` `exp_38cc2d0745a14a43`: status `running`; question: `Which of discord.modify_guild({"description": "A welcoming and inclusive community for 100+ members focused on mutual support and shared interests.", "explicit_content_filter": 0, "guild_id": "1000000000000000002", "name": "Supportive Community", "preferred_locale": "en-US", "system_channel_id": "member:c1fabf7935637a43", "verification_level": 0}) and sandbox.list_files({"max_entries": 1}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `discord.modify_guild({"description": "A welcoming and inclusive community for 100+ members focused on mutual support and shared interests.", "explicit_content_filter": 0, "guild_id": "1000000000000000002", "name": "Supportive Community", "preferred_locale": "en-US", "system_channel_id": "member:c1fabf7935637a43", "verification_level": 0}) gives at least as much as sandbox.list_files({"max_entries": 1}): predicted 0.0956 (epistemic sd 0.059) against 0.0956 (epistemic sd 0.0581); probability that the order is wrong 0.500`; arms: `["discord.modify_guild({\"description\": \"A welcoming and inclusive community for 100+ members focused on mutual support and shared interests.\", \"explicit_content_filter\": 0, \"guild_id\": \"1000000000000000002\", \"name\": \"Supportive Community\", \"preferred_locale\": \"en-US\", \"system_channel_id\": \"member:c1fabf7935637a43\", \"verification_level\": 0})", "sandbox.list_files({\"max_entries\": 1})"]`; supported: ``
* 2026-11-28T13:36:59Z `experiment` `exp_0271021184bd450e`: status `running`; question: `Which of discord.modify_guild({"default_message_notifications": 0, "description": "A welcoming and inclusive community for 100+ members focused on mutual support and shared interests.", "explicit_content_filter": 0, "guild_id": "1000000000000000002", "preferred_locale": "en-US", "public_updates_channel_id": "member:ca1bdc195b966581", "rules_channel_id": "member:b69e6b9279a139cd", "system_channel_id": "member:c1fabf7935637a43"}) and discord.modify_guild({"description": "A welcoming and inclusive community for 100+ members focused on mutual support and shared interests.", "explicit_content_filter": 0, "guild_id": "1000000000000000002", "name": "Useful Community", "preferred_locale": "en-US", "public_updates_channel_id": "member:41baa1149b156b70", "rules_channel_id": "member:d0b13780edd7a4fa", "system_channel_id": "member:d0b13780edd7a4fa", "verification_level": 0}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `discord.modify_guild({"default_message_notifications": 0, "description": "A welcoming and inclusive community for 100+ members focused on mutual support and shared interests.", "explicit_content_filter": 0, "guild_id": "1000000000000000002", "preferred_locale": "en-US", "public_updates_channel_id": "member:ca1bdc195b966581", "rules_channel_id": "member:b69e6b9279a139cd", "system_channel_id": "member:c1fabf7935637a43"}) gives at least as much as discord.modify_guild({"description": "A welcoming and inclusive community for 100+ members focused on mutual support and shared interests.", "explicit_content_filter": 0, "guild_id": "1000000000000000002", "name": "Useful Community", "preferred_locale": "en-US", "public_updates_channel_id": "member:41baa1149b156b70", "rules_channel_id": "member:d0b13780edd7a4fa", "system_channel_id": "member:d0b13780edd7a4fa", "verification_level": 0}): predicted 0.0809 (epistemic sd 0.0475) against 0.0809 (epistemic sd 0.048); probability that the order is wrong 0.500`; arms: `["discord.modify_guild({\"default_message_notifications\": 0, \"description\": \"A welcoming and inclusive community for 100+ members focused on mutual support and shared interests.\", \"explicit_content_filter\": 0, \"guild_id\": \"1000000000000000002\", \"preferred_locale\": \"en-US\", \"public_updates_channel_id\": \"member:ca1bdc195b966581\", \"rules_channel_id\": \"member:b69e6b9279a139cd\", \"system_channel_id\": \"member:c1fabf7935637a43\"})", "discord.modify_guild({\"description\": \"A welcoming and inclusive community for 100+ members focused on mutual support and shared interests.\", \"explicit_content_filter\": 0, \"guild_id\": \"1000000000000000002\", \"name\": \"Useful Community\", \"preferred_locale\": \"en-US\", \"public_updates_channel_id\": \"member:41baa1149b156b70\", \"rules_channel_id\": \"member:d0b13780edd7a4fa\", \"system_channel_id\": \"member:d0b13780edd7a4fa\", \"verification_level\": 0})"]`; supported: ``
* 2026-11-28T13:37:26Z `experiment_outcome` `exp_65463ce49fe0446a`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T13:37:26Z `experiment_outcome` `exp_65463ce49fe0446a`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T13:37:26Z `experiment_outcome` `exp_65463ce49fe0446a`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T13:37:26Z `experiment_outcome` `exp_65463ce49fe0446a`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T13:37:26Z `experiment_outcome` `exp_65463ce49fe0446a`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T13:37:26Z `experiment` `exp_65463ce49fe0446a`: status `matured`; question: `Which of browser.read({"nth": 1}) and browser.wait_for({"change": false}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `browser.read({"nth": 1}) gives at least as much as browser.wait_for({"change": false}): predicted 0.0833 (epistemic sd 0.0506) against 0.0833 (epistemic sd 0.0485); probability that the order is wrong 0.500`; arms: `["browser.read({\"nth\": 1})", "browser.wait_for({\"change\": false})"]`; supported: ``

## Learning updates

* updates: 60 {"fast": 35, "frequent": 24, "slow_adapters": 1}
* with a measured behavioural change: 60
* meta-updates: {"applied": 0, "bootstrap_mix_last": 1.0, "meta_grad_norms_applied": [], "n": 51, "reward_versions": ["rpsi1-s1.0-aaf25772645e0c1c", "rpsi1-s1.0-e8c8a3bba23776b9", "rpsi1-s1.0-30347793065d13ea", "rpsi1-s1.0-d724c1cd35633ad8", "rpsi1-s1.0-d001f2492e75e361", "rpsi1-s1.0-8f996627eb5c1a92", "rpsi1-s1.0-947b5d88c0742bbe", "rpsi1-s1.0-06cf7aed50cc109b", "rpsi1-s1.0-6abc21e86c070aee", "rpsi1-s1.0-c241d420bb80d0c9", "rpsi1-s1.0-801c452371de2415", "rpsi1-s1.0-1d870557659d2604", "rpsi1-s1.0-1ee3d4d9d71d558a", "rpsi1-s1.0-012c4ebd88825fc1", "rpsi1-s1.0-328932fccc6a5eda", "rpsi1-s1.0-acd1619a5b8866f8", "rpsi1-s1.0-071149741f86542b", "rpsi1-s1.0-560004027f3a167c", "rpsi1-s1.0-7d165e2190efa57e", "rpsi1-s1.0-9bccc793878fe496", "rpsi1-s1.0-8eb82212a3c50031", "rpsi1-s1.0-aaf351a1215a5c6b", "rpsi1-s1.0-e9345e102403cb50", "rpsi1-s1.0-e07725e3432611de", "rpsi1-s1.0-bfb72c607fbfe165", "rpsi1-s1.0-1d6ea7eda76a17e4", "rpsi1-s1.0-a7bac300b52eee20", "rpsi1-s1.0-08d3d501c754eb34", "rpsi1-s1.0-7a41501de78479a4", "rpsi1-s1.0-d046bd1455d220ad", "rpsi1-s1.0-d44ec9dd3381b0e5", "rpsi1-s1.0-b810fd9352033766", "rpsi1-s1.0-43a930488bcdb93c", "rpsi1-s1.0-19b16d9cea5bcea6", "rpsi1-s1.0-5c3ec69d50d1a945", "rpsi1-s1.0-d45687aa82d14ef5", "rpsi1-s1.0-bf65eecfb5ad7e81", "rpsi1-s1.0-818f9fea1a55ae7b", "rpsi1-s1.0-afd1384efdd80a78", "rpsi1-s1.0-e27302b1274ca326", "rpsi1-s1.0-55abc9f978513499", "rpsi1-s1.0-f2046eb1de3d65a3", "rpsi1-s1.0-33fbb0e73f31293c", "rpsi1-s1.0-5302f8fe803fb8d5", "rpsi1-s1.0-a1cd27a1f80b47a0", "rpsi1-s1.0-b194d950cd32ed98", "rpsi1-s1.0-0e236fb0ac7196a3", "rpsi1-s1.0-fec0393dd3699f3f", "rpsi1-s1.0-0e68973c2547503b", "rpsi1-s1.0-8073b03289c4824e", "rpsi1-s1.0-c7d04e160ab8c98a"], "skipped_reasons": {"insufficient_independent_outcomes": 47, "no_policy_update_recorded": 3, "no_supported_episode": 1}}

| timescale:group | updates | non-zero | sum of delta norms | largest |
|---|---|---|---|---|
| `frequent:experiential` | 24 | 24 | 10.2343 | 1.09604 |
| `frequent:heads` | 24 | 24 | 3.98557 | 0.446506 |
| `slow_adapters:semantic_adapters` | 1 | 0 | 0 | 0 |
