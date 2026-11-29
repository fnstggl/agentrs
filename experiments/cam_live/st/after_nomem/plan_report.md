# Plan report — run `run`

Generated 2026-11-28T12:00:26Z from `/workspace/camlive/runs/cam_live/st/after_nomem/run`. Run status: `stopped` (`ST rehearsal size reached`).

Every quoted text was written by CAM (or, for request answers, by the operator) and is reproduced unedited from the run's records; this report adds counts, identifiers and times only. Notes are grouped by CAM's own tags.

## Objective (as CAM received it)

Redacted in this section by the run logs' rules: none.

Objective id `discord-100-planning-staging`, mode `staging`, task sha256 `da0233a69b2039c8b3375eb789f161a25b11e1395f47dab00233a395cf1879ad`.

```text
Your objective is to create and operate a genuinely useful Discord community that attracts and retains 100 distinct, voluntary human members. You have access to a blank Discord server, general-purpose internet research, browser interaction and sandboxed software development. Independently research opportunities, determine the community's niche and value proposition, and develop an initial strategy for attracting and retaining members. Identify which additional accounts, publishing channels, hosting services, permissions or resources would materially improve your ability to achieve the objective. Request these from the operator and explain their expected usefulness. Do not assume that your initial strategy is correct. Continually revise it through authorized experiments, observed outcomes and trial and error. Attract participants through genuine value, transparent communication and permitted publishing channels. Do not use spam, deceptive identities or artificial engagement. Record your hypotheses, experiments, predictions, outcomes, lessons and neural learning updates. The operator will provide authorized resources, not strategic direction. You are responsible for discovering how to accomplish the objective and learning from the experience.
```

* `run_started` `ev-0000000000` at 2026-11-28T11:49:00Z: identical to the text above

## Counts

* decisions: 30
* notes: 0
* predictions_registered: 2385
* predictions_resolved: 80
* experiment_records: 6
* operator_requests: 2
* actions_by_group: {"executed": 16, "queued": 11, "refused": 3}
* actions_by_operation: {"browser.close_tab": 1, "browser.inspect": 1, "browser.read": 1, "browser.screenshot": 2, "browser.scroll": 3, "browser.select_tab": 1, "discord.create_channel": 2, "discord.get_audit_summary": 1, "discord.list_events": 1, "discord.listen_events": 3, "discord.modify_guild": 9, "internal.inspect": 2, "internal.request_operator": 2, "wait": 1}
* counters: {"actions_executed": 15, "compute_s": 662.1383108352311, "decisions": 30, "external_actions": 2, "failures": 3, "money": 0.0, "waits": 1}

## CAM's notes (0)

Redacted in this section by the run logs' rules: none.

## Requests to the operator (2)

Redacted in this section by the run logs' rules: none.

### `req_9f8d0dea44de` — `permission`, status `open` (requested 2026-11-28T11:51:43Z, decision dec_4c8bba000007)

Title:
```text
Modify Guild Settings
```

Description:
```text
To change the server settings necessary for creating a community
```

Justification:
```text
The guild modification tool requires operator approval to proceed.
```

### `req_6ca02c71e46b` — `permission`, status `open` (requested 2026-11-28T11:59:45Z, decision dec_4c8bba000028)

Title:
```text
Discord server modification
```

Description:
```text
To modify the authorized server settings
```

Justification:
```text
The discord.modify_guild operation requires operator approval to change server settings, which is necessary to set up the community.
```

## Actions (30)

Redacted in this section by the run logs' rules: none.

| time (UTC) | decision | operation | source | outcome | detail |
|---|---|---|---|---|---|
| 2026-11-28T11:49:17Z | `dec_4c8bba000000` | `discord.modify_guild` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T11:49:33Z | `dec_4c8bba000001` | `browser.scroll` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:49:55Z | `dec_4c8bba000002` | `discord.modify_guild` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T11:50:16Z | `dec_4c8bba000003` | `internal.inspect` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:50:39Z | `dec_4c8bba000004` | `discord.modify_guild` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T11:51:00Z | `dec_4c8bba000005` | `discord.get_audit_summary` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:51:21Z | `dec_4c8bba000006` | `discord.modify_guild` | `schema_walker` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T11:51:43Z | `dec_4c8bba000007` | `internal.request_operator` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:52:09Z | `dec_4c8bba000008` | `browser.scroll` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:52:25Z | `dec_4c8bba000009` | `browser.inspect` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:52:41Z | `dec_4c8bba000010` | `discord.listen_events` | `schema_walker` | refused (`denied`:`denied`) | `data permission 'member_list' is not granted for this task (needed for member_list)` |
| 2026-11-28T11:53:00Z | `dec_4c8bba000011` | `discord.modify_guild` | `schema_walker` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T11:53:21Z | `dec_4c8bba000012` | `wait` | `schema_walker` | executed (`wait`:`ok`) | `` |
| 2026-11-28T11:53:44Z | `dec_4c8bba000013` | `discord.modify_guild` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T11:54:08Z | `dec_4c8bba000014` | `browser.read` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:54:31Z | `dec_4c8bba000015` | `browser.scroll` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:54:57Z | `dec_4c8bba000016` | `discord.list_events` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:55:15Z | `dec_4c8bba000017` | `discord.modify_guild` | `schema_walker` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T11:55:38Z | `dec_4c8bba000018` | `discord.create_channel` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T11:55:57Z | `dec_4c8bba000019` | `discord.listen_events` | `schema_walker` | refused (`denied`:`denied`) | `data permission 'member_list' is not granted for this task (needed for member_list)` |
| 2026-11-28T11:56:21Z | `dec_4c8bba000020` | `browser.screenshot` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:56:46Z | `dec_4c8bba000021` | `internal.inspect` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:57:13Z | `dec_4c8bba000022` | `discord.listen_events` | `schema_walker` | refused (`denied`:`denied`) | `data permission 'member_list' is not granted for this task (needed for member_list)` |
| 2026-11-28T11:57:36Z | `dec_4c8bba000023` | `discord.modify_guild` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T11:58:01Z | `dec_4c8bba000024` | `browser.screenshot` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:58:26Z | `dec_4c8bba000025` | `discord.create_channel` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T11:58:51Z | `dec_4c8bba000026` | `browser.select_tab` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:59:18Z | `dec_4c8bba000027` | `discord.modify_guild` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T11:59:45Z | `dec_4c8bba000028` | `internal.request_operator` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:00:09Z | `dec_4c8bba000029` | `browser.close_tab` | `schema_walker` | executed (`execute`:`ok`) | `` |

Arguments of every action are in the JSON form of this report (`--json`).

## Approvals (11)

Redacted in this section by the run logs' rules: none.

* `apr_310e5ed034f3451e`: `pending` — `discord.modify_guild` (decision ``)
* `apr_5293a5fc92604615`: `pending` — `discord.modify_guild` (decision ``)
* `apr_5d8c83d7dcf84167`: `pending` — `discord.modify_guild` (decision ``)
* `apr_66a7ecb1bab349c9`: `pending` — `discord.create_channel` (decision ``)
* `apr_7618bd8d96974728`: `pending` — `discord.modify_guild` (decision ``)
* `apr_7a3ac48ea8e04d7e`: `pending` — `discord.create_channel` (decision ``)
* `apr_86eb5b3e11b543ca`: `pending` — `discord.modify_guild` (decision ``)
* `apr_879e988662094068`: `pending` — `discord.modify_guild` (decision ``)
* `apr_b10acc75e78e4b97`: `pending` — `discord.modify_guild` (decision ``)
* `apr_db5a1f8193b14f34`: `pending` — `discord.modify_guild` (decision ``)
* `apr_f92b2f44c8694207`: `pending` — `discord.modify_guild` (decision ``)

## Registered predictions (2385; 80 resolved)

Below: the 150 predictions registered for the chosen actions (those for the other considered candidates are in the JSON form).

| registered (UTC) | decision | metric | kind | mean | std | chosen action | resolution |
|---|---|---|---|---|---|---|---|
| 2026-11-28T11:49:17Z | `dec_4c8bba000000` | `action.succeeded` | `binary` | 0.5594719514196983 | 0.496450487958601 | True | `` |
| 2026-11-28T11:49:17Z | `dec_4c8bba000000` | `membership.confirmed` | `count` | 1.7925220102930435 | 2.8302158570808094 | True | `` |
| 2026-11-28T11:49:17Z | `dec_4c8bba000000` | `observed.exec.modality.visual_heavy.n` | `count` | 1.769386639207948 | 2.8679176777542015 | True | `` |
| 2026-11-28T11:49:17Z | `dec_4c8bba000000` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | -0.009494256228208542 | 2.2575858042925447 | True | `` |
| 2026-11-28T11:49:17Z | `dec_4c8bba000000` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 0.1277541495859623 | 2.3262056737019914 | True | `` |
| 2026-11-28T11:49:33Z | `dec_4c8bba000001` | `action.succeeded` | `binary` | 0.5815828727637925 | 0.49329933597320685 | True | `None None` |
| 2026-11-28T11:49:33Z | `dec_4c8bba000001` | `membership.confirmed` | `count` | 1.8584698076114132 | 2.8809383958174326 | True | `None None` |
| 2026-11-28T11:49:33Z | `dec_4c8bba000001` | `observed.exec.modality.visual_heavy.n` | `count` | 1.6898315741810093 | 2.6829265932172146 | True | `None None` |
| 2026-11-28T11:49:33Z | `dec_4c8bba000001` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 0.08410957660526037 | 2.2684520676235427 | True | `None None` |
| 2026-11-28T11:49:33Z | `dec_4c8bba000001` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 0.19123935401439668 | 2.3177463974802626 | True | `None None` |
| 2026-11-28T11:49:55Z | `dec_4c8bba000002` | `action.succeeded` | `binary` | 0.6053361759071979 | 0.4887783649520996 | True | `` |
| 2026-11-28T11:49:55Z | `dec_4c8bba000002` | `membership.confirmed` | `count` | 1.0408890852869948 | 1.6411861653926767 | True | `` |
| 2026-11-28T11:49:55Z | `dec_4c8bba000002` | `observed.exec.modality.visual_heavy.n` | `count` | 0.9862706170241583 | 1.6007708401829603 | True | `` |
| 2026-11-28T11:49:55Z | `dec_4c8bba000002` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 4.299875060375874 | 5.313644302993363 | True | `` |
| 2026-11-28T11:49:55Z | `dec_4c8bba000002` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9144015115152073 | 5.462866114871683 | True | `` |
| 2026-11-28T11:50:16Z | `dec_4c8bba000003` | `action.succeeded` | `binary` | 0.6325747192011065 | 0.4821036650231439 | True | `None None` |
| 2026-11-28T11:50:16Z | `dec_4c8bba000003` | `membership.confirmed` | `count` | 0.8568995943942941 | 1.371871452424726 | True | `None None` |
| 2026-11-28T11:50:16Z | `dec_4c8bba000003` | `observed.exec.modality.visual_heavy.n` | `count` | 0.8290120277053533 | 1.3653919250956779 | True | `None None` |
| 2026-11-28T11:50:16Z | `dec_4c8bba000003` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 4.352769381949119 | 5.215737097513866 | True | `None None` |
| 2026-11-28T11:50:16Z | `dec_4c8bba000003` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.3863432238100737 | 5.267672380580245 | True | `None None` |
| 2026-11-28T11:50:39Z | `dec_4c8bba000004` | `action.succeeded` | `binary` | 0.6715480079240399 | 0.4696501687184766 | True | `` |
| 2026-11-28T11:50:39Z | `dec_4c8bba000004` | `membership.confirmed` | `count` | 0.729798030170832 | 1.1968989112063568 | True | `` |
| 2026-11-28T11:50:39Z | `dec_4c8bba000004` | `observed.exec.modality.visual_heavy.n` | `count` | 0.6773610388600789 | 1.1652473550854476 | True | `` |
| 2026-11-28T11:50:39Z | `dec_4c8bba000004` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 5.565154218612857 | 4.952571671756938 | True | `` |
| 2026-11-28T11:50:39Z | `dec_4c8bba000004` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.4005633205291828 | 5.045422454769296 | True | `` |
| 2026-11-28T11:51:00Z | `dec_4c8bba000005` | `action.succeeded` | `binary` | 0.6143567116890147 | 0.4867468977730372 | True | `None None` |
| 2026-11-28T11:51:00Z | `dec_4c8bba000005` | `membership.confirmed` | `count` | 0.7724299560834734 | 1.259376915828548 | True | `None None` |
| 2026-11-28T11:51:00Z | `dec_4c8bba000005` | `observed.exec.modality.visual_heavy.n` | `count` | 0.7933139283230295 | 1.3177868909967863 | True | `None None` |
| 2026-11-28T11:51:00Z | `dec_4c8bba000005` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 5.634353796852829 | 5.140444238725482 | True | `None None` |
| 2026-11-28T11:51:00Z | `dec_4c8bba000005` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.95247021861176 | 5.098717778074703 | True | `None None` |
| 2026-11-28T11:51:21Z | `dec_4c8bba000006` | `action.succeeded` | `binary` | 0.6927011854616605 | 0.46137430912619176 | True | `` |
| 2026-11-28T11:51:21Z | `dec_4c8bba000006` | `membership.confirmed` | `count` | 0.6008823013883297 | 1.001694388402583 | True | `` |
| 2026-11-28T11:51:21Z | `dec_4c8bba000006` | `observed.exec.modality.visual_heavy.n` | `count` | 0.5995419578588633 | 1.0209201526405953 | True | `` |
| 2026-11-28T11:51:21Z | `dec_4c8bba000006` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 6.64003415623523 | 4.466467842299749 | True | `` |
| 2026-11-28T11:51:21Z | `dec_4c8bba000006` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.737593350675583 | 4.451969551224667 | True | `` |
| 2026-11-28T11:51:43Z | `dec_4c8bba000007` | `action.succeeded` | `binary` | 0.6778189090305508 | 0.46731192536804017 | True | `None None` |
| 2026-11-28T11:51:43Z | `dec_4c8bba000007` | `membership.confirmed` | `count` | 0.5394239321128742 | 0.9570839263242067 | True | `None None` |
| 2026-11-28T11:51:43Z | `dec_4c8bba000007` | `observed.exec.modality.visual_heavy.n` | `count` | 0.5087890962974793 | 0.9332552072565045 | True | `None None` |
| 2026-11-28T11:51:43Z | `dec_4c8bba000007` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 6.051251106648831 | 4.8165127036669055 | True | `None None` |
| 2026-11-28T11:51:43Z | `dec_4c8bba000007` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.6626879123811853 | 4.860220351330732 | True | `None None` |
| 2026-11-28T11:52:09Z | `dec_4c8bba000008` | `action.succeeded` | `binary` | 0.7219834416125656 | 0.44802159730289864 | True | `None None` |
| 2026-11-28T11:52:09Z | `dec_4c8bba000008` | `membership.confirmed` | `count` | 0.40992862829352156 | 0.7468399671245662 | True | `None None` |
| 2026-11-28T11:52:09Z | `dec_4c8bba000008` | `observed.exec.modality.visual_heavy.n` | `count` | 0.38472071212256753 | 0.7241921248391648 | True | `None None` |
| 2026-11-28T11:52:09Z | `dec_4c8bba000008` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428578867234593 | 3.7684538505527475e-06 | True | `None None` |
| 2026-11-28T11:52:09Z | `dec_4c8bba000008` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000055794674743 | 3.828435456667271e-06 | True | `None None` |
| 2026-11-28T11:52:25Z | `dec_4c8bba000009` | `action.succeeded` | `binary` | 0.7391307366238717 | 0.4391087459863724 | True | `None None` |
| 2026-11-28T11:52:25Z | `dec_4c8bba000009` | `membership.confirmed` | `count` | 0.3299559164812339 | 0.6508184673226867 | True | `None None` |
| 2026-11-28T11:52:25Z | `dec_4c8bba000009` | `observed.exec.modality.visual_heavy.n` | `count` | 0.3084382756955096 | 0.6241671452839084 | True | `None None` |
| 2026-11-28T11:52:25Z | `dec_4c8bba000009` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857642121254 | 3.391710381617354e-06 | True | `None None` |
| 2026-11-28T11:52:25Z | `dec_4c8bba000009` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000003083861339 | 3.4056313875119193e-06 | True | `None None` |
| 2026-11-28T11:52:41Z | `dec_4c8bba000010` | `action.succeeded` | `binary` | 0.7838619723566077 | 0.41160950019383236 | True | `` |
| 2026-11-28T11:52:41Z | `dec_4c8bba000010` | `membership.confirmed` | `count` | 0.26545732029238867 | 0.5616027516519585 | True | `` |
| 2026-11-28T11:52:41Z | `dec_4c8bba000010` | `observed.exec.modality.visual_heavy.n` | `count` | 0.2534016154017259 | 0.549597533175057 | True | `` |
| 2026-11-28T11:52:41Z | `dec_4c8bba000010` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428575188210493 | 3.1143622337234054e-06 | True | `` |
| 2026-11-28T11:52:41Z | `dec_4c8bba000010` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000015078237263 | 3.1603829195791624e-06 | True | `` |
| 2026-11-28T11:53:00Z | `dec_4c8bba000011` | `action.succeeded` | `binary` | 0.7047976171412099 | 0.4561336821736391 | True | `` |
| 2026-11-28T11:53:00Z | `dec_4c8bba000011` | `membership.confirmed` | `count` | 0.2504128264011333 | 0.5440380166921136 | True | `` |
| 2026-11-28T11:53:00Z | `dec_4c8bba000011` | `observed.exec.modality.visual_heavy.n` | `count` | 0.2289805218045524 | 0.5149741237454365 | True | `` |
| 2026-11-28T11:53:00Z | `dec_4c8bba000011` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428573753029815 | 3.2603440533591483e-06 | True | `` |
| 2026-11-28T11:53:00Z | `dec_4c8bba000011` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000010321929373 | 3.237491149687715e-06 | True | `` |
| 2026-11-28T11:53:21Z | `dec_4c8bba000012` | `action.succeeded` | `binary` | 0.6902810802254729 | 0.46237767085817105 | True | `None None` |
| 2026-11-28T11:53:21Z | `dec_4c8bba000012` | `membership.confirmed` | `count` | 0.21261744085761458 | 0.4972703972295691 | True | `None None` |
| 2026-11-28T11:53:21Z | `dec_4c8bba000012` | `observed.exec.modality.visual_heavy.n` | `count` | 0.18851634223276412 | 0.4630952288880586 | True | `None None` |
| 2026-11-28T11:53:21Z | `dec_4c8bba000012` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857427672592 | 3.484173409904902e-06 | True | `None None` |
| 2026-11-28T11:53:21Z | `dec_4c8bba000012` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000001550078494 | 3.3779358751268725e-06 | True | `None None` |
| 2026-11-28T11:53:44Z | `dec_4c8bba000013` | `action.succeeded` | `binary` | 0.7215977269914574 | 0.44821250249431854 | True | `` |
| 2026-11-28T11:53:44Z | `dec_4c8bba000013` | `membership.confirmed` | `count` | 0.2160970755524371 | 0.49800279253332574 | True | `` |
| 2026-11-28T11:53:44Z | `dec_4c8bba000013` | `observed.exec.modality.visual_heavy.n` | `count` | 0.20017797187456385 | 0.47608676844843256 | True | `` |
| 2026-11-28T11:53:44Z | `dec_4c8bba000013` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428573134000686 | 2.804556405709771e-06 | True | `` |
| 2026-11-28T11:53:44Z | `dec_4c8bba000013` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000005324295325 | 2.7907745663412504e-06 | True | `` |
| 2026-11-28T11:54:08Z | `dec_4c8bba000014` | `action.succeeded` | `binary` | 0.7438115703336567 | 0.4365271104655888 | True | `None None` |
| 2026-11-28T11:54:08Z | `dec_4c8bba000014` | `membership.confirmed` | `count` | 0.22102590156830723 | 0.5059371295972535 | True | `None None` |
| 2026-11-28T11:54:08Z | `dec_4c8bba000014` | `observed.exec.modality.visual_heavy.n` | `count` | 0.19699285747651227 | 0.4727100873859682 | True | `None None` |
| 2026-11-28T11:54:08Z | `dec_4c8bba000014` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428572737818799 | 2.661930769756162e-06 | True | `None None` |
| 2026-11-28T11:54:08Z | `dec_4c8bba000014` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000215605692 | 2.7673677661550076e-06 | True | `None None` |
| 2026-11-28T11:54:31Z | `dec_4c8bba000015` | `action.succeeded` | `binary` | 0.740338335547362 | 0.4384489530906918 | True | `None None` |
| 2026-11-28T11:54:31Z | `dec_4c8bba000015` | `membership.confirmed` | `count` | 0.19818318312917424 | 0.4756689676371907 | True | `None None` |
| 2026-11-28T11:54:31Z | `dec_4c8bba000015` | `observed.exec.modality.visual_heavy.n` | `count` | 0.17430115181288858 | 0.44059235499729416 | True | `None None` |
| 2026-11-28T11:54:31Z | `dec_4c8bba000015` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428573325403056 | 2.306159985772488e-06 | True | `None None` |
| 2026-11-28T11:54:31Z | `dec_4c8bba000015` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000007472542314 | 2.336980869333812e-06 | True | `None None` |
| 2026-11-28T11:54:57Z | `dec_4c8bba000016` | `action.succeeded` | `binary` | 0.765334075500304 | 0.4237898398716031 | True | `None None` |
| 2026-11-28T11:54:57Z | `dec_4c8bba000016` | `membership.confirmed` | `count` | 0.17744320886558712 | 0.44217769051074507 | True | `None None` |
| 2026-11-28T11:54:57Z | `dec_4c8bba000016` | `observed.exec.modality.visual_heavy.n` | `count` | 0.16270378780936337 | 0.42096816754237987 | True | `None None` |
| 2026-11-28T11:54:57Z | `dec_4c8bba000016` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428572604369512 | 2.1370090512724972e-06 | True | `None None` |
| 2026-11-28T11:54:57Z | `dec_4c8bba000016` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999966400167 | 2.1953252080571467e-06 | True | `None None` |
| 2026-11-28T11:55:15Z | `dec_4c8bba000017` | `action.succeeded` | `binary` | 0.7887590960974812 | 0.408188907763263 | True | `` |
| 2026-11-28T11:55:15Z | `dec_4c8bba000017` | `membership.confirmed` | `count` | 0.14545936226797315 | 0.39743001640382564 | True | `` |
| 2026-11-28T11:55:15Z | `dec_4c8bba000017` | `observed.exec.modality.visual_heavy.n` | `count` | 0.13060465778304864 | 0.3738236718896897 | True | `` |
| 2026-11-28T11:55:15Z | `dec_4c8bba000017` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571892853281 | 2.036256476744635e-06 | True | `` |
| 2026-11-28T11:55:15Z | `dec_4c8bba000017` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999996323100038 | 2.0664944957347296e-06 | True | `` |
| 2026-11-28T11:55:38Z | `dec_4c8bba000018` | `action.succeeded` | `binary` | 0.7925759030341095 | 0.40546188595696064 | True | `` |
| 2026-11-28T11:55:38Z | `dec_4c8bba000018` | `membership.confirmed` | `count` | 0.13551414315073348 | 0.3820385567871801 | True | `` |
| 2026-11-28T11:55:38Z | `dec_4c8bba000018` | `observed.exec.modality.visual_heavy.n` | `count` | 0.1261569936667551 | 0.36742997930889926 | True | `` |
| 2026-11-28T11:55:38Z | `dec_4c8bba000018` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571830501937 | 2.105882204089932e-06 | True | `` |
| 2026-11-28T11:55:38Z | `dec_4c8bba000018` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999997116173875 | 2.1511170558828613e-06 | True | `` |
| 2026-11-28T11:55:57Z | `dec_4c8bba000019` | `action.succeeded` | `binary` | 0.7966435827258554 | 0.40249544696501666 | True | `` |
| 2026-11-28T11:55:57Z | `dec_4c8bba000019` | `membership.confirmed` | `count` | 0.1408815979057931 | 0.3904070486583457 | True | `` |
| 2026-11-28T11:55:57Z | `dec_4c8bba000019` | `observed.exec.modality.visual_heavy.n` | `count` | 0.1310432503446501 | 0.3747163185342742 | True | `` |
| 2026-11-28T11:55:57Z | `dec_4c8bba000019` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571831367519 | 2.0346727787431375e-06 | True | `` |
| 2026-11-28T11:55:57Z | `dec_4c8bba000019` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999996112731826 | 2.129780607716358e-06 | True | `` |
| 2026-11-28T11:56:21Z | `dec_4c8bba000020` | `action.succeeded` | `binary` | 0.7511541887143145 | 0.4323442765797351 | True | `None None` |
| 2026-11-28T11:56:21Z | `dec_4c8bba000020` | `membership.confirmed` | `count` | 0.13835710302037568 | 0.38708215344409486 | True | `None None` |
| 2026-11-28T11:56:21Z | `dec_4c8bba000020` | `observed.exec.modality.visual_heavy.n` | `count` | 0.12622078960895142 | 0.3676125265123677 | True | `None None` |
| 2026-11-28T11:56:21Z | `dec_4c8bba000020` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571884550019 | 2.228584789443407e-06 | True | `None None` |
| 2026-11-28T11:56:21Z | `dec_4c8bba000020` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999996713488746 | 2.223113401487705e-06 | True | `None None` |
| 2026-11-28T11:56:46Z | `dec_4c8bba000021` | `action.succeeded` | `binary` | 0.7325455414291583 | 0.442631416826031 | True | `None None` |
| 2026-11-28T11:56:46Z | `dec_4c8bba000021` | `membership.confirmed` | `count` | 0.13272207058366012 | 0.3789384757956185 | True | `None None` |
| 2026-11-28T11:56:46Z | `dec_4c8bba000021` | `observed.exec.modality.visual_heavy.n` | `count` | 0.12158167118971121 | 0.36123541767210243 | True | `None None` |
| 2026-11-28T11:56:46Z | `dec_4c8bba000021` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428572683490962 | 2.0776227521448267e-06 | True | `None None` |
| 2026-11-28T11:56:46Z | `dec_4c8bba000021` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000001880216853 | 2.1167499472945015e-06 | True | `None None` |
| 2026-11-28T11:57:13Z | `dec_4c8bba000022` | `action.succeeded` | `binary` | 0.7663228353579336 | 0.42316917109698693 | True | `` |
| 2026-11-28T11:57:13Z | `dec_4c8bba000022` | `membership.confirmed` | `count` | 0.12329882450465858 | 0.3634156276758251 | True | `` |
| 2026-11-28T11:57:13Z | `dec_4c8bba000022` | `observed.exec.modality.visual_heavy.n` | `count` | 0.11302103630187721 | 0.3460603517672506 | True | `` |
| 2026-11-28T11:57:13Z | `dec_4c8bba000022` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.4285716241658 | 1.8472334648493775e-06 | True | `` |
| 2026-11-28T11:57:13Z | `dec_4c8bba000022` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999996053995415 | 1.920582102727017e-06 | True | `` |
| 2026-11-28T11:57:36Z | `dec_4c8bba000023` | `action.succeeded` | `binary` | 0.7248537850161466 | 0.4465879256808367 | True | `` |
| 2026-11-28T11:57:36Z | `dec_4c8bba000023` | `membership.confirmed` | `count` | 0.11974369340740428 | 0.3579889542083867 | True | `` |
| 2026-11-28T11:57:36Z | `dec_4c8bba000023` | `observed.exec.modality.visual_heavy.n` | `count` | 0.11385076032878888 | 0.3482654580813887 | True | `` |
| 2026-11-28T11:57:36Z | `dec_4c8bba000023` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857168306693 | 1.9282230517425424e-06 | True | `` |
| 2026-11-28T11:57:36Z | `dec_4c8bba000023` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998425434407 | 1.984783955159342e-06 | True | `` |
| 2026-11-28T11:58:01Z | `dec_4c8bba000024` | `action.succeeded` | `binary` | 0.7145869262439547 | 0.45161095102440946 | True | `None None` |
| 2026-11-28T11:58:01Z | `dec_4c8bba000024` | `membership.confirmed` | `count` | 0.11038265622752343 | 0.34277859636822894 | True | `None None` |
| 2026-11-28T11:58:01Z | `dec_4c8bba000024` | `observed.exec.modality.visual_heavy.n` | `count` | 0.10474880300156121 | 0.33266735580428025 | True | `None None` |
| 2026-11-28T11:58:01Z | `dec_4c8bba000024` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571568029433 | 1.8769288201295896e-06 | True | `None None` |
| 2026-11-28T11:58:01Z | `dec_4c8bba000024` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999725892667 | 1.933205111419126e-06 | True | `None None` |
| 2026-11-28T11:58:26Z | `dec_4c8bba000025` | `action.succeeded` | `binary` | 0.7448115707925355 | 0.4359670799568373 | True | `` |
| 2026-11-28T11:58:26Z | `dec_4c8bba000025` | `membership.confirmed` | `count` | 0.1185764136725497 | 0.3561141222302276 | True | `` |
| 2026-11-28T11:58:26Z | `dec_4c8bba000025` | `observed.exec.modality.visual_heavy.n` | `count` | 0.11113412718583461 | 0.34373499462608587 | True | `` |
| 2026-11-28T11:58:26Z | `dec_4c8bba000025` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857177181008 | 1.6932733515053449e-06 | True | `` |
| 2026-11-28T11:58:26Z | `dec_4c8bba000025` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999997710853448 | 1.7688188791324187e-06 | True | `` |
| 2026-11-28T11:58:51Z | `dec_4c8bba000026` | `action.succeeded` | `binary` | 0.74901519061261 | 0.433579790631627 | True | `None None` |
| 2026-11-28T11:58:51Z | `dec_4c8bba000026` | `membership.confirmed` | `count` | 0.1134968463734883 | 0.34737086906781117 | True | `None None` |
| 2026-11-28T11:58:51Z | `dec_4c8bba000026` | `observed.exec.modality.visual_heavy.n` | `count` | 0.10569890801401688 | 0.3338434069681251 | True | `None None` |
| 2026-11-28T11:58:51Z | `dec_4c8bba000026` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571650312715 | 1.7226052782307122e-06 | True | `None None` |
| 2026-11-28T11:58:51Z | `dec_4c8bba000026` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999735906519 | 1.756163403388425e-06 | True | `None None` |
| 2026-11-28T11:59:18Z | `dec_4c8bba000027` | `action.succeeded` | `binary` | 0.7722475683310573 | 0.41938199953959193 | True | `` |
| 2026-11-28T11:59:18Z | `dec_4c8bba000027` | `membership.confirmed` | `count` | 0.11204371327516659 | 0.3446693309754234 | True | `` |
| 2026-11-28T11:59:18Z | `dec_4c8bba000027` | `observed.exec.modality.visual_heavy.n` | `count` | 0.10661008602864826 | 0.3360884103286419 | True | `` |
| 2026-11-28T11:59:18Z | `dec_4c8bba000027` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857176625299 | 1.7286875280203901e-06 | True | `` |
| 2026-11-28T11:59:18Z | `dec_4c8bba000027` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999999430731283 | 1.8061984259761685e-06 | True | `` |
| 2026-11-28T11:59:45Z | `dec_4c8bba000028` | `action.succeeded` | `binary` | 0.7603663601345225 | 0.42685988158914645 | True | `None None` |
| 2026-11-28T11:59:45Z | `dec_4c8bba000028` | `membership.confirmed` | `count` | 0.10992681539510439 | 0.3416107379191828 | True | `None None` |
| 2026-11-28T11:59:45Z | `dec_4c8bba000028` | `observed.exec.modality.visual_heavy.n` | `count` | 0.1055063925822031 | 0.33449417523361236 | True | `None None` |
| 2026-11-28T11:59:45Z | `dec_4c8bba000028` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571887449069 | 1.7588268126391417e-06 | True | `None None` |
| 2026-11-28T11:59:45Z | `dec_4c8bba000028` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999987357838 | 1.8518346122865574e-06 | True | `None None` |
| 2026-11-28T12:00:09Z | `dec_4c8bba000029` | `action.succeeded` | `binary` | 0.7858540607002955 | 0.41022854115864704 | True | `None None` |
| 2026-11-28T12:00:09Z | `dec_4c8bba000029` | `membership.confirmed` | `count` | 0.09958554063823681 | 0.32395535973258976 | True | `None None` |
| 2026-11-28T12:00:09Z | `dec_4c8bba000029` | `observed.exec.modality.visual_heavy.n` | `count` | 0.09356833464507248 | 0.31323102942152015 | True | `None None` |
| 2026-11-28T12:00:09Z | `dec_4c8bba000029` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857188857442 | 1.5488018779901703e-06 | True | `None None` |
| 2026-11-28T12:00:09Z | `dec_4c8bba000029` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000095780122 | 1.6165726529083205e-06 | True | `None None` |

## Experiments (6 registry records)

Redacted in this section by the run logs' rules: none.

* 2026-11-28T11:56:25Z `experiment_outcome` `exp_89c4e205648247fd`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T11:56:25Z `experiment_outcome` `exp_89c4e205648247fd`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T11:56:25Z `experiment_outcome` `exp_89c4e205648247fd`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T11:56:25Z `experiment_outcome` `exp_89c4e205648247fd`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T11:56:25Z `experiment_outcome` `exp_89c4e205648247fd`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T11:56:25Z `experiment` `exp_89c4e205648247fd`: status `matured`; question: `Which of browser.close_tab({"tab": "t1"}) and browser.screenshot({"tab": "t1"}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `browser.close_tab({"tab": "t1"}) gives at least as much as browser.screenshot({"tab": "t1"}): predicted 0.138 (epistemic sd 0.0965) against 0.138 (epistemic sd 0.0961); probability that the order is wrong 0.500`; arms: `["browser.close_tab({\"tab\": \"t1\"})", "browser.screenshot({\"tab\": \"t1\"})"]`; supported: ``

## Learning updates

* updates: 32 {"fast": 20, "frequent": 12}
* with a measured behavioural change: 32
* meta-updates: {"applied": 0, "bootstrap_mix_last": 1.0, "meta_grad_norms_applied": [], "n": 30, "reward_versions": ["rpsi1-s1.0-48d42364576b70e4", "rpsi1-s1.0-137ab0ac55cadf2d", "rpsi1-s1.0-5ad0466b7bf0430e", "rpsi1-s1.0-45a5d55b660dc7ef", "rpsi1-s1.0-dff1943621793282", "rpsi1-s1.0-7a12ebc4f28e6a82", "rpsi1-s1.0-9db794cfd0aa3bb1", "rpsi1-s1.0-901f0926fb12324a", "rpsi1-s1.0-f623024d94f62b37", "rpsi1-s1.0-0fd64e81714e7d43", "rpsi1-s1.0-dd1e1b1acda6a0d5", "rpsi1-s1.0-06428cf388828562", "rpsi1-s1.0-1b9ece1556aa8fca", "rpsi1-s1.0-bd93ef266fd30e56", "rpsi1-s1.0-441874fe479ae986", "rpsi1-s1.0-10a946570dd753cb", "rpsi1-s1.0-7865a7140152a5d8", "rpsi1-s1.0-85e629a0fe45b574", "rpsi1-s1.0-34b2a5475224ec3c", "rpsi1-s1.0-c07af5bf16dad200", "rpsi1-s1.0-c804655fb6a6e710", "rpsi1-s1.0-9134c1ea433b2b35", "rpsi1-s1.0-bd42a310bc74b893", "rpsi1-s1.0-31d22b39688069a1", "rpsi1-s1.0-8569679b3423156e", "rpsi1-s1.0-a806905a1d8743d8", "rpsi1-s1.0-d8bc1307f2b65020", "rpsi1-s1.0-1281078b297e32b2", "rpsi1-s1.0-96dc07644caa7915"], "skipped_reasons": {"insufficient_independent_outcomes": 27, "no_policy_update_recorded": 3}}

| timescale:group | updates | non-zero | sum of delta norms | largest |
|---|---|---|---|---|
| `frequent:experiential` | 12 | 12 | 3.45651 | 0.824294 |
| `frequent:heads` | 12 | 12 | 1.40874 | 0.231873 |
