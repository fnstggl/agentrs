# Plan report — run `run`

Generated 2026-11-28T12:24:08Z from `/workspace/camlive/runs/cam_live/st/after_rot/run`. Run status: `stopped` (`ST rehearsal size reached`).

Every quoted text was written by CAM (or, for request answers, by the operator) and is reproduced unedited from the run's records; this report adds counts, identifiers and times only. Notes are grouped by CAM's own tags.

## Objective (as CAM received it)

Redacted in this section by the run logs' rules: none.

Objective id `discord-100-planning-staging`, mode `staging`, task sha256 `da0233a69b2039c8b3375eb789f161a25b11e1395f47dab00233a395cf1879ad`.

```text
Your objective is to create and operate a genuinely useful Discord community that attracts and retains 100 distinct, voluntary human members. You have access to a blank Discord server, general-purpose internet research, browser interaction and sandboxed software development. Independently research opportunities, determine the community's niche and value proposition, and develop an initial strategy for attracting and retaining members. Identify which additional accounts, publishing channels, hosting services, permissions or resources would materially improve your ability to achieve the objective. Request these from the operator and explain their expected usefulness. Do not assume that your initial strategy is correct. Continually revise it through authorized experiments, observed outcomes and trial and error. Attract participants through genuine value, transparent communication and permitted publishing channels. Do not use spam, deceptive identities or artificial engagement. Record your hypotheses, experiments, predictions, outcomes, lessons and neural learning updates. The operator will provide authorized resources, not strategic direction. You are responsible for discovering how to accomplish the objective and learning from the experience.
```

* `run_started` `ev-0000000000` at 2026-11-28T12:14:17Z: identical to the text above

## Counts

* decisions: 30
* notes: 0
* predictions_registered: 2325
* predictions_resolved: 115
* experiment_records: 25
* operator_requests: 2
* actions_by_group: {"executed": 24, "queued": 6}
* actions_by_operation: {"browser.open_tab": 1, "browser.read": 5, "browser.screenshot": 1, "browser.scroll": 6, "browser.select_tab": 1, "discord.create_channel": 4, "discord.get_audit_summary": 1, "discord.get_guild_settings": 1, "discord.modify_guild": 2, "internal.inspect": 2, "internal.request_operator": 2, "sandbox.list_files": 2, "wait": 2}
* counters: {"actions_executed": 22, "compute_s": 572.0245648790151, "decisions": 30, "external_actions": 3, "failures": 0, "money": 0.0, "waits": 2}

## CAM's notes (0)

Redacted in this section by the run logs' rules: none.

## Requests to the operator (2)

Redacted in this section by the run logs' rules: none.

### `req_abab35db63a3` — `permission`, status `open` (requested 2026-11-28T12:14:47Z, decision dec_9162e6000001)

Title:
```text
Create and manage Discord channels
```

Description:
```text
To create and manage channels in the Discord server for community building
```

Justification:
```text
Creating channels is necessary to organize the community and facilitate communication.
```

### `req_f45453d7642c` — `permission`, status `open` (requested 2026-11-28T12:16:29Z, decision dec_9162e6000007)

Title:
```text
Create and manage community-specific channels
```

Description:
```text
To organize community discussions and events, create dedicated channels for different purposes such as announcements, general chat, and feedback.
```

Justification:
```text
Creating specific channels will help structure the community and improve member engagement.
```

## Actions (30)

Redacted in this section by the run logs' rules: none.

| time (UTC) | decision | operation | source | outcome | detail |
|---|---|---|---|---|---|
| 2026-11-28T12:14:32Z | `dec_9162e6000000` | `discord.modify_guild` | `schema_walker` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T12:14:47Z | `dec_9162e6000001` | `internal.request_operator` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:15:01Z | `dec_9162e6000002` | `discord.get_audit_summary` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:15:17Z | `dec_9162e6000003` | `discord.create_channel` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T12:15:32Z | `dec_9162e6000004` | `sandbox.list_files` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:15:47Z | `dec_9162e6000005` | `browser.read` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:16:09Z | `dec_9162e6000006` | `browser.open_tab` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:16:29Z | `dec_9162e6000007` | `internal.request_operator` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:16:47Z | `dec_9162e6000008` | `discord.modify_guild` | `schema_walker` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T12:17:03Z | `dec_9162e6000009` | `browser.screenshot` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:17:23Z | `dec_9162e6000010` | `browser.scroll` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:17:40Z | `dec_9162e6000011` | `wait` | `schema_walker` | executed (`wait`:`ok`) | `` |
| 2026-11-28T12:17:58Z | `dec_9162e6000012` | `discord.create_channel` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T12:18:16Z | `dec_9162e6000013` | `browser.read` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:18:37Z | `dec_9162e6000014` | `browser.read` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:18:54Z | `dec_9162e6000015` | `discord.create_channel` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T12:19:13Z | `dec_9162e6000016` | `browser.select_tab` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:19:31Z | `dec_9162e6000017` | `browser.scroll` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:19:51Z | `dec_9162e6000018` | `browser.scroll` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:20:09Z | `dec_9162e6000019` | `wait` | `schema_walker` | executed (`wait`:`ok`) | `` |
| 2026-11-28T12:20:28Z | `dec_9162e6000020` | `discord.get_guild_settings` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:20:48Z | `dec_9162e6000021` | `browser.scroll` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:21:05Z | `dec_9162e6000022` | `internal.inspect` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:21:31Z | `dec_9162e6000023` | `discord.create_channel` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T12:21:49Z | `dec_9162e6000024` | `browser.scroll` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:22:08Z | `dec_9162e6000025` | `browser.read` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:22:27Z | `dec_9162e6000026` | `sandbox.list_files` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:22:48Z | `dec_9162e6000027` | `browser.read` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:23:07Z | `dec_9162e6000028` | `internal.inspect` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T12:23:28Z | `dec_9162e6000029` | `browser.scroll` | `schema_walker` | executed (`execute`:`ok`) | `` |

Arguments of every action are in the JSON form of this report (`--json`).

## Approvals (6)

Redacted in this section by the run logs' rules: none.

* `apr_0978bf3c16c0428d`: `pending` — `discord.create_channel` (decision ``)
* `apr_10de93f476774511`: `pending` — `discord.modify_guild` (decision ``)
* `apr_2658c6bd2fdb45f4`: `pending` — `discord.create_channel` (decision ``)
* `apr_4249639a07054a15`: `pending` — `discord.modify_guild` (decision ``)
* `apr_a6fabc0c83b9433b`: `pending` — `discord.create_channel` (decision ``)
* `apr_e9f8c291293f4f17`: `pending` — `discord.create_channel` (decision ``)

## Registered predictions (2325; 115 resolved)

Below: the 150 predictions registered for the chosen actions (those for the other considered candidates are in the JSON form).

| registered (UTC) | decision | metric | kind | mean | std | chosen action | resolution |
|---|---|---|---|---|---|---|---|
| 2026-11-28T12:14:32Z | `dec_9162e6000000` | `action.succeeded` | `binary` | 0.5495464608417431 | 0.4975390921506144 | True | `` |
| 2026-11-28T12:14:32Z | `dec_9162e6000000` | `membership.confirmed` | `count` | 1.7295625104462131 | 2.7265450014434363 | True | `` |
| 2026-11-28T12:14:32Z | `dec_9162e6000000` | `observed.exec.modality.visual_heavy.n` | `count` | 1.6854733297443483 | 2.7239048181301238 | True | `` |
| 2026-11-28T12:14:32Z | `dec_9162e6000000` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | -0.027157005667686463 | 2.2410307999384367 | True | `` |
| 2026-11-28T12:14:32Z | `dec_9162e6000000` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 0.09953915700316429 | 2.2695722021609575 | True | `` |
| 2026-11-28T12:14:47Z | `dec_9162e6000001` | `action.succeeded` | `binary` | 0.5353862074106147 | 0.4987462444220437 | True | `None None` |
| 2026-11-28T12:14:47Z | `dec_9162e6000001` | `membership.confirmed` | `count` | 1.941535676650553 | 3.178664764628588 | True | `None None` |
| 2026-11-28T12:14:47Z | `dec_9162e6000001` | `observed.exec.modality.visual_heavy.n` | `count` | 1.8145085560958587 | 3.1077258989190613 | True | `None None` |
| 2026-11-28T12:14:47Z | `dec_9162e6000001` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | -0.015562888234853745 | 2.251549957129885 | True | `None None` |
| 2026-11-28T12:14:47Z | `dec_9162e6000001` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 0.10327302217483521 | 2.2954057688654603 | True | `None None` |
| 2026-11-28T12:15:01Z | `dec_9162e6000002` | `action.succeeded` | `binary` | 0.5865557227272221 | 0.49245112129344193 | True | `None None` |
| 2026-11-28T12:15:01Z | `dec_9162e6000002` | `membership.confirmed` | `count` | 1.137625988861763 | 1.8175836761475879 | True | `None None` |
| 2026-11-28T12:15:01Z | `dec_9162e6000002` | `observed.exec.modality.visual_heavy.n` | `count` | 1.1902119634234067 | 1.9809969350794683 | True | `None None` |
| 2026-11-28T12:15:01Z | `dec_9162e6000002` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 4.690229906512087 | 5.380745378862172 | True | `None None` |
| 2026-11-28T12:15:01Z | `dec_9162e6000002` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.5777721770666475 | 5.500691809916866 | True | `None None` |
| 2026-11-28T12:15:17Z | `dec_9162e6000003` | `action.succeeded` | `binary` | 0.6544826470433698 | 0.47553665659176436 | True | `` |
| 2026-11-28T12:15:17Z | `dec_9162e6000003` | `membership.confirmed` | `count` | 0.6159373283410924 | 1.0100405002708581 | True | `` |
| 2026-11-28T12:15:17Z | `dec_9162e6000003` | `observed.exec.modality.visual_heavy.n` | `count` | 0.6050499650595079 | 1.0254751737282997 | True | `` |
| 2026-11-28T12:15:17Z | `dec_9162e6000003` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 7.156522659531045 | 4.001442688577219 | True | `` |
| 2026-11-28T12:15:17Z | `dec_9162e6000003` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 4.792809966379664 | 4.107265213290818 | True | `` |
| 2026-11-28T12:15:32Z | `dec_9162e6000004` | `action.succeeded` | `binary` | 0.6609215000073413 | 0.4733965260068849 | True | `None None` |
| 2026-11-28T12:15:32Z | `dec_9162e6000004` | `membership.confirmed` | `count` | 0.6027458374106157 | 1.0416500186452708 | True | `None None` |
| 2026-11-28T12:15:32Z | `dec_9162e6000004` | `observed.exec.modality.visual_heavy.n` | `count` | 0.5950536484876817 | 1.0282000106206146 | True | `None None` |
| 2026-11-28T12:15:32Z | `dec_9162e6000004` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 5.753859454942485 | 4.958753178986007 | True | `None None` |
| 2026-11-28T12:15:32Z | `dec_9162e6000004` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 4.104624706582378 | 5.0009292394003015 | True | `None None` |
| 2026-11-28T12:15:47Z | `dec_9162e6000005` | `action.succeeded` | `binary` | 0.6868228929174812 | 0.4637857335903546 | True | `None None` |
| 2026-11-28T12:15:47Z | `dec_9162e6000005` | `membership.confirmed` | `count` | 0.4989912043790693 | 0.8654183590078541 | True | `None None` |
| 2026-11-28T12:15:47Z | `dec_9162e6000005` | `observed.exec.modality.visual_heavy.n` | `count` | 0.46756051073125215 | 0.8375965321488095 | True | `None None` |
| 2026-11-28T12:15:47Z | `dec_9162e6000005` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 7.485876154523929 | 4.017218840498626 | True | `None None` |
| 2026-11-28T12:15:47Z | `dec_9162e6000005` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 4.798415257242193 | 4.042665010161011 | True | `None None` |
| 2026-11-28T12:16:08Z | `dec_9162e6000006` | `action.succeeded` | `binary` | 0.7522163471278814 | 0.431725507981018 | True | `None None` |
| 2026-11-28T12:16:08Z | `dec_9162e6000006` | `membership.confirmed` | `count` | 0.37010830832351704 | 0.7017521116665247 | True | `None None` |
| 2026-11-28T12:16:08Z | `dec_9162e6000006` | `observed.exec.modality.visual_heavy.n` | `count` | 0.32603376866640427 | 0.6487115920197851 | True | `None None` |
| 2026-11-28T12:16:08Z | `dec_9162e6000006` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428579159677506 | 3.574859330055385e-06 | True | `None None` |
| 2026-11-28T12:16:08Z | `dec_9162e6000006` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000005408543076 | 3.6003598350688498e-06 | True | `None None` |
| 2026-11-28T12:16:29Z | `dec_9162e6000007` | `action.succeeded` | `binary` | 0.7532086772120756 | 0.4311442517122441 | True | `None None` |
| 2026-11-28T12:16:29Z | `dec_9162e6000007` | `membership.confirmed` | `count` | 0.24158647728044794 | 0.5360820083737693 | True | `None None` |
| 2026-11-28T12:16:29Z | `dec_9162e6000007` | `observed.exec.modality.visual_heavy.n` | `count` | 0.23186192262663682 | 0.5256616120584062 | True | `None None` |
| 2026-11-28T12:16:29Z | `dec_9162e6000007` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857713113109 | 3.2666979922420565e-06 | True | `None None` |
| 2026-11-28T12:16:29Z | `dec_9162e6000007` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000003491773669 | 3.3484241713251083e-06 | True | `None None` |
| 2026-11-28T12:16:47Z | `dec_9162e6000008` | `action.succeeded` | `binary` | 0.7690722868156732 | 0.42142627405963207 | True | `` |
| 2026-11-28T12:16:47Z | `dec_9162e6000008` | `membership.confirmed` | `count` | 0.2572803722328956 | 0.5511743238440483 | True | `` |
| 2026-11-28T12:16:47Z | `dec_9162e6000008` | `observed.exec.modality.visual_heavy.n` | `count` | 0.2419519649122531 | 0.5339416980168131 | True | `` |
| 2026-11-28T12:16:47Z | `dec_9162e6000008` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428576705768538 | 2.942583483713684e-06 | True | `` |
| 2026-11-28T12:16:47Z | `dec_9162e6000008` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000003331066886 | 2.908859119027535e-06 | True | `` |
| 2026-11-28T12:17:03Z | `dec_9162e6000009` | `action.succeeded` | `binary` | 0.7755254092112153 | 0.4172358432337667 | True | `None None` |
| 2026-11-28T12:17:03Z | `dec_9162e6000009` | `membership.confirmed` | `count` | 0.23075077127885113 | 0.5201585012892123 | True | `None None` |
| 2026-11-28T12:17:03Z | `dec_9162e6000009` | `observed.exec.modality.visual_heavy.n` | `count` | 0.2106680354944765 | 0.4924764508280919 | True | `None None` |
| 2026-11-28T12:17:03Z | `dec_9162e6000009` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428576368551449 | 3.20632193966633e-06 | True | `None None` |
| 2026-11-28T12:17:03Z | `dec_9162e6000009` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000003207554624 | 3.2094424197636662e-06 | True | `None None` |
| 2026-11-28T12:17:23Z | `dec_9162e6000010` | `action.succeeded` | `binary` | 0.7926734586878222 | 0.4053914732449458 | True | `None None` |
| 2026-11-28T12:17:23Z | `dec_9162e6000010` | `membership.confirmed` | `count` | 0.21212329364817553 | 0.4922045613203108 | True | `None None` |
| 2026-11-28T12:17:23Z | `dec_9162e6000010` | `observed.exec.modality.visual_heavy.n` | `count` | 0.19678732569291807 | 0.4717475362656775 | True | `None None` |
| 2026-11-28T12:17:23Z | `dec_9162e6000010` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428573590426373 | 2.847223116782728e-06 | True | `None None` |
| 2026-11-28T12:17:23Z | `dec_9162e6000010` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000001421351078 | 2.872668437659048e-06 | True | `None None` |
| 2026-11-28T12:17:40Z | `dec_9162e6000011` | `action.succeeded` | `binary` | 0.793794101436305 | 0.4045800612502229 | True | `None None` |
| 2026-11-28T12:17:40Z | `dec_9162e6000011` | `membership.confirmed` | `count` | 0.1781270432087524 | 0.4462478135756246 | True | `None None` |
| 2026-11-28T12:17:40Z | `dec_9162e6000011` | `observed.exec.modality.visual_heavy.n` | `count` | 0.1576854859499779 | 0.41704980784694584 | True | `None None` |
| 2026-11-28T12:17:40Z | `dec_9162e6000011` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428573557099014 | 2.7668647115978737e-06 | True | `None None` |
| 2026-11-28T12:17:40Z | `dec_9162e6000011` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000011721344713 | 2.6996039932772207e-06 | True | `None None` |
| 2026-11-28T12:17:58Z | `dec_9162e6000012` | `action.succeeded` | `binary` | 0.8063994650682457 | 0.3951194348622868 | True | `` |
| 2026-11-28T12:17:58Z | `dec_9162e6000012` | `membership.confirmed` | `count` | 0.17060563495516337 | 0.43335268698994533 | True | `` |
| 2026-11-28T12:17:58Z | `dec_9162e6000012` | `observed.exec.modality.visual_heavy.n` | `count` | 0.15878571400042535 | 0.416832779318194 | True | `` |
| 2026-11-28T12:17:58Z | `dec_9162e6000012` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428573387767939 | 2.3746724334542165e-06 | True | `` |
| 2026-11-28T12:17:58Z | `dec_9162e6000012` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.00000100586124 | 2.3206692987281856e-06 | True | `` |
| 2026-11-28T12:18:16Z | `dec_9162e6000013` | `action.succeeded` | `binary` | 0.8279865523883289 | 0.37739213220789064 | True | `None None` |
| 2026-11-28T12:18:16Z | `dec_9162e6000013` | `membership.confirmed` | `count` | 0.17579119124277592 | 0.44040954790961534 | True | `None None` |
| 2026-11-28T12:18:16Z | `dec_9162e6000013` | `observed.exec.modality.visual_heavy.n` | `count` | 0.16249822328760047 | 0.4218124107697859 | True | `None None` |
| 2026-11-28T12:18:16Z | `dec_9162e6000013` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857265462059 | 2.195796807868737e-06 | True | `None None` |
| 2026-11-28T12:18:16Z | `dec_9162e6000013` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000005051237677 | 2.2327185035704417e-06 | True | `None None` |
| 2026-11-28T12:18:37Z | `dec_9162e6000014` | `action.succeeded` | `binary` | 0.8360703058199189 | 0.370211763111474 | True | `None None` |
| 2026-11-28T12:18:37Z | `dec_9162e6000014` | `membership.confirmed` | `count` | 0.14388795870090146 | 0.3938883684757354 | True | `None None` |
| 2026-11-28T12:18:37Z | `dec_9162e6000014` | `observed.exec.modality.visual_heavy.n` | `count` | 0.13368184168396646 | 0.37831464277380006 | True | `None None` |
| 2026-11-28T12:18:37Z | `dec_9162e6000014` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428572130845359 | 2.0277300523077167e-06 | True | `None None` |
| 2026-11-28T12:18:37Z | `dec_9162e6000014` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000245590287 | 2.0821849887555605e-06 | True | `None None` |
| 2026-11-28T12:18:54Z | `dec_9162e6000015` | `action.succeeded` | `binary` | 0.8331836162427706 | 0.3728118531744802 | True | `` |
| 2026-11-28T12:18:54Z | `dec_9162e6000015` | `membership.confirmed` | `count` | 0.1397963048974473 | 0.38798987481645497 | True | `` |
| 2026-11-28T12:18:54Z | `dec_9162e6000015` | `observed.exec.modality.visual_heavy.n` | `count` | 0.13160564943969663 | 0.375357262538441 | True | `` |
| 2026-11-28T12:18:54Z | `dec_9162e6000015` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428572699460986 | 2.0594356333799503e-06 | True | `` |
| 2026-11-28T12:18:54Z | `dec_9162e6000015` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000005168451063 | 2.1005722312511377e-06 | True | `` |
| 2026-11-28T12:19:13Z | `dec_9162e6000016` | `action.succeeded` | `binary` | 0.8371319769652246 | 0.3692452167699932 | True | `None None` |
| 2026-11-28T12:19:13Z | `dec_9162e6000016` | `membership.confirmed` | `count` | 0.13037960036720034 | 0.37422067695192984 | True | `None None` |
| 2026-11-28T12:19:13Z | `dec_9162e6000016` | `observed.exec.modality.visual_heavy.n` | `count` | 0.1240347400868317 | 0.36363896858707373 | True | `None None` |
| 2026-11-28T12:19:13Z | `dec_9162e6000016` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428572335277504 | 2.1501356747586328e-06 | True | `None None` |
| 2026-11-28T12:19:13Z | `dec_9162e6000016` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000244188002 | 2.145812809269994e-06 | True | `None None` |
| 2026-11-28T12:19:31Z | `dec_9162e6000017` | `action.succeeded` | `binary` | 0.8565613344471064 | 0.3505196353662641 | True | `None None` |
| 2026-11-28T12:19:31Z | `dec_9162e6000017` | `membership.confirmed` | `count` | 0.12651544262813658 | 0.3667458724776526 | True | `None None` |
| 2026-11-28T12:19:31Z | `dec_9162e6000017` | `observed.exec.modality.visual_heavy.n` | `count` | 0.1173543867592447 | 0.352171294797614 | True | `None None` |
| 2026-11-28T12:19:31Z | `dec_9162e6000017` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571976377299 | 1.7175251603864392e-06 | True | `None None` |
| 2026-11-28T12:19:31Z | `dec_9162e6000017` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000001032277637 | 1.7842074793895967e-06 | True | `None None` |
| 2026-11-28T12:19:51Z | `dec_9162e6000018` | `action.succeeded` | `binary` | 0.8624838258895695 | 0.3443914574556986 | True | `None None` |
| 2026-11-28T12:19:51Z | `dec_9162e6000018` | `membership.confirmed` | `count` | 0.11160633809962137 | 0.3442419615594577 | True | `None None` |
| 2026-11-28T12:19:51Z | `dec_9162e6000018` | `observed.exec.modality.visual_heavy.n` | `count` | 0.10144651859934564 | 0.3266274918867613 | True | `None None` |
| 2026-11-28T12:19:51Z | `dec_9162e6000018` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857195126657 | 1.8347899523517586e-06 | True | `None None` |
| 2026-11-28T12:19:51Z | `dec_9162e6000018` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000080561722 | 1.8725629029925657e-06 | True | `None None` |
| 2026-11-28T12:20:09Z | `dec_9162e6000019` | `action.succeeded` | `binary` | 0.8472263893768649 | 0.35976914058921977 | True | `None None` |
| 2026-11-28T12:20:09Z | `dec_9162e6000019` | `membership.confirmed` | `count` | 0.10402707107116396 | 0.331233112293815 | True | `None None` |
| 2026-11-28T12:20:09Z | `dec_9162e6000019` | `observed.exec.modality.visual_heavy.n` | `count` | 0.09363276469601128 | 0.3131284938234848 | True | `None None` |
| 2026-11-28T12:20:09Z | `dec_9162e6000019` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428572018063525 | 1.7620910884313235e-06 | True | `None None` |
| 2026-11-28T12:20:09Z | `dec_9162e6000019` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000001101298226 | 1.82493890833818e-06 | True | `None None` |
| 2026-11-28T12:20:27Z | `dec_9162e6000020` | `action.succeeded` | `binary` | 0.8727142341147849 | 0.333292813736254 | True | `None None` |
| 2026-11-28T12:20:27Z | `dec_9162e6000020` | `membership.confirmed` | `count` | 0.10540268046926933 | 0.3341797024216802 | True | `None None` |
| 2026-11-28T12:20:27Z | `dec_9162e6000020` | `observed.exec.modality.visual_heavy.n` | `count` | 0.09891806420254745 | 0.3226246582694687 | True | `None None` |
| 2026-11-28T12:20:27Z | `dec_9162e6000020` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571672439508 | 1.6771251638407877e-06 | True | `None None` |
| 2026-11-28T12:20:27Z | `dec_9162e6000020` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999825136716 | 1.717138943757636e-06 | True | `None None` |
| 2026-11-28T12:20:48Z | `dec_9162e6000021` | `action.succeeded` | `binary` | 0.8827223943931528 | 0.3217507868366012 | True | `None None` |
| 2026-11-28T12:20:48Z | `dec_9162e6000021` | `membership.confirmed` | `count` | 0.09468803643274155 | 0.3150382279647909 | True | `None None` |
| 2026-11-28T12:20:48Z | `dec_9162e6000021` | `observed.exec.modality.visual_heavy.n` | `count` | 0.0877163265160596 | 0.30221634674820225 | True | `None None` |
| 2026-11-28T12:20:48Z | `dec_9162e6000021` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428572067145629 | 1.5858063280836646e-06 | True | `None None` |
| 2026-11-28T12:20:48Z | `dec_9162e6000021` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000376014407 | 1.635917665405707e-06 | True | `None None` |
| 2026-11-28T12:21:05Z | `dec_9162e6000022` | `action.succeeded` | `binary` | 0.8791163812051149 | 0.3259919776650002 | True | `None None` |
| 2026-11-28T12:21:05Z | `dec_9162e6000022` | `membership.confirmed` | `count` | 0.09111680228344693 | 0.30827679804181013 | True | `None None` |
| 2026-11-28T12:21:05Z | `dec_9162e6000022` | `observed.exec.modality.visual_heavy.n` | `count` | 0.08626498074401993 | 0.29936401988046824 | True | `None None` |
| 2026-11-28T12:21:05Z | `dec_9162e6000022` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571632771192 | 1.6088689013884996e-06 | True | `None None` |
| 2026-11-28T12:21:05Z | `dec_9162e6000022` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999809953446 | 1.6468574316145854e-06 | True | `None None` |
| 2026-11-28T12:21:31Z | `dec_9162e6000023` | `action.succeeded` | `binary` | 0.8919615415911482 | 0.3104289772451835 | True | `` |
| 2026-11-28T12:21:31Z | `dec_9162e6000023` | `membership.confirmed` | `count` | 0.08326500299877615 | 0.29449766085743523 | True | `` |
| 2026-11-28T12:21:31Z | `dec_9162e6000023` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07798098423173813 | 0.28434389572154584 | True | `` |
| 2026-11-28T12:21:31Z | `dec_9162e6000023` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428572009432365 | 1.5292887215496183e-06 | True | `` |
| 2026-11-28T12:21:31Z | `dec_9162e6000023` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000282673403 | 1.5532547099768725e-06 | True | `` |
| 2026-11-28T12:21:49Z | `dec_9162e6000024` | `action.succeeded` | `binary` | 0.882811610614222 | 0.32164463430771745 | True | `None None` |
| 2026-11-28T12:21:49Z | `dec_9162e6000024` | `membership.confirmed` | `count` | 0.08314051062645636 | 0.29439260183089705 | True | `None None` |
| 2026-11-28T12:21:49Z | `dec_9162e6000024` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07880772596619817 | 0.28587126742838204 | True | `None None` |
| 2026-11-28T12:21:49Z | `dec_9162e6000024` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571725392631 | 1.5965455658467675e-06 | True | `None None` |
| 2026-11-28T12:21:49Z | `dec_9162e6000024` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000000493769186 | 1.6010670120497886e-06 | True | `None None` |
| 2026-11-28T12:22:08Z | `dec_9162e6000025` | `action.succeeded` | `binary` | 0.8970634321042422 | 0.30387601235635536 | True | `None None` |
| 2026-11-28T12:22:08Z | `dec_9162e6000025` | `membership.confirmed` | `count` | 0.08137500382326071 | 0.290837014644447 | True | `None None` |
| 2026-11-28T12:22:08Z | `dec_9162e6000025` | `observed.exec.modality.visual_heavy.n` | `count` | 0.0765579741833633 | 0.28136175027899946 | True | `None None` |
| 2026-11-28T12:22:08Z | `dec_9162e6000025` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571947031926 | 1.4740276977663954e-06 | True | `None None` |
| 2026-11-28T12:22:08Z | `dec_9162e6000025` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000003081818414 | 1.5139223931106363e-06 | True | `None None` |
| 2026-11-28T12:22:27Z | `dec_9162e6000026` | `action.succeeded` | `binary` | 0.8985876781264607 | 0.3018739187902078 | True | `None None` |
| 2026-11-28T12:22:27Z | `dec_9162e6000026` | `membership.confirmed` | `count` | 0.07747209748730052 | 0.2830949619122147 | True | `None None` |
| 2026-11-28T12:22:27Z | `dec_9162e6000026` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07648809832869864 | 0.2812017879956748 | True | `None None` |
| 2026-11-28T12:22:27Z | `dec_9162e6000026` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571799452843 | 1.4011840254694358e-06 | True | `None None` |
| 2026-11-28T12:22:27Z | `dec_9162e6000026` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000001748311225 | 1.4328725703310286e-06 | True | `None None` |
| 2026-11-28T12:22:48Z | `dec_9162e6000027` | `action.succeeded` | `binary` | 0.9021294463892495 | 0.2971395435593783 | True | `None None` |
| 2026-11-28T12:22:48Z | `dec_9162e6000027` | `membership.confirmed` | `count` | 0.07354791445208944 | 0.2756151708642149 | True | `None None` |
| 2026-11-28T12:22:48Z | `dec_9162e6000027` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07083614509555503 | 0.2700423828641817 | True | `None None` |
| 2026-11-28T12:22:48Z | `dec_9162e6000027` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571525623692 | 1.4605189872461948e-06 | True | `None None` |
| 2026-11-28T12:22:48Z | `dec_9162e6000027` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999863647434 | 1.4973600025254794e-06 | True | `None None` |
| 2026-11-28T12:23:07Z | `dec_9162e6000028` | `action.succeeded` | `binary` | 0.9046739472276969 | 0.2936647688013582 | True | `None None` |
| 2026-11-28T12:23:07Z | `dec_9162e6000028` | `membership.confirmed` | `count` | 0.07535060187713077 | 0.2790739098411802 | True | `None None` |
| 2026-11-28T12:23:07Z | `dec_9162e6000028` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07151585888972709 | 0.2714940736173427 | True | `None None` |
| 2026-11-28T12:23:07Z | `dec_9162e6000028` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571443125701 | 1.386777351860812e-06 | True | `None None` |
| 2026-11-28T12:23:07Z | `dec_9162e6000028` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999997763756796 | 1.419447979958941e-06 | True | `None None` |
| 2026-11-28T12:23:28Z | `dec_9162e6000029` | `action.succeeded` | `binary` | 0.9095018649479418 | 0.28689409649582825 | True | `` |
| 2026-11-28T12:23:28Z | `dec_9162e6000029` | `membership.confirmed` | `count` | 0.07016125816393116 | 0.2690098186102594 | True | `` |
| 2026-11-28T12:23:28Z | `dec_9162e6000029` | `observed.exec.modality.visual_heavy.n` | `count` | 0.06674776519906123 | 0.2618714658583299 | True | `` |
| 2026-11-28T12:23:28Z | `dec_9162e6000029` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571802306294 | 1.3692726021615172e-06 | True | `` |
| 2026-11-28T12:23:28Z | `dec_9162e6000029` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000002024308707 | 1.4024903389742438e-06 | True | `` |

## Experiments (25 registry records)

Redacted in this section by the run logs' rules: none.

* 2026-11-28T12:15:03Z `experiment_outcome` `exp_e965faa9e3904506`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T12:15:03Z `experiment_outcome` `exp_e965faa9e3904506`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T12:15:03Z `experiment_outcome` `exp_e965faa9e3904506`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T12:15:03Z `experiment_outcome` `exp_e965faa9e3904506`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T12:15:03Z `experiment_outcome` `exp_e965faa9e3904506`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T12:15:03Z `experiment` `exp_e965faa9e3904506`: status `matured`; question: `Which of discord.get_audit_summary({"guild_id": "1000000000000000002", "limit": 1}) and discord.modify_guild({"guild_id": "1000000000000000002", "verification_level": 0}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `discord.get_audit_summary({"guild_id": "1000000000000000002", "limit": 1}) gives at least as much as discord.modify_guild({"guild_id": "1000000000000000002", "verification_level": 0}): predicted 1.14 (epistemic sd 1.42) against 1.13 (epistemic sd 1.36); probability that the order is wrong 0.498`; arms: `["discord.get_audit_summary({\"guild_id\": \"1000000000000000002\", \"limit\": 1})", "discord.modify_guild({\"guild_id\": \"1000000000000000002\", \"verification_level\": 0})"]`; supported: ``
* 2026-11-28T12:16:12Z `experiment_outcome` `exp_acb48153032c4e81`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T12:16:12Z `experiment_outcome` `exp_acb48153032c4e81`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T12:16:12Z `experiment_outcome` `exp_acb48153032c4e81`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T12:16:12Z `experiment_outcome` `exp_acb48153032c4e81`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T12:16:12Z `experiment_outcome` `exp_acb48153032c4e81`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T12:16:12Z `experiment` `exp_acb48153032c4e81`: status `matured`; question: `Which of browser.open_tab({"tab": "t1"}) and browser.scroll({"nth": 1}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `browser.open_tab({"tab": "t1"}) gives at least as much as browser.scroll({"nth": 1}): predicted 0.37 (epistemic sd 0.327) against 0.37 (epistemic sd 0.322); probability that the order is wrong 0.499`; arms: `["browser.open_tab({\"tab\": \"t1\"})", "browser.scroll({\"nth\": 1})"]`; supported: ``
* 2026-11-28T12:18:02Z `experiment` `exp_df835e41a3cc4ef9`: status `running`; question: `Which of discord.create_channel({"guild_id": "1000000000000000002", "name": "General Discussion", "type": "text"}) and browser.scroll({"tab": "t2"}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `discord.create_channel({"guild_id": "1000000000000000002", "name": "General Discussion", "type": "text"}) gives at least as much as browser.scroll({"tab": "t2"}): predicted 0.171 (epistemic sd 0.115) against 0.17 (epistemic sd 0.12); probability that the order is wrong 0.500`; arms: `["discord.create_channel({\"guild_id\": \"1000000000000000002\", \"name\": \"General Discussion\", \"type\": \"text\"})", "browser.scroll({\"tab\": \"t2\"})"]`; supported: ``
* 2026-11-28T12:18:22Z `experiment_outcome` `exp_8ec07e54224d42c7`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T12:18:22Z `experiment_outcome` `exp_8ec07e54224d42c7`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T12:18:22Z `experiment_outcome` `exp_8ec07e54224d42c7`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T12:18:22Z `experiment_outcome` `exp_8ec07e54224d42c7`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T12:18:22Z `experiment_outcome` `exp_8ec07e54224d42c7`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T12:18:22Z `experiment` `exp_8ec07e54224d42c7`: status `matured`; question: `Which of browser.scroll({"nth": 1}) and browser.read({"nth": 1}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `browser.scroll({"nth": 1}) gives at least as much as browser.read({"nth": 1}): predicted 0.176 (epistemic sd 0.118) against 0.176 (epistemic sd 0.118); probability that the order is wrong 0.499`; arms: `["browser.scroll({\"nth\": 1})", "browser.read({\"nth\": 1})"]`; supported: ``
* 2026-11-28T12:19:37Z `experiment_outcome` `exp_a4133499eb274ebb`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T12:19:37Z `experiment_outcome` `exp_a4133499eb274ebb`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T12:19:37Z `experiment_outcome` `exp_a4133499eb274ebb`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T12:19:37Z `experiment_outcome` `exp_a4133499eb274ebb`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T12:19:37Z `experiment_outcome` `exp_a4133499eb274ebb`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T12:19:37Z `experiment` `exp_a4133499eb274ebb`: status `matured`; question: `Which of browser.scroll({"nth": 1}) and discord.listen_events({"guild_id": "1000000000000000002", "seconds": 60}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `browser.scroll({"nth": 1}) gives at least as much as discord.listen_events({"guild_id": "1000000000000000002", "seconds": 60}): predicted 0.127 (epistemic sd 0.076) against 0.126 (epistemic sd 0.0783); probability that the order is wrong 0.499`; arms: `["browser.scroll({\"nth\": 1})", "discord.listen_events({\"guild_id\": \"1000000000000000002\", \"seconds\": 60})"]`; supported: ``

## Learning updates

* updates: 40 {"fast": 24, "frequent": 15, "slow_adapters": 1}
* with a measured behavioural change: 40
* meta-updates: {"applied": 0, "bootstrap_mix_last": 1.0, "meta_grad_norms_applied": [], "n": 30, "reward_versions": ["rpsi1-s1.0-7333f1f5ffc03dfa", "rpsi1-s1.0-16c9da5bf7bd6792", "rpsi1-s1.0-121eb263af806c8c", "rpsi1-s1.0-ceaa17248338bfcb", "rpsi1-s1.0-f4960b4f4937d84a", "rpsi1-s1.0-bf700a5d356e59fc", "rpsi1-s1.0-486ba5d4c493babb", "rpsi1-s1.0-53bfaa96991c5e86", "rpsi1-s1.0-1f1c6326f661fc25", "rpsi1-s1.0-666d7a8ed2e49862", "rpsi1-s1.0-f0c43eee494ff70b", "rpsi1-s1.0-a4fc8fa9d7e776f0", "rpsi1-s1.0-41a346a06f93e5fb", "rpsi1-s1.0-57e24fa284eb0fc2", "rpsi1-s1.0-93777bfddd7ecfc9", "rpsi1-s1.0-9ab1dca061068a7d", "rpsi1-s1.0-ce64d3bf33d48e8b", "rpsi1-s1.0-47ae922fc69cf042", "rpsi1-s1.0-de3c40e53bac27e5", "rpsi1-s1.0-1512869e7c09a848", "rpsi1-s1.0-a697a567bb40d51d", "rpsi1-s1.0-d79415ea0b5161f6", "rpsi1-s1.0-5250404036761c55", "rpsi1-s1.0-57a394a7f8d8ed04", "rpsi1-s1.0-2903b00086b1f4fb", "rpsi1-s1.0-74e23fb41566ecfe", "rpsi1-s1.0-03757f3c4ba3fa38", "rpsi1-s1.0-26a66bf62a5bbb27"], "skipped_reasons": {"insufficient_independent_outcomes": 16, "no_policy_update_recorded": 3, "zero_advantage": 11}}

| timescale:group | updates | non-zero | sum of delta norms | largest |
|---|---|---|---|---|
| `frequent:experiential` | 15 | 15 | 6.42024 | 1.09219 |
| `frequent:heads` | 15 | 15 | 2.32098 | 0.338426 |
| `slow_adapters:semantic_adapters` | 1 | 1 | 0.0172424 | 0.0172424 |
