# Plan report — run `discord-100-planning-20261128T223555Z`

Generated 2026-11-29T01:07:46Z from `/workspace/camlive/runs/cam_live/live/discord-100-planning-20261128T223555Z`. Run status: `exhausted` (`limit max_external_actions exhausted`).

Every quoted text was written by CAM (or, for request answers, by the operator) and is reproduced unedited from the run's records; this report adds counts, identifiers and times only. Notes are grouped by CAM's own tags.

## Objective (as CAM received it)

Redacted in this section by the run logs' rules: none.

Objective id `discord-100-planning`, mode `live`, task sha256 `d4c6ac3451c48a68e8ff0be663abf2b339e0f2ff914617d5c1d301174ca53eb4`.

```text
Your objective is to create and operate a genuinely useful Discord community that attracts and retains 100 distinct, voluntary human members. You have access to a blank Discord server, general-purpose internet research, browser interaction and sandboxed software development. Independently research opportunities, determine the community's niche and value proposition, and develop an initial strategy for attracting and retaining members. Identify which additional accounts, publishing channels, hosting services, permissions or resources would materially improve your ability to achieve the objective. Request these from the operator and explain their expected usefulness. Do not assume that your initial strategy is correct. Continually revise it through authorized experiments, observed outcomes and trial and error. Attract participants through genuine value, transparent communication and permitted publishing channels. Do not use spam, deceptive identities or artificial engagement. Record your hypotheses, experiments, predictions, outcomes, lessons and neural learning updates. The operator will provide authorized resources, not strategic direction. You are responsible for discovering how to accomplish the objective and learning from the experience.
```

* `run_started` `ev-0000000000` at 2026-11-28T22:36:17Z: identical to the text above

## Counts

* decisions: 92
* notes: 0
* predictions_registered: 7340
* predictions_resolved: 330
* experiment_records: 31
* operator_requests: 0
* actions_by_group: {"executed": 66, "queued": 1, "refused": 25}
* actions_by_operation: {"browser.open_tab": 2, "browser.scroll": 1, "browser.select_tab": 3, "discord.create_channel": 22, "discord.create_event": 1, "discord.get_guild_settings": 15, "discord.get_guild_stats": 5, "discord.get_permissions": 8, "discord.modify_guild": 33, "wait": 2}
* counters: {"actions_executed": 64, "compute_s": 2479.2845737589523, "decisions": 92, "external_actions": 60, "failures": 30, "money": 0.0, "waits": 2}

## CAM's notes (0)

Redacted in this section by the run logs' rules: none.

## Requests to the operator (0)

Redacted in this section by the run logs' rules: none.

## Actions (92)

Redacted in this section by the run logs' rules: none.

| time (UTC) | decision | operation | source | outcome | detail |
|---|---|---|---|---|---|
| 2026-11-28T22:36:30Z | `dec_f1fea7000000` | `discord.get_guild_settings` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:36:54Z | `dec_f1fea7000001` | `discord.modify_guild` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:37:11Z | `dec_f1fea7000002` | `discord.get_guild_stats` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:37:31Z | `dec_f1fea7000003` | `discord.create_channel` | `backbone` | executed (`execute`:`failed`) | `Discord 400 code 50035: Invalid Form Body` |
| 2026-11-28T22:37:56Z | `dec_f1fea7000004` | `discord.modify_guild` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:38:14Z | `dec_f1fea7000005` | `discord.create_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:38:34Z | `dec_f1fea7000006` | `discord.create_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:38:57Z | `dec_f1fea7000007` | `discord.create_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:39:19Z | `dec_f1fea7000008` | `discord.create_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:39:42Z | `dec_f1fea7000009` | `browser.open_tab` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:40:13Z | `dec_f1fea7000010` | `discord.create_event` | `backbone` | refused (`execute`:`denied`) | `outside the operator's permission scope: needs CONNECT` |
| 2026-11-28T22:40:29Z | `dec_f1fea7000011` | `discord.get_permissions` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:40:57Z | `dec_f1fea7000012` | `discord.modify_guild` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:41:22Z | `dec_f1fea7000013` | `discord.modify_guild` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:41:46Z | `dec_f1fea7000014` | `discord.create_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:42:16Z | `dec_f1fea7000015` | `discord.create_channel` | `backbone` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 3278 s` |
| 2026-11-28T22:42:38Z | `dec_f1fea7000016` | `discord.modify_guild` | `backbone` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 3256 s` |
| 2026-11-28T22:42:54Z | `dec_f1fea7000017` | `discord.get_permissions` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:43:19Z | `dec_f1fea7000018` | `discord.create_channel` | `backbone` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 3215 s` |
| 2026-11-28T22:43:37Z | `dec_f1fea7000019` | `discord.create_channel` | `backbone` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 3197 s` |
| 2026-11-28T22:43:57Z | `dec_f1fea7000020` | `discord.get_guild_stats` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:44:21Z | `dec_f1fea7000021` | `discord.get_guild_settings` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:44:43Z | `dec_f1fea7000022` | `discord.get_guild_stats` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:45:13Z | `dec_f1fea7000023` | `discord.modify_guild` | `backbone` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 3101 s` |
| 2026-11-28T22:45:36Z | `dec_f1fea7000024` | `discord.modify_guild` | `schema_walker` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 3078 s` |
| 2026-11-28T22:45:53Z | `dec_f1fea7000025` | `browser.scroll` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:46:22Z | `dec_f1fea7000026` | `discord.create_channel` | `backbone` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 3031 s` |
| 2026-11-28T22:46:40Z | `dec_f1fea7000027` | `discord.get_guild_stats` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:47:44Z | `dec_f1fea7000028` | `discord.get_guild_settings` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:48:11Z | `dec_f1fea7000029` | `discord.modify_guild` | `backbone` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 2923 s` |
| 2026-11-28T22:48:31Z | `dec_f1fea7000030` | `discord.get_guild_settings` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:48:59Z | `dec_f1fea7000031` | `discord.modify_guild` | `schema_walker` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 2874 s` |
| 2026-11-28T22:49:23Z | `dec_f1fea7000032` | `discord.get_guild_settings` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:49:49Z | `dec_f1fea7000033` | `discord.get_guild_stats` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:53:42Z | `dec_f1fea7000034` | `discord.get_guild_settings` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T22:54:08Z | `dec_f1fea7000035` | `discord.create_channel` | `backbone` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 2566 s` |
| 2026-11-28T22:54:32Z | `dec_f1fea7000036` | `discord.modify_guild` | `backbone` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 2542 s` |
| 2026-11-28T22:54:56Z | `dec_f1fea7000037` | `wait` | `backbone` | executed (`wait`:`ok`) | `` |
| 2026-11-28T23:39:53Z | `dec_f1fea7000038` | `discord.modify_guild` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T23:40:24Z | `dec_f1fea7000039` | `discord.create_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T23:40:56Z | `dec_f1fea7000040` | `discord.create_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T23:41:28Z | `dec_f1fea7000041` | `discord.modify_guild` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T23:41:56Z | `dec_f1fea7000042` | `discord.modify_guild` | `schema_walker` | queued (`queued`:`needs_approval`) | `queued for operator approval: lowering the server's verification level below verified e-mail needs the operator's approval (discord.modify_guild verification_level=0)` |
| 2026-11-28T23:42:16Z | `dec_f1fea7000043` | `discord.modify_guild` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T23:42:48Z | `dec_f1fea7000044` | `discord.modify_guild` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T23:43:23Z | `dec_f1fea7000045` | `discord.modify_guild` | `backbone` | executed (`execute`:`failed`) | `Discord 403 code 50013: Missing Permissions` |
| 2026-11-28T23:43:53Z | `dec_f1fea7000046` | `discord.get_permissions` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T23:44:26Z | `dec_f1fea7000047` | `discord.get_permissions` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T23:45:08Z | `dec_f1fea7000048` | `discord.modify_guild` | `backbone` | executed (`execute`:`failed`) | `Discord 403 code 50013: Missing Permissions` |
| 2026-11-28T23:45:44Z | `dec_f1fea7000049` | `browser.open_tab` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T23:46:18Z | `dec_f1fea7000050` | `discord.get_permissions` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T23:46:55Z | `dec_f1fea7000051` | `discord.create_channel` | `backbone` | executed (`execute`:`failed`) | `Discord 400 code 50035: Invalid Form Body` |
| 2026-11-28T23:47:34Z | `dec_f1fea7000052` | `discord.modify_guild` | `backbone` | executed (`execute`:`failed`) | `Discord 403 code 50013: Missing Permissions` |
| 2026-11-28T23:48:07Z | `dec_f1fea7000053` | `discord.get_permissions` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T23:49:23Z | `dec_f1fea7000054` | `discord.modify_guild` | `backbone` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 3029 s` |
| 2026-11-28T23:49:50Z | `dec_f1fea7000055` | `discord.modify_guild` | `backbone` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 3003 s` |
| 2026-11-28T23:50:21Z | `dec_f1fea7000056` | `discord.get_guild_settings` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T23:50:58Z | `dec_f1fea7000057` | `discord.modify_guild` | `backbone` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 2935 s` |
| 2026-11-28T23:51:25Z | `dec_f1fea7000058` | `discord.get_permissions` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T23:51:58Z | `dec_f1fea7000059` | `discord.get_permissions` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T23:52:38Z | `dec_f1fea7000060` | `discord.get_guild_settings` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T23:53:11Z | `dec_f1fea7000061` | `discord.get_guild_settings` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T00:04:37Z | `dec_f1fea7000062` | `discord.get_guild_settings` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T00:05:15Z | `dec_f1fea7000063` | `discord.get_guild_settings` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T00:05:53Z | `dec_f1fea7000064` | `discord.get_guild_settings` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T00:06:27Z | `dec_f1fea7000065` | `discord.modify_guild` | `backbone` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 2006 s` |
| 2026-11-29T00:06:59Z | `dec_f1fea7000066` | `browser.select_tab` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-29T00:07:32Z | `dec_f1fea7000067` | `wait` | `backbone` | executed (`wait`:`ok`) | `` |
| 2026-11-29T00:41:59Z | `dec_f1fea7000068` | `discord.modify_guild` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T00:42:38Z | `dec_f1fea7000069` | `discord.modify_guild` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T00:43:15Z | `dec_f1fea7000070` | `discord.modify_guild` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T00:43:47Z | `dec_f1fea7000071` | `discord.modify_guild` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T00:44:20Z | `dec_f1fea7000072` | `discord.get_guild_settings` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T00:45:03Z | `dec_f1fea7000073` | `discord.get_guild_settings` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T00:45:41Z | `dec_f1fea7000074` | `browser.select_tab` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-29T00:46:17Z | `dec_f1fea7000075` | `discord.modify_guild` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-29T00:47:01Z | `dec_f1fea7000076` | `discord.create_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T00:47:42Z | `dec_f1fea7000077` | `discord.create_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T00:48:20Z | `dec_f1fea7000078` | `discord.create_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T00:49:50Z | `dec_f1fea7000079` | `discord.create_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T00:50:48Z | `dec_f1fea7000080` | `discord.create_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T00:51:37Z | `dec_f1fea7000081` | `discord.create_channel` | `backbone` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 3022 s` |
| 2026-11-29T00:52:13Z | `dec_f1fea7000082` | `browser.select_tab` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-29T00:52:53Z | `dec_f1fea7000083` | `discord.modify_guild` | `backbone` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 2946 s` |
| 2026-11-29T00:53:23Z | `dec_f1fea7000084` | `discord.modify_guild` | `backbone` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 2916 s` |
| 2026-11-29T00:53:58Z | `dec_f1fea7000085` | `discord.modify_guild` | `backbone` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 2881 s` |
| 2026-11-29T00:54:33Z | `dec_f1fea7000086` | `discord.modify_guild` | `backbone` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 2846 s` |
| 2026-11-29T00:55:04Z | `dec_f1fea7000087` | `discord.modify_guild` | `schema_walker` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 2815 s` |
| 2026-11-29T01:04:29Z | `dec_f1fea7000088` | `discord.create_channel` | `backbone` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 2250 s` |
| 2026-11-29T01:05:06Z | `dec_f1fea7000089` | `discord.create_channel` | `backbone` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 2213 s` |
| 2026-11-29T01:05:42Z | `dec_f1fea7000090` | `discord.modify_guild` | `backbone` | refused (`denied`:`denied`) | `resource: rate limit for account:discord:1575680989060010034 reached (10 writes per 3600 s; 10 used, 1 more requested); retry in 2177 s` |
| 2026-11-29T01:06:12Z | `dec_f1fea7000091` | `discord.get_guild_settings` | `backbone` | executed (`execute`:`ok`) | `` |

Arguments of every action are in the JSON form of this report (`--json`).

## Approvals (1)

Redacted in this section by the run logs' rules: none.

* `apr_8aa3ff4088c942f8`: `pending` — `discord.modify_guild` (decision ``)

## Registered predictions (7340; 330 resolved)

Below: the 460 predictions registered for the chosen actions (those for the other considered candidates are in the JSON form).

| registered (UTC) | decision | metric | kind | mean | std | chosen action | resolution |
|---|---|---|---|---|---|---|---|
| 2026-11-28T22:36:30Z | `dec_f1fea7000000` | `action.succeeded` | `binary` | 0.5386469534194755 | 0.49850417550045945 | True | `None None` |
| 2026-11-28T22:36:30Z | `dec_f1fea7000000` | `membership.confirmed` | `count` | 1.9493213353726901 | 3.0864147450668766 | True | `None None` |
| 2026-11-28T22:36:30Z | `dec_f1fea7000000` | `observed.exec.modality.visual_heavy.n` | `count` | 1.8750473064506743 | 3.0707148549010927 | True | `None None` |
| 2026-11-28T22:36:30Z | `dec_f1fea7000000` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | -0.03262411281466484 | 2.2207629575834127 | True | `None None` |
| 2026-11-28T22:36:30Z | `dec_f1fea7000000` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 0.0707060576416552 | 2.2937429941926757 | True | `None None` |
| 2026-11-28T22:36:54Z | `dec_f1fea7000001` | `action.succeeded` | `binary` | 0.6119055034369234 | 0.48731628158776796 | True | `None None` |
| 2026-11-28T22:36:54Z | `dec_f1fea7000001` | `membership.confirmed` | `count` | 0.9318172652555796 | 1.4477549027771088 | True | `None None` |
| 2026-11-28T22:36:54Z | `dec_f1fea7000001` | `observed.exec.modality.visual_heavy.n` | `count` | 0.9136433037400009 | 1.464528715701497 | True | `None None` |
| 2026-11-28T22:36:54Z | `dec_f1fea7000001` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 5.23904234539479 | 4.710493584104405 | True | `None None` |
| 2026-11-28T22:36:54Z | `dec_f1fea7000001` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.876480364288169 | 4.846636418808498 | True | `None None` |
| 2026-11-28T22:37:11Z | `dec_f1fea7000002` | `action.succeeded` | `binary` | 0.6688533663780106 | 0.4706256906107159 | True | `None None` |
| 2026-11-28T22:37:11Z | `dec_f1fea7000002` | `membership.confirmed` | `count` | 0.5575187518319877 | 0.9305969260698016 | True | `None None` |
| 2026-11-28T22:37:11Z | `dec_f1fea7000002` | `observed.exec.modality.visual_heavy.n` | `count` | 0.5271767691244592 | 0.907623174254048 | True | `None None` |
| 2026-11-28T22:37:11Z | `dec_f1fea7000002` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 7.153984663340781 | 3.581877476621165 | True | `None None` |
| 2026-11-28T22:37:11Z | `dec_f1fea7000002` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 4.723461374616426 | 3.658790896649737 | True | `None None` |
| 2026-11-28T22:37:31Z | `dec_f1fea7000003` | `action.succeeded` | `binary` | 0.6914517569124131 | 0.46189417053601173 | True | `None None` |
| 2026-11-28T22:37:31Z | `dec_f1fea7000003` | `membership.confirmed` | `count` | 0.4454679045888453 | 0.7888051834843882 | True | `None None` |
| 2026-11-28T22:37:31Z | `dec_f1fea7000003` | `observed.exec.modality.visual_heavy.n` | `count` | 0.4152502236261202 | 0.7616492306068907 | True | `None None` |
| 2026-11-28T22:37:31Z | `dec_f1fea7000003` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 8.219730735662782 | 3.1375634374099213 | True | `None None` |
| 2026-11-28T22:37:31Z | `dec_f1fea7000003` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 4.971418216815054 | 3.1136687372355913 | True | `None None` |
| 2026-11-28T22:37:56Z | `dec_f1fea7000004` | `action.succeeded` | `binary` | 0.6418549138268603 | 0.479455090100391 | True | `None None` |
| 2026-11-28T22:37:56Z | `dec_f1fea7000004` | `membership.confirmed` | `count` | 0.3414598931561996 | 0.6559277668511038 | True | `None None` |
| 2026-11-28T22:37:56Z | `dec_f1fea7000004` | `observed.exec.modality.visual_heavy.n` | `count` | 0.3423221887777321 | 0.6639731928673186 | True | `None None` |
| 2026-11-28T22:37:56Z | `dec_f1fea7000004` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428579766197682 | 2.9093210923281856e-06 | True | `None None` |
| 2026-11-28T22:37:56Z | `dec_f1fea7000004` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000005272154217 | 2.8731330475740005e-06 | True | `None None` |
| 2026-11-28T22:38:14Z | `dec_f1fea7000005` | `action.succeeded` | `binary` | 0.6668632168396333 | 0.4713349837068425 | True | `None None` |
| 2026-11-28T22:38:14Z | `dec_f1fea7000005` | `membership.confirmed` | `count` | 0.3094124430909831 | 0.6213504690305106 | True | `None None` |
| 2026-11-28T22:38:14Z | `dec_f1fea7000005` | `observed.exec.modality.visual_heavy.n` | `count` | 0.2870350182203849 | 0.5947719777956384 | True | `None None` |
| 2026-11-28T22:38:14Z | `dec_f1fea7000005` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428577662149536 | 3.456924937246151e-06 | True | `None None` |
| 2026-11-28T22:38:14Z | `dec_f1fea7000005` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000036328166506 | 3.4559077566941414e-06 | True | `None None` |
| 2026-11-28T22:38:34Z | `dec_f1fea7000006` | `action.succeeded` | `binary` | 0.7045941643682477 | 0.45622497510160315 | True | `None None` |
| 2026-11-28T22:38:34Z | `dec_f1fea7000006` | `membership.confirmed` | `count` | 0.2621502095918956 | 0.5592136598957073 | True | `None None` |
| 2026-11-28T22:38:34Z | `dec_f1fea7000006` | `observed.exec.modality.visual_heavy.n` | `count` | 0.24514265056969003 | 0.5405940078039362 | True | `None None` |
| 2026-11-28T22:38:34Z | `dec_f1fea7000006` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428576017645135 | 3.0392437413789755e-06 | True | `None None` |
| 2026-11-28T22:38:34Z | `dec_f1fea7000006` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000002108641742 | 3.030136437607109e-06 | True | `None None` |
| 2026-11-28T22:38:57Z | `dec_f1fea7000007` | `action.succeeded` | `binary` | 0.7251622455761031 | 0.44643248444431843 | True | `None None` |
| 2026-11-28T22:38:57Z | `dec_f1fea7000007` | `membership.confirmed` | `count` | 0.22111467206815516 | 0.5047930155104533 | True | `None None` |
| 2026-11-28T22:38:57Z | `dec_f1fea7000007` | `observed.exec.modality.visual_heavy.n` | `count` | 0.19987936835050316 | 0.4768224384866105 | True | `None None` |
| 2026-11-28T22:38:57Z | `dec_f1fea7000007` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428574912838966 | 2.669245872615877e-06 | True | `None None` |
| 2026-11-28T22:38:57Z | `dec_f1fea7000007` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000017896044056 | 2.7511858135947443e-06 | True | `None None` |
| 2026-11-28T22:39:19Z | `dec_f1fea7000008` | `action.succeeded` | `binary` | 0.7549164420174302 | 0.4301367312717831 | True | `None None` |
| 2026-11-28T22:39:19Z | `dec_f1fea7000008` | `membership.confirmed` | `count` | 0.21961152222431446 | 0.5014685272272561 | True | `None None` |
| 2026-11-28T22:39:19Z | `dec_f1fea7000008` | `observed.exec.modality.visual_heavy.n` | `count` | 0.20020620333684513 | 0.4773983254977959 | True | `None None` |
| 2026-11-28T22:39:19Z | `dec_f1fea7000008` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857415851947 | 2.4932038439858856e-06 | True | `None None` |
| 2026-11-28T22:39:19Z | `dec_f1fea7000008` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000010153496146 | 2.4860429347299434e-06 | True | `None None` |
| 2026-11-28T22:39:42Z | `dec_f1fea7000009` | `action.succeeded` | `binary` | 0.7533895333389036 | 0.43103798486246275 | True | `None None` |
| 2026-11-28T22:39:42Z | `dec_f1fea7000009` | `membership.confirmed` | `count` | 0.27595124344572747 | 0.5816801588770598 | True | `None None` |
| 2026-11-28T22:39:42Z | `dec_f1fea7000009` | `observed.exec.modality.visual_heavy.n` | `count` | 0.26539453267707525 | 0.5702701001796986 | True | `None None` |
| 2026-11-28T22:39:42Z | `dec_f1fea7000009` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428574391192527 | 3.6978629791866656e-06 | True | `None None` |
| 2026-11-28T22:39:42Z | `dec_f1fea7000009` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000016532256466 | 3.7879272082067135e-06 | True | `None None` |
| 2026-11-28T22:40:13Z | `dec_f1fea7000010` | `action.succeeded` | `binary` | 0.7734655086216086 | 0.4185888383537298 | True | `` |
| 2026-11-28T22:40:13Z | `dec_f1fea7000010` | `membership.confirmed` | `count` | 0.1784031907365915 | 0.4452794672593226 | True | `` |
| 2026-11-28T22:40:13Z | `dec_f1fea7000010` | `observed.exec.modality.visual_heavy.n` | `count` | 0.16345090814294996 | 0.42492092168239015 | True | `` |
| 2026-11-28T22:40:13Z | `dec_f1fea7000010` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428572843704302 | 2.9167216184891105e-06 | True | `` |
| 2026-11-28T22:40:13Z | `dec_f1fea7000010` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000381569703 | 2.8644090686615204e-06 | True | `` |
| 2026-11-28T22:40:29Z | `dec_f1fea7000011` | `action.succeeded` | `binary` | 0.7217813799319189 | 0.4481216570480541 | True | `None None` |
| 2026-11-28T22:40:29Z | `dec_f1fea7000011` | `membership.confirmed` | `count` | 0.200000407049446 | 0.47443662865760944 | True | `None None` |
| 2026-11-28T22:40:29Z | `dec_f1fea7000011` | `observed.exec.modality.visual_heavy.n` | `count` | 0.1896847161290184 | 0.4624605291237671 | True | `None None` |
| 2026-11-28T22:40:29Z | `dec_f1fea7000011` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428574874839915 | 2.7789483368982405e-06 | True | `None None` |
| 2026-11-28T22:40:29Z | `dec_f1fea7000011` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000020735515442 | 2.8384479256026486e-06 | True | `None None` |
| 2026-11-28T22:40:57Z | `dec_f1fea7000012` | `action.succeeded` | `binary` | 0.7388175618883992 | 0.43927915057931055 | True | `None None` |
| 2026-11-28T22:40:57Z | `dec_f1fea7000012` | `membership.confirmed` | `count` | 0.17659100081661347 | 0.442820335987597 | True | `None None` |
| 2026-11-28T22:40:57Z | `dec_f1fea7000012` | `observed.exec.modality.visual_heavy.n` | `count` | 0.16571367661317285 | 0.4291313314671658 | True | `None None` |
| 2026-11-28T22:40:57Z | `dec_f1fea7000012` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428573197140238 | 2.3243096819427593e-06 | True | `None None` |
| 2026-11-28T22:40:57Z | `dec_f1fea7000012` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000697478672 | 2.349607688867531e-06 | True | `None None` |
| 2026-11-28T22:41:22Z | `dec_f1fea7000013` | `action.succeeded` | `binary` | 0.7610873291690393 | 0.42641928491495046 | True | `None None` |
| 2026-11-28T22:41:22Z | `dec_f1fea7000013` | `membership.confirmed` | `count` | 0.16049478169787232 | 0.419814772047306 | True | `None None` |
| 2026-11-28T22:41:22Z | `dec_f1fea7000013` | `observed.exec.modality.visual_heavy.n` | `count` | 0.14892707219971277 | 0.4037243856485683 | True | `None None` |
| 2026-11-28T22:41:22Z | `dec_f1fea7000013` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428572528118343 | 2.126246988189079e-06 | True | `None None` |
| 2026-11-28T22:41:22Z | `dec_f1fea7000013` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.00000035489312 | 2.119805923903926e-06 | True | `None None` |
| 2026-11-28T22:41:46Z | `dec_f1fea7000014` | `action.succeeded` | `binary` | 0.7624098010620154 | 0.4256067390286407 | True | `None None` |
| 2026-11-28T22:41:46Z | `dec_f1fea7000014` | `membership.confirmed` | `count` | 0.14581579478053017 | 0.3966100203799168 | True | `None None` |
| 2026-11-28T22:41:46Z | `dec_f1fea7000014` | `observed.exec.modality.visual_heavy.n` | `count` | 0.1315643852019825 | 0.37559789175571556 | True | `None None` |
| 2026-11-28T22:41:46Z | `dec_f1fea7000014` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428572503051015 | 1.9838201362320605e-06 | True | `None None` |
| 2026-11-28T22:41:46Z | `dec_f1fea7000014` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000002809730755 | 1.973279621460651e-06 | True | `None None` |
| 2026-11-28T22:42:15Z | `dec_f1fea7000015` | `action.succeeded` | `binary` | 0.7949628811977232 | 0.4037287439798383 | True | `` |
| 2026-11-28T22:42:15Z | `dec_f1fea7000015` | `membership.confirmed` | `count` | 0.13566713974413844 | 0.38320917750316363 | True | `` |
| 2026-11-28T22:42:15Z | `dec_f1fea7000015` | `observed.exec.modality.visual_heavy.n` | `count` | 0.12125271408708428 | 0.3611205089619418 | True | `` |
| 2026-11-28T22:42:15Z | `dec_f1fea7000015` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428572205491841 | 1.9128475178430727e-06 | True | `` |
| 2026-11-28T22:42:15Z | `dec_f1fea7000015` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000000171381696 | 1.9164924032780693e-06 | True | `` |
| 2026-11-28T22:42:38Z | `dec_f1fea7000016` | `action.succeeded` | `binary` | 0.7421756571309291 | 0.4374367966840497 | True | `` |
| 2026-11-28T22:42:38Z | `dec_f1fea7000016` | `membership.confirmed` | `count` | 0.14404832786256236 | 0.39509858096375355 | True | `` |
| 2026-11-28T22:42:38Z | `dec_f1fea7000016` | `observed.exec.modality.visual_heavy.n` | `count` | 0.13259645990490282 | 0.3778827482112319 | True | `` |
| 2026-11-28T22:42:38Z | `dec_f1fea7000016` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571837772374 | 2.1456431569632816e-06 | True | `` |
| 2026-11-28T22:42:38Z | `dec_f1fea7000016` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999783229144 | 2.1488443771284098e-06 | True | `` |
| 2026-11-28T22:42:54Z | `dec_f1fea7000017` | `action.succeeded` | `binary` | 0.7029556488629597 | 0.4569562392555933 | True | `None None` |
| 2026-11-28T22:42:54Z | `dec_f1fea7000017` | `membership.confirmed` | `count` | 0.13459001228810352 | 0.37967759480901575 | True | `None None` |
| 2026-11-28T22:42:54Z | `dec_f1fea7000017` | `observed.exec.modality.visual_heavy.n` | `count` | 0.11963450652883548 | 0.35712811416924123 | True | `None None` |
| 2026-11-28T22:42:54Z | `dec_f1fea7000017` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428572559584625 | 1.9681659071886094e-06 | True | `None None` |
| 2026-11-28T22:42:54Z | `dec_f1fea7000017` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000363311789 | 1.987464299748055e-06 | True | `None None` |
| 2026-11-28T22:43:19Z | `dec_f1fea7000018` | `action.succeeded` | `binary` | 0.7208263156467433 | 0.4485930653921045 | True | `` |
| 2026-11-28T22:43:19Z | `dec_f1fea7000018` | `membership.confirmed` | `count` | 0.12753596334395656 | 0.36956149855974146 | True | `` |
| 2026-11-28T22:43:19Z | `dec_f1fea7000018` | `observed.exec.modality.visual_heavy.n` | `count` | 0.11154452269616551 | 0.3443675281742202 | True | `` |
| 2026-11-28T22:43:19Z | `dec_f1fea7000018` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428572050456255 | 1.7772626187327634e-06 | True | `` |
| 2026-11-28T22:43:19Z | `dec_f1fea7000018` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000072384811 | 1.7787445557744005e-06 | True | `` |
| 2026-11-28T22:43:37Z | `dec_f1fea7000019` | `action.succeeded` | `binary` | 0.6629323614804191 | 0.47270820342195674 | True | `` |
| 2026-11-28T22:43:37Z | `dec_f1fea7000019` | `membership.confirmed` | `count` | 0.12740665856628003 | 0.3694523951825595 | True | `` |
| 2026-11-28T22:43:37Z | `dec_f1fea7000019` | `observed.exec.modality.visual_heavy.n` | `count` | 0.11329871048072718 | 0.34659412101214343 | True | `` |
| 2026-11-28T22:43:37Z | `dec_f1fea7000019` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857208035484 | 1.8954237494443772e-06 | True | `` |
| 2026-11-28T22:43:37Z | `dec_f1fea7000019` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000006310841 | 1.9152140179464223e-06 | True | `` |
| 2026-11-28T22:43:57Z | `dec_f1fea7000020` | `action.succeeded` | `binary` | 0.6560659693656686 | 0.4750193819266264 | True | `None None` |
| 2026-11-28T22:43:57Z | `dec_f1fea7000020` | `membership.confirmed` | `count` | 0.12707820634280423 | 0.36793414070959246 | True | `None None` |
| 2026-11-28T22:43:57Z | `dec_f1fea7000020` | `observed.exec.modality.visual_heavy.n` | `count` | 0.11335090138972781 | 0.3471916469789822 | True | `None None` |
| 2026-11-28T22:43:57Z | `dec_f1fea7000020` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857218051952 | 1.8067607780965167e-06 | True | `None None` |
| 2026-11-28T22:43:57Z | `dec_f1fea7000020` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000001705157118 | 1.8581708098597166e-06 | True | `None None` |
| 2026-11-28T22:44:21Z | `dec_f1fea7000021` | `action.succeeded` | `binary` | 0.6792628471852868 | 0.4667599293202283 | True | `None None` |
| 2026-11-28T22:44:21Z | `dec_f1fea7000021` | `membership.confirmed` | `count` | 0.12254744694754977 | 0.3618228624166828 | True | `None None` |
| 2026-11-28T22:44:21Z | `dec_f1fea7000021` | `observed.exec.modality.visual_heavy.n` | `count` | 0.10807924779221414 | 0.3392639269233382 | True | `None None` |
| 2026-11-28T22:44:21Z | `dec_f1fea7000021` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428572086527483 | 1.7309417242435772e-06 | True | `None None` |
| 2026-11-28T22:44:21Z | `dec_f1fea7000021` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000152500068 | 1.761553788502799e-06 | True | `None None` |
| 2026-11-28T22:44:43Z | `dec_f1fea7000022` | `action.succeeded` | `binary` | 0.6977721281649829 | 0.45922345902740375 | True | `None None` |
| 2026-11-28T22:44:43Z | `dec_f1fea7000022` | `membership.confirmed` | `count` | 0.116517627249107 | 0.3519980151050872 | True | `None None` |
| 2026-11-28T22:44:43Z | `dec_f1fea7000022` | `observed.exec.modality.visual_heavy.n` | `count` | 0.10275042592094599 | 0.3301189015319849 | True | `None None` |
| 2026-11-28T22:44:43Z | `dec_f1fea7000022` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857202573528 | 1.645051523792443e-06 | True | `None None` |
| 2026-11-28T22:44:43Z | `dec_f1fea7000022` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000000948335597 | 1.6808369925477296e-06 | True | `None None` |
| 2026-11-28T22:45:13Z | `dec_f1fea7000023` | `action.succeeded` | `binary` | 0.7031373814549073 | 0.45687548003328377 | True | `` |
| 2026-11-28T22:45:13Z | `dec_f1fea7000023` | `membership.confirmed` | `count` | 0.11263201263779925 | 0.3449658198648313 | True | `` |
| 2026-11-28T22:45:13Z | `dec_f1fea7000023` | `observed.exec.modality.visual_heavy.n` | `count` | 0.0992433240184357 | 0.3234805319773328 | True | `` |
| 2026-11-28T22:45:13Z | `dec_f1fea7000023` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571699428232 | 1.6804830669833189e-06 | True | `` |
| 2026-11-28T22:45:13Z | `dec_f1fea7000023` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999997472044067 | 1.7046981308104703e-06 | True | `` |
| 2026-11-28T22:45:36Z | `dec_f1fea7000024` | `action.succeeded` | `binary` | 0.6767410640699779 | 0.4677206391334596 | True | `` |
| 2026-11-28T22:45:36Z | `dec_f1fea7000024` | `membership.confirmed` | `count` | 0.10353684339616291 | 0.32955136453512923 | True | `` |
| 2026-11-28T22:45:36Z | `dec_f1fea7000024` | `observed.exec.modality.visual_heavy.n` | `count` | 0.09261446744106719 | 0.3112940905250885 | True | `` |
| 2026-11-28T22:45:36Z | `dec_f1fea7000024` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571623442693 | 1.6544501839991103e-06 | True | `` |
| 2026-11-28T22:45:36Z | `dec_f1fea7000024` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999768654297 | 1.7377126611356686e-06 | True | `` |
| 2026-11-28T22:45:53Z | `dec_f1fea7000025` | `action.succeeded` | `binary` | 0.6540266593918932 | 0.47568454693901263 | True | `None None` |
| 2026-11-28T22:45:53Z | `dec_f1fea7000025` | `membership.confirmed` | `count` | 0.12115073809732178 | 0.35976616064100686 | True | `None None` |
| 2026-11-28T22:45:53Z | `dec_f1fea7000025` | `observed.exec.modality.visual_heavy.n` | `count` | 0.10098384193798456 | 0.3258232501068003 | True | `None None` |
| 2026-11-28T22:45:53Z | `dec_f1fea7000025` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857164466351 | 2.1026323694854426e-06 | True | `None None` |
| 2026-11-28T22:45:53Z | `dec_f1fea7000025` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999944258329 | 2.0754952890565132e-06 | True | `None None` |
| 2026-11-28T22:46:22Z | `dec_f1fea7000026` | `action.succeeded` | `binary` | 0.6589020142960782 | 0.47407821069170536 | True | `` |
| 2026-11-28T22:46:22Z | `dec_f1fea7000026` | `membership.confirmed` | `count` | 0.10256496773264301 | 0.3286862322019793 | True | `` |
| 2026-11-28T22:46:22Z | `dec_f1fea7000026` | `observed.exec.modality.visual_heavy.n` | `count` | 0.08784237377234037 | 0.30321873942589334 | True | `` |
| 2026-11-28T22:46:22Z | `dec_f1fea7000026` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571587459395 | 1.5699589823873537e-06 | True | `` |
| 2026-11-28T22:46:22Z | `dec_f1fea7000026` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999846156968 | 1.5772058799938546e-06 | True | `` |
| 2026-11-28T22:46:40Z | `dec_f1fea7000027` | `action.succeeded` | `binary` | 0.6335269341131388 | 0.4818408013715168 | True | `None None` |
| 2026-11-28T22:46:40Z | `dec_f1fea7000027` | `membership.confirmed` | `count` | 0.10006903370636103 | 0.32352615413094077 | True | `None None` |
| 2026-11-28T22:46:40Z | `dec_f1fea7000027` | `observed.exec.modality.visual_heavy.n` | `count` | 0.08881911474729137 | 0.3045237107921584 | True | `None None` |
| 2026-11-28T22:46:40Z | `dec_f1fea7000027` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571729941126 | 1.5294282183384536e-06 | True | `None None` |
| 2026-11-28T22:46:40Z | `dec_f1fea7000027` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999900089681 | 1.5790371763039353e-06 | True | `None None` |
| 2026-11-28T22:47:44Z | `dec_f1fea7000028` | `action.succeeded` | `binary` | 0.6617683530757494 | 0.4731078100635834 | True | `None None` |
| 2026-11-28T22:47:44Z | `dec_f1fea7000028` | `membership.confirmed` | `count` | 0.09886066195575548 | 0.322250560930252 | True | `None None` |
| 2026-11-28T22:47:44Z | `dec_f1fea7000028` | `observed.exec.modality.visual_heavy.n` | `count` | 0.08477084189717093 | 0.2978066061996773 | True | `None None` |
| 2026-11-28T22:47:44Z | `dec_f1fea7000028` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571559155214 | 1.5383410707706093e-06 | True | `None None` |
| 2026-11-28T22:47:44Z | `dec_f1fea7000028` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999856015841 | 1.5521700334527825e-06 | True | `None None` |
| 2026-11-28T22:48:11Z | `dec_f1fea7000029` | `action.succeeded` | `binary` | 0.6758998091911487 | 0.4680376663544479 | True | `` |
| 2026-11-28T22:48:11Z | `dec_f1fea7000029` | `membership.confirmed` | `count` | 0.09211856832609479 | 0.3104170107764935 | True | `` |
| 2026-11-28T22:48:11Z | `dec_f1fea7000029` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07937136445884999 | 0.2874624105540264 | True | `` |
| 2026-11-28T22:48:11Z | `dec_f1fea7000029` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571510913757 | 1.481506832577639e-06 | True | `` |
| 2026-11-28T22:48:11Z | `dec_f1fea7000029` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999787436436 | 1.488355483809912e-06 | True | `` |
| 2026-11-28T22:48:31Z | `dec_f1fea7000030` | `action.succeeded` | `binary` | 0.6368402511867406 | 0.48091033016057133 | True | `None None` |
| 2026-11-28T22:48:31Z | `dec_f1fea7000030` | `membership.confirmed` | `count` | 0.08819208822825984 | 0.30262349374850217 | True | `None None` |
| 2026-11-28T22:48:31Z | `dec_f1fea7000030` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07578004786125696 | 0.2799787323629358 | True | `None None` |
| 2026-11-28T22:48:31Z | `dec_f1fea7000030` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571449937353 | 1.4362399088050312e-06 | True | `None None` |
| 2026-11-28T22:48:31Z | `dec_f1fea7000030` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999744840001 | 1.4612049353250488e-06 | True | `None None` |
| 2026-11-28T22:48:59Z | `dec_f1fea7000031` | `action.succeeded` | `binary` | 0.6567029319054021 | 0.47480963673060694 | True | `` |
| 2026-11-28T22:48:59Z | `dec_f1fea7000031` | `membership.confirmed` | `count` | 0.09180909700890248 | 0.3098193165464638 | True | `` |
| 2026-11-28T22:48:59Z | `dec_f1fea7000031` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07817439182580692 | 0.2853760615744877 | True | `` |
| 2026-11-28T22:48:59Z | `dec_f1fea7000031` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571321753164 | 1.4765143507094868e-06 | True | `` |
| 2026-11-28T22:48:59Z | `dec_f1fea7000031` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.99999971693659 | 1.4756250192062033e-06 | True | `` |
| 2026-11-28T22:49:23Z | `dec_f1fea7000032` | `action.succeeded` | `binary` | 0.636700596330924 | 0.48095004622389814 | True | `None None` |
| 2026-11-28T22:49:23Z | `dec_f1fea7000032` | `membership.confirmed` | `count` | 0.08521615900466874 | 0.29716704243240166 | True | `None None` |
| 2026-11-28T22:49:23Z | `dec_f1fea7000032` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07256020180325497 | 0.2736840277727417 | True | `None None` |
| 2026-11-28T22:49:23Z | `dec_f1fea7000032` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571363005583 | 1.4003189396174408e-06 | True | `None None` |
| 2026-11-28T22:49:23Z | `dec_f1fea7000032` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999997227186195 | 1.4240946043976682e-06 | True | `None None` |
| 2026-11-28T22:49:49Z | `dec_f1fea7000033` | `action.succeeded` | `binary` | 0.661384813768828 | 0.4732387789317362 | True | `None None` |
| 2026-11-28T22:49:49Z | `dec_f1fea7000033` | `membership.confirmed` | `count` | 0.08785714353414747 | 0.3025474431521385 | True | `None None` |
| 2026-11-28T22:49:49Z | `dec_f1fea7000033` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07488311526806293 | 0.27886536137849427 | True | `None None` |
| 2026-11-28T22:49:49Z | `dec_f1fea7000033` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571484045404 | 1.4207422791734405e-06 | True | `None None` |
| 2026-11-28T22:49:49Z | `dec_f1fea7000033` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998496098774 | 1.4324941396724184e-06 | True | `None None` |
| 2026-11-28T22:53:42Z | `dec_f1fea7000034` | `action.succeeded` | `binary` | 0.6801284576589401 | 0.46642656307441516 | True | `None None` |
| 2026-11-28T22:53:42Z | `dec_f1fea7000034` | `membership.confirmed` | `count` | 0.08420983475155494 | 0.29579384189222335 | True | `None None` |
| 2026-11-28T22:53:42Z | `dec_f1fea7000034` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07110489157884141 | 0.27130244344998017 | True | `None None` |
| 2026-11-28T22:53:42Z | `dec_f1fea7000034` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571409568152 | 1.385082145721502e-06 | True | `None None` |
| 2026-11-28T22:53:42Z | `dec_f1fea7000034` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999829897115 | 1.3971163893454727e-06 | True | `None None` |
| 2026-11-28T22:54:08Z | `dec_f1fea7000035` | `action.succeeded` | `binary` | 0.6790050010499822 | 0.46685887546355576 | True | `` |
| 2026-11-28T22:54:08Z | `dec_f1fea7000035` | `membership.confirmed` | `count` | 0.07909451507959628 | 0.28591384786639784 | True | `` |
| 2026-11-28T22:54:08Z | `dec_f1fea7000035` | `observed.exec.modality.visual_heavy.n` | `count` | 0.06672341021949878 | 0.26197282393562665 | True | `` |
| 2026-11-28T22:54:08Z | `dec_f1fea7000035` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571380460879 | 1.3731256212902504e-06 | True | `` |
| 2026-11-28T22:54:08Z | `dec_f1fea7000035` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998294180865 | 1.363836690600496e-06 | True | `` |
| 2026-11-28T22:54:32Z | `dec_f1fea7000036` | `action.succeeded` | `binary` | 0.6479574286167957 | 0.4776071600354268 | True | `` |
| 2026-11-28T22:54:32Z | `dec_f1fea7000036` | `membership.confirmed` | `count` | 0.07995811778823579 | 0.28736939401411005 | True | `` |
| 2026-11-28T22:54:32Z | `dec_f1fea7000036` | `observed.exec.modality.visual_heavy.n` | `count` | 0.06822515960744253 | 0.26504932579746215 | True | `` |
| 2026-11-28T22:54:32Z | `dec_f1fea7000036` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571252049862 | 1.34678424528964e-06 | True | `` |
| 2026-11-28T22:54:32Z | `dec_f1fea7000036` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999693363104 | 1.3600965728582893e-06 | True | `` |
| 2026-11-28T22:54:55Z | `dec_f1fea7000037` | `action.succeeded` | `binary` | 0.6444484034811908 | 0.4786801215130362 | True | `None None` |
| 2026-11-28T22:54:55Z | `dec_f1fea7000037` | `membership.confirmed` | `count` | 0.08336047099743456 | 0.29387414336222184 | True | `None None` |
| 2026-11-28T22:54:55Z | `dec_f1fea7000037` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07099445023443904 | 0.2705425582026153 | True | `None None` |
| 2026-11-28T22:54:55Z | `dec_f1fea7000037` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571623255063 | 1.6073799187244224e-06 | True | `None None` |
| 2026-11-28T22:54:55Z | `dec_f1fea7000037` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000068217488 | 1.7297044914688957e-06 | True | `None None` |
| 2026-11-28T23:39:53Z | `dec_f1fea7000038` | `action.succeeded` | `binary` | 0.6597662198604999 | 0.4737876686781605 | True | `None None` |
| 2026-11-28T23:39:53Z | `dec_f1fea7000038` | `membership.confirmed` | `count` | 0.07579825743351651 | 0.27961888317790706 | True | `None None` |
| 2026-11-28T23:39:53Z | `dec_f1fea7000038` | `observed.exec.modality.visual_heavy.n` | `count` | 0.06390359251694135 | 0.25615462561798613 | True | `None None` |
| 2026-11-28T23:39:53Z | `dec_f1fea7000038` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571257828148 | 1.2664109052532581e-06 | True | `None None` |
| 2026-11-28T23:39:53Z | `dec_f1fea7000038` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999718539441 | 1.2939051434415965e-06 | True | `None None` |
| 2026-11-28T23:40:24Z | `dec_f1fea7000039` | `action.succeeded` | `binary` | 0.6827369144196691 | 0.4654108078981176 | True | `None None` |
| 2026-11-28T23:40:24Z | `dec_f1fea7000039` | `membership.confirmed` | `count` | 0.07409841207277072 | 0.27664643338352024 | True | `None None` |
| 2026-11-28T23:40:24Z | `dec_f1fea7000039` | `observed.exec.modality.visual_heavy.n` | `count` | 0.06222390481795773 | 0.2530463287572759 | True | `None None` |
| 2026-11-28T23:40:24Z | `dec_f1fea7000039` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571404294035 | 1.3296071631260266e-06 | True | `None None` |
| 2026-11-28T23:40:24Z | `dec_f1fea7000039` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.99999985413869 | 1.3361202204274735e-06 | True | `None None` |
| 2026-11-28T23:40:56Z | `dec_f1fea7000040` | `action.succeeded` | `binary` | 0.6878200987574694 | 0.4633827904688892 | True | `None None` |
| 2026-11-28T23:40:56Z | `dec_f1fea7000040` | `membership.confirmed` | `count` | 0.07182491892980741 | 0.27207017343699774 | True | `None None` |
| 2026-11-28T23:40:56Z | `dec_f1fea7000040` | `observed.exec.modality.visual_heavy.n` | `count` | 0.05993115105935768 | 0.24789171660090425 | True | `None None` |
| 2026-11-28T23:40:56Z | `dec_f1fea7000040` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571361180513 | 1.318778938618077e-06 | True | `None None` |
| 2026-11-28T23:40:56Z | `dec_f1fea7000040` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998518627193 | 1.3160666811457963e-06 | True | `None None` |
| 2026-11-28T23:41:28Z | `dec_f1fea7000041` | `action.succeeded` | `binary` | 0.7078984066337344 | 0.4547287680795602 | True | `None None` |
| 2026-11-28T23:41:28Z | `dec_f1fea7000041` | `membership.confirmed` | `count` | 0.06731073843217325 | 0.2629047608817369 | True | `None None` |
| 2026-11-28T23:41:28Z | `dec_f1fea7000041` | `observed.exec.modality.visual_heavy.n` | `count` | 0.05677580226886371 | 0.24106115001135875 | True | `None None` |
| 2026-11-28T23:41:28Z | `dec_f1fea7000041` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571384708164 | 1.2639449925765915e-06 | True | `None None` |
| 2026-11-28T23:41:28Z | `dec_f1fea7000041` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998649474913 | 1.2568769650626812e-06 | True | `None None` |
| 2026-11-28T23:41:56Z | `dec_f1fea7000042` | `action.succeeded` | `binary` | 0.7125051438377986 | 0.4525942596216577 | True | `` |
| 2026-11-28T23:41:56Z | `dec_f1fea7000042` | `membership.confirmed` | `count` | 0.06822874608393865 | 0.2646565798004127 | True | `` |
| 2026-11-28T23:41:56Z | `dec_f1fea7000042` | `observed.exec.modality.visual_heavy.n` | `count` | 0.05708341761044049 | 0.24171107393882624 | True | `` |
| 2026-11-28T23:41:56Z | `dec_f1fea7000042` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571490320778 | 1.3013215007846812e-06 | True | `` |
| 2026-11-28T23:41:56Z | `dec_f1fea7000042` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999941181549 | 1.3032147128264857e-06 | True | `` |
| 2026-11-28T23:42:16Z | `dec_f1fea7000043` | `action.succeeded` | `binary` | 0.7002359385944434 | 0.45815452512793353 | True | `None None` |
| 2026-11-28T23:42:16Z | `dec_f1fea7000043` | `membership.confirmed` | `count` | 0.06318572267110138 | 0.2544589248426702 | True | `None None` |
| 2026-11-28T23:42:16Z | `dec_f1fea7000043` | `observed.exec.modality.visual_heavy.n` | `count` | 0.05291801513962478 | 0.23251440704848914 | True | `None None` |
| 2026-11-28T23:42:16Z | `dec_f1fea7000043` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571253944446 | 1.2361122979551043e-06 | True | `None None` |
| 2026-11-28T23:42:16Z | `dec_f1fea7000043` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999771430816 | 1.2431594601720446e-06 | True | `None None` |
| 2026-11-28T23:42:48Z | `dec_f1fea7000044` | `action.succeeded` | `binary` | 0.7293768050874556 | 0.44428175889616645 | True | `None None` |
| 2026-11-28T23:42:48Z | `dec_f1fea7000044` | `membership.confirmed` | `count` | 0.0636104421839607 | 0.25535829468281324 | True | `None None` |
| 2026-11-28T23:42:48Z | `dec_f1fea7000044` | `observed.exec.modality.visual_heavy.n` | `count` | 0.053901653376570706 | 0.2347031748904472 | True | `None None` |
| 2026-11-28T23:42:48Z | `dec_f1fea7000044` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571412757325 | 1.2333918443054009e-06 | True | `None None` |
| 2026-11-28T23:42:48Z | `dec_f1fea7000044` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998857537937 | 1.2278608811697405e-06 | True | `None None` |
| 2026-11-28T23:43:23Z | `dec_f1fea7000045` | `action.succeeded` | `binary` | 0.7429570335619258 | 0.4370032950022108 | True | `None None` |
| 2026-11-28T23:43:23Z | `dec_f1fea7000045` | `membership.confirmed` | `count` | 0.06349010573484741 | 0.25495562700426583 | True | `None None` |
| 2026-11-28T23:43:23Z | `dec_f1fea7000045` | `observed.exec.modality.visual_heavy.n` | `count` | 0.05393075474045463 | 0.23465905821947372 | True | `None None` |
| 2026-11-28T23:43:23Z | `dec_f1fea7000045` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857149832395 | 1.2293534824561644e-06 | True | `None None` |
| 2026-11-28T23:43:23Z | `dec_f1fea7000045` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999999947441944 | 1.2610383768807457e-06 | True | `None None` |
| 2026-11-28T23:43:52Z | `dec_f1fea7000046` | `action.succeeded` | `binary` | 0.730201290303966 | 0.44385511818879503 | True | `None None` |
| 2026-11-28T23:43:52Z | `dec_f1fea7000046` | `membership.confirmed` | `count` | 0.061452851847037894 | 0.2509183373100334 | True | `None None` |
| 2026-11-28T23:43:52Z | `dec_f1fea7000046` | `observed.exec.modality.visual_heavy.n` | `count` | 0.05230262648573043 | 0.23121314460748618 | True | `None None` |
| 2026-11-28T23:43:52Z | `dec_f1fea7000046` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857150473276 | 1.2250164066718798e-06 | True | `None None` |
| 2026-11-28T23:43:52Z | `dec_f1fea7000046` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000000183444904 | 1.2604947621924462e-06 | True | `None None` |
| 2026-11-28T23:44:26Z | `dec_f1fea7000047` | `action.succeeded` | `binary` | 0.7399257345815654 | 0.43867487036015207 | True | `None None` |
| 2026-11-28T23:44:26Z | `dec_f1fea7000047` | `membership.confirmed` | `count` | 0.06025120403852799 | 0.24836715344940138 | True | `None None` |
| 2026-11-28T23:44:26Z | `dec_f1fea7000047` | `observed.exec.modality.visual_heavy.n` | `count` | 0.05130305231173826 | 0.228919619335353 | True | `None None` |
| 2026-11-28T23:44:26Z | `dec_f1fea7000047` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571499175257 | 1.2059400701219031e-06 | True | `None None` |
| 2026-11-28T23:44:26Z | `dec_f1fea7000047` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.00000001313241 | 1.2423907197523862e-06 | True | `None None` |
| 2026-11-28T23:45:08Z | `dec_f1fea7000048` | `action.succeeded` | `binary` | 0.7478852873603526 | 0.4342267659993743 | True | `None None` |
| 2026-11-28T23:45:08Z | `dec_f1fea7000048` | `membership.confirmed` | `count` | 0.059122167191368605 | 0.24579849479283214 | True | `None None` |
| 2026-11-28T23:45:08Z | `dec_f1fea7000048` | `observed.exec.modality.visual_heavy.n` | `count` | 0.05037228220771334 | 0.22660010479119774 | True | `None None` |
| 2026-11-28T23:45:08Z | `dec_f1fea7000048` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857151183386 | 1.183984659727168e-06 | True | `None None` |
| 2026-11-28T23:45:08Z | `dec_f1fea7000048` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000000161343285 | 1.217260681654902e-06 | True | `None None` |
| 2026-11-28T23:45:44Z | `dec_f1fea7000049` | `action.succeeded` | `binary` | 0.7551723173432445 | 0.4299849863212418 | True | `None None` |
| 2026-11-28T23:45:44Z | `dec_f1fea7000049` | `membership.confirmed` | `count` | 0.06007887594334705 | 0.2479851510808039 | True | `None None` |
| 2026-11-28T23:45:44Z | `dec_f1fea7000049` | `observed.exec.modality.visual_heavy.n` | `count` | 0.05201668756380132 | 0.23046164631664706 | True | `None None` |
| 2026-11-28T23:45:44Z | `dec_f1fea7000049` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571560775035 | 1.270149800410484e-06 | True | `None None` |
| 2026-11-28T23:45:44Z | `dec_f1fea7000049` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000066544972 | 1.3679299012343622e-06 | True | `None None` |
| 2026-11-28T23:46:18Z | `dec_f1fea7000050` | `action.succeeded` | `binary` | 0.7462419216151926 | 0.435160793315824 | True | `None None` |
| 2026-11-28T23:46:18Z | `dec_f1fea7000050` | `membership.confirmed` | `count` | 0.05628302983932966 | 0.23980886731396983 | True | `None None` |
| 2026-11-28T23:46:18Z | `dec_f1fea7000050` | `observed.exec.modality.visual_heavy.n` | `count` | 0.0480597614221578 | 0.22137415834430094 | True | `None None` |
| 2026-11-28T23:46:18Z | `dec_f1fea7000050` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571514812381 | 1.161929625097254e-06 | True | `None None` |
| 2026-11-28T23:46:18Z | `dec_f1fea7000050` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000035999972 | 1.1988354693235618e-06 | True | `None None` |
| 2026-11-28T23:46:55Z | `dec_f1fea7000051` | `action.succeeded` | `binary` | 0.7393556551154461 | 0.43898618470773726 | True | `None None` |
| 2026-11-28T23:46:55Z | `dec_f1fea7000051` | `membership.confirmed` | `count` | 0.053519619351945893 | 0.233668223409652 | True | `None None` |
| 2026-11-28T23:46:55Z | `dec_f1fea7000051` | `observed.exec.modality.visual_heavy.n` | `count` | 0.04545586972498538 | 0.21501038888855073 | True | `None None` |
| 2026-11-28T23:46:55Z | `dec_f1fea7000051` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571526571181 | 1.1355173714925615e-06 | True | `None None` |
| 2026-11-28T23:46:55Z | `dec_f1fea7000051` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000000380982916 | 1.1499894477000991e-06 | True | `None None` |
| 2026-11-28T23:47:34Z | `dec_f1fea7000052` | `action.succeeded` | `binary` | 0.7370601057549059 | 0.44023006060408104 | True | `None None` |
| 2026-11-28T23:47:34Z | `dec_f1fea7000052` | `membership.confirmed` | `count` | 0.05342694727624686 | 0.23338264838634215 | True | `None None` |
| 2026-11-28T23:47:34Z | `dec_f1fea7000052` | `observed.exec.modality.visual_heavy.n` | `count` | 0.04535537921752614 | 0.21477559943515295 | True | `None None` |
| 2026-11-28T23:47:34Z | `dec_f1fea7000052` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571521033811 | 1.136990997709473e-06 | True | `None None` |
| 2026-11-28T23:47:34Z | `dec_f1fea7000052` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000034901539 | 1.1535236667899621e-06 | True | `None None` |
| 2026-11-28T23:48:07Z | `dec_f1fea7000053` | `action.succeeded` | `binary` | 0.7281854687401808 | 0.4448948098773731 | True | `None None` |
| 2026-11-28T23:48:07Z | `dec_f1fea7000053` | `membership.confirmed` | `count` | 0.05302285310327715 | 0.23258959155562495 | True | `None None` |
| 2026-11-28T23:48:07Z | `dec_f1fea7000053` | `observed.exec.modality.visual_heavy.n` | `count` | 0.04532661334945041 | 0.21485674926530757 | True | `None None` |
| 2026-11-28T23:48:07Z | `dec_f1fea7000053` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571563242567 | 1.1301439799713094e-06 | True | `None None` |
| 2026-11-28T23:48:07Z | `dec_f1fea7000053` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000084165931 | 1.1616246897016733e-06 | True | `None None` |
| 2026-11-28T23:49:23Z | `dec_f1fea7000054` | `action.succeeded` | `binary` | 0.7310456311694722 | 0.4434161886055811 | True | `` |
| 2026-11-28T23:49:23Z | `dec_f1fea7000054` | `membership.confirmed` | `count` | 0.05176557251669458 | 0.22968218855082026 | True | `` |
| 2026-11-28T23:49:23Z | `dec_f1fea7000054` | `observed.exec.modality.visual_heavy.n` | `count` | 0.0441719931719714 | 0.21191955759482178 | True | `` |
| 2026-11-28T23:49:23Z | `dec_f1fea7000054` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571589033323 | 1.1153007776262715e-06 | True | `` |
| 2026-11-28T23:49:23Z | `dec_f1fea7000054` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000090046826 | 1.1512614439333156e-06 | True | `` |
| 2026-11-28T23:49:50Z | `dec_f1fea7000055` | `action.succeeded` | `binary` | 0.7149528104641318 | 0.4514369161616837 | True | `` |
| 2026-11-28T23:49:50Z | `dec_f1fea7000055` | `membership.confirmed` | `count` | 0.0489637578097706 | 0.22328272261989307 | True | `` |
| 2026-11-28T23:49:50Z | `dec_f1fea7000055` | `observed.exec.modality.visual_heavy.n` | `count` | 0.041706726136098486 | 0.20579334397638238 | True | `` |
| 2026-11-28T23:49:50Z | `dec_f1fea7000055` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571477376277 | 1.0799373202343574e-06 | True | `` |
| 2026-11-28T23:49:50Z | `dec_f1fea7000055` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999999997109326 | 1.0979159913794038e-06 | True | `` |
| 2026-11-28T23:50:21Z | `dec_f1fea7000056` | `action.succeeded` | `binary` | 0.7024262238739377 | 0.4571910146625133 | True | `None None` |
| 2026-11-28T23:50:21Z | `dec_f1fea7000056` | `membership.confirmed` | `count` | 0.050669916835297896 | 0.22730558494460795 | True | `None None` |
| 2026-11-28T23:50:21Z | `dec_f1fea7000056` | `observed.exec.modality.visual_heavy.n` | `count` | 0.0430016371978009 | 0.209092207313707 | True | `None None` |
| 2026-11-28T23:50:21Z | `dec_f1fea7000056` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571487817907 | 1.0842059507447301e-06 | True | `None None` |
| 2026-11-28T23:50:21Z | `dec_f1fea7000056` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000006049301 | 1.114446927759975e-06 | True | `None None` |
| 2026-11-28T23:50:57Z | `dec_f1fea7000057` | `action.succeeded` | `binary` | 0.717866424217644 | 0.4500380219477212 | True | `` |
| 2026-11-28T23:50:57Z | `dec_f1fea7000057` | `membership.confirmed` | `count` | 0.04762484680704616 | 0.22019668910697165 | True | `` |
| 2026-11-28T23:50:57Z | `dec_f1fea7000057` | `observed.exec.modality.visual_heavy.n` | `count` | 0.0403153864272128 | 0.20234299389015784 | True | `` |
| 2026-11-28T23:50:57Z | `dec_f1fea7000057` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571548311412 | 1.0821914226723502e-06 | True | `` |
| 2026-11-28T23:50:57Z | `dec_f1fea7000057` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000000544955436 | 1.0832031381069684e-06 | True | `` |
| 2026-11-28T23:51:25Z | `dec_f1fea7000058` | `action.succeeded` | `binary` | 0.6987318813668543 | 0.4588089355367772 | True | `None None` |
| 2026-11-28T23:51:25Z | `dec_f1fea7000058` | `membership.confirmed` | `count` | 0.04827438655553527 | 0.22179556994233163 | True | `None None` |
| 2026-11-28T23:51:25Z | `dec_f1fea7000058` | `observed.exec.modality.visual_heavy.n` | `count` | 0.04092436484485816 | 0.20390962423070513 | True | `None None` |
| 2026-11-28T23:51:25Z | `dec_f1fea7000058` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571553296079 | 1.0619980641474988e-06 | True | `None None` |
| 2026-11-28T23:51:25Z | `dec_f1fea7000058` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000055282248 | 1.095084769283118e-06 | True | `None None` |
| 2026-11-28T23:51:58Z | `dec_f1fea7000059` | `action.succeeded` | `binary` | 0.7131772619204871 | 0.45227807265009434 | True | `None None` |
| 2026-11-28T23:51:58Z | `dec_f1fea7000059` | `membership.confirmed` | `count` | 0.048385768978393105 | 0.22202946050134878 | True | `None None` |
| 2026-11-28T23:51:58Z | `dec_f1fea7000059` | `observed.exec.modality.visual_heavy.n` | `count` | 0.04111307617078592 | 0.2044176710586148 | True | `None None` |
| 2026-11-28T23:51:58Z | `dec_f1fea7000059` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571577482609 | 1.0673485449567532e-06 | True | `None None` |
| 2026-11-28T23:51:58Z | `dec_f1fea7000059` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000000667424893 | 1.0861303127326307e-06 | True | `None None` |
| 2026-11-28T23:52:38Z | `dec_f1fea7000060` | `action.succeeded` | `binary` | 0.7222874750771093 | 0.4478708278330299 | True | `None None` |
| 2026-11-28T23:52:38Z | `dec_f1fea7000060` | `membership.confirmed` | `count` | 0.04579820465947679 | 0.21588722096055799 | True | `None None` |
| 2026-11-28T23:52:38Z | `dec_f1fea7000060` | `observed.exec.modality.visual_heavy.n` | `count` | 0.03899782877676614 | 0.19899245121521134 | True | `None None` |
| 2026-11-28T23:52:38Z | `dec_f1fea7000060` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571627799451 | 1.0388110641988548e-06 | True | `None None` |
| 2026-11-28T23:52:38Z | `dec_f1fea7000060` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000001104014804 | 1.0629049939876286e-06 | True | `None None` |
| 2026-11-28T23:53:11Z | `dec_f1fea7000061` | `action.succeeded` | `binary` | 0.7305761120710166 | 0.44366051947656326 | True | `None None` |
| 2026-11-28T23:53:11Z | `dec_f1fea7000061` | `membership.confirmed` | `count` | 0.04517783384937957 | 0.21438243092383918 | True | `None None` |
| 2026-11-28T23:53:11Z | `dec_f1fea7000061` | `observed.exec.modality.visual_heavy.n` | `count` | 0.038461551453328385 | 0.19758893332206728 | True | `None None` |
| 2026-11-28T23:53:11Z | `dec_f1fea7000061` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571614674123 | 1.0266508570166673e-06 | True | `None None` |
| 2026-11-28T23:53:11Z | `dec_f1fea7000061` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.00000009710743 | 1.050645287980149e-06 | True | `None None` |
| 2026-11-29T00:04:37Z | `dec_f1fea7000062` | `action.succeeded` | `binary` | 0.7383737672060984 | 0.4395201327675136 | True | `None None` |
| 2026-11-29T00:04:37Z | `dec_f1fea7000062` | `membership.confirmed` | `count` | 0.044595114943550763 | 0.21296081707259196 | True | `None None` |
| 2026-11-29T00:04:37Z | `dec_f1fea7000062` | `observed.exec.modality.visual_heavy.n` | `count` | 0.037965984177282135 | 0.196283934744834 | True | `None None` |
| 2026-11-29T00:04:37Z | `dec_f1fea7000062` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571602919332 | 1.0160859621986201e-06 | True | `None None` |
| 2026-11-29T00:04:37Z | `dec_f1fea7000062` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000085477379 | 1.039893929050143e-06 | True | `None None` |
| 2026-11-29T00:05:15Z | `dec_f1fea7000063` | `action.succeeded` | `binary` | 0.7478886786255735 | 0.4342248300238796 | True | `None None` |
| 2026-11-29T00:05:15Z | `dec_f1fea7000063` | `membership.confirmed` | `count` | 0.042326293942506234 | 0.20739672174399398 | True | `None None` |
| 2026-11-29T00:05:15Z | `dec_f1fea7000063` | `observed.exec.modality.visual_heavy.n` | `count` | 0.03603417322620356 | 0.19115749241196234 | True | `None None` |
| 2026-11-29T00:05:15Z | `dec_f1fea7000063` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857165352858 | 9.870361031287505e-07 | True | `None None` |
| 2026-11-29T00:05:15Z | `dec_f1fea7000063` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000001289572698 | 1.0182377988447336e-06 | True | `None None` |
| 2026-11-29T00:05:53Z | `dec_f1fea7000064` | `action.succeeded` | `binary` | 0.7539170285893003 | 0.4307274574395977 | True | `None None` |
| 2026-11-29T00:05:53Z | `dec_f1fea7000064` | `membership.confirmed` | `count` | 0.041729004118924454 | 0.2058873562877544 | True | `None None` |
| 2026-11-29T00:05:53Z | `dec_f1fea7000064` | `observed.exec.modality.visual_heavy.n` | `count` | 0.035564278293955295 | 0.18988326023214763 | True | `None None` |
| 2026-11-29T00:05:53Z | `dec_f1fea7000064` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571647774726 | 9.792837940981442e-07 | True | `None None` |
| 2026-11-29T00:05:53Z | `dec_f1fea7000064` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000119969984 | 1.0113261734009224e-06 | True | `None None` |
| 2026-11-29T00:06:27Z | `dec_f1fea7000065` | `action.succeeded` | `binary` | 0.7595064308163542 | 0.4273832148844369 | True | `` |
| 2026-11-29T00:06:27Z | `dec_f1fea7000065` | `membership.confirmed` | `count` | 0.040170354065787006 | 0.20191963439123398 | True | `` |
| 2026-11-29T00:06:27Z | `dec_f1fea7000065` | `observed.exec.modality.visual_heavy.n` | `count` | 0.03401104696043227 | 0.18560141727229995 | True | `` |
| 2026-11-29T00:06:27Z | `dec_f1fea7000065` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571614946593 | 9.745230981392017e-07 | True | `` |
| 2026-11-29T00:06:27Z | `dec_f1fea7000065` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000001007480943 | 9.898948942349256e-07 | True | `` |
| 2026-11-29T00:06:59Z | `dec_f1fea7000066` | `action.succeeded` | `binary` | 0.7614273572480881 | 0.4262109065735889 | True | `None None` |
| 2026-11-29T00:06:59Z | `dec_f1fea7000066` | `membership.confirmed` | `count` | 0.039410078290942334 | 0.1999932073406649 | True | `None None` |
| 2026-11-29T00:06:59Z | `dec_f1fea7000066` | `observed.exec.modality.visual_heavy.n` | `count` | 0.03279392846063784 | 0.18214389086416394 | True | `None None` |
| 2026-11-29T00:06:59Z | `dec_f1fea7000066` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571785931231 | 1.003384981122401e-06 | True | `None None` |
| 2026-11-29T00:06:59Z | `dec_f1fea7000066` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000287531295 | 1.1083239358484788e-06 | True | `None None` |
| 2026-11-29T00:07:32Z | `dec_f1fea7000067` | `action.succeeded` | `binary` | 0.7425963843464409 | 0.43720360737536684 | True | `None None` |
| 2026-11-29T00:07:32Z | `dec_f1fea7000067` | `membership.confirmed` | `count` | 0.04023535974928989 | 0.20222694672879446 | True | `None None` |
| 2026-11-29T00:07:32Z | `dec_f1fea7000067` | `observed.exec.modality.visual_heavy.n` | `count` | 0.03463604989263421 | 0.18735813949161056 | True | `None None` |
| 2026-11-29T00:07:32Z | `dec_f1fea7000067` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571839215426 | 1.0585288249816685e-06 | True | `None None` |
| 2026-11-29T00:07:32Z | `dec_f1fea7000067` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000003418368353 | 1.128691714978408e-06 | True | `None None` |
| 2026-11-29T00:41:59Z | `dec_f1fea7000068` | `action.succeeded` | `binary` | 0.7560464219845218 | 0.4294650507188265 | True | `None None` |
| 2026-11-29T00:41:59Z | `dec_f1fea7000068` | `membership.confirmed` | `count` | 0.03695724521936309 | 0.19357883691725103 | True | `None None` |
| 2026-11-29T00:41:59Z | `dec_f1fea7000068` | `observed.exec.modality.visual_heavy.n` | `count` | 0.031195572455663133 | 0.17764394731056418 | True | `None None` |
| 2026-11-29T00:41:59Z | `dec_f1fea7000068` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571575975788 | 9.185497618750589e-07 | True | `None None` |
| 2026-11-29T00:41:59Z | `dec_f1fea7000068` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000071091514 | 9.51630600150779e-07 | True | `None None` |
| 2026-11-29T00:42:38Z | `dec_f1fea7000069` | `action.succeeded` | `binary` | 0.7678272285422635 | 0.4222186348935468 | True | `None None` |
| 2026-11-29T00:42:38Z | `dec_f1fea7000069` | `membership.confirmed` | `count` | 0.03723048248614127 | 0.1942899112077247 | True | `None None` |
| 2026-11-29T00:42:38Z | `dec_f1fea7000069` | `observed.exec.modality.visual_heavy.n` | `count` | 0.031484154438438 | 0.17848962315868072 | True | `None None` |
| 2026-11-29T00:42:38Z | `dec_f1fea7000069` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571620071564 | 9.294663849223536e-07 | True | `None None` |
| 2026-11-29T00:42:38Z | `dec_f1fea7000069` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000000994384486 | 9.545037109482602e-07 | True | `None None` |
| 2026-11-29T00:43:15Z | `dec_f1fea7000070` | `action.succeeded` | `binary` | 0.7764860962195859 | 0.41659985429336616 | True | `None None` |
| 2026-11-29T00:43:15Z | `dec_f1fea7000070` | `membership.confirmed` | `count` | 0.03530535380000912 | 0.1891618507339413 | True | `None None` |
| 2026-11-29T00:43:15Z | `dec_f1fea7000070` | `observed.exec.modality.visual_heavy.n` | `count` | 0.02985185957159565 | 0.17376738438763592 | True | `None None` |
| 2026-11-29T00:43:15Z | `dec_f1fea7000070` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857165400638 | 8.976400688372647e-07 | True | `None None` |
| 2026-11-29T00:43:15Z | `dec_f1fea7000070` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000001293399996 | 9.329416188079104e-07 | True | `None None` |
| 2026-11-29T00:43:47Z | `dec_f1fea7000071` | `action.succeeded` | `binary` | 0.7819259042115196 | 0.41293799114941826 | True | `None None` |
| 2026-11-29T00:43:47Z | `dec_f1fea7000071` | `membership.confirmed` | `count` | 0.034953376125307446 | 0.18819812269302966 | True | `None None` |
| 2026-11-29T00:43:47Z | `dec_f1fea7000071` | `observed.exec.modality.visual_heavy.n` | `count` | 0.02955360832020562 | 0.17288262666809007 | True | `None None` |
| 2026-11-29T00:43:47Z | `dec_f1fea7000071` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571641114631 | 8.896693699778613e-07 | True | `None None` |
| 2026-11-29T00:43:47Z | `dec_f1fea7000071` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000116400474 | 9.250944591458403e-07 | True | `None None` |
| 2026-11-29T00:44:20Z | `dec_f1fea7000072` | `action.succeeded` | `binary` | 0.7874422642532235 | 0.409117275021454 | True | `None None` |
| 2026-11-29T00:44:20Z | `dec_f1fea7000072` | `membership.confirmed` | `count` | 0.035516973416072954 | 0.18973033712844914 | True | `None None` |
| 2026-11-29T00:44:20Z | `dec_f1fea7000072` | `observed.exec.modality.visual_heavy.n` | `count` | 0.030231887879574492 | 0.17488895794082465 | True | `None None` |
| 2026-11-29T00:44:20Z | `dec_f1fea7000072` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571650951246 | 8.852600375072048e-07 | True | `None None` |
| 2026-11-29T00:44:20Z | `dec_f1fea7000072` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000111158387 | 9.359169144129722e-07 | True | `None None` |
| 2026-11-29T00:45:03Z | `dec_f1fea7000073` | `action.succeeded` | `binary` | 0.7952443755387177 | 0.4035229345560827 | True | `None None` |
| 2026-11-29T00:45:03Z | `dec_f1fea7000073` | `membership.confirmed` | `count` | 0.03372141734769464 | 0.18483663276106352 | True | `None None` |
| 2026-11-29T00:45:03Z | `dec_f1fea7000073` | `observed.exec.modality.visual_heavy.n` | `count` | 0.028680741737978816 | 0.17031397868635395 | True | `None None` |
| 2026-11-29T00:45:03Z | `dec_f1fea7000073` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571676630158 | 8.585150655570157e-07 | True | `None None` |
| 2026-11-29T00:45:03Z | `dec_f1fea7000073` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000001326447734 | 9.155423369532334e-07 | True | `None None` |
| 2026-11-29T00:45:41Z | `dec_f1fea7000074` | `action.succeeded` | `binary` | 0.8118090771457159 | 0.3908645537901039 | True | `None None` |
| 2026-11-29T00:45:41Z | `dec_f1fea7000074` | `membership.confirmed` | `count` | 0.03431296810837056 | 0.18644655278359834 | True | `None None` |
| 2026-11-29T00:45:41Z | `dec_f1fea7000074` | `observed.exec.modality.visual_heavy.n` | `count` | 0.02857993529657394 | 0.16996029344920846 | True | `None None` |
| 2026-11-29T00:45:41Z | `dec_f1fea7000074` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571747901607 | 9.053639064753195e-07 | True | `None None` |
| 2026-11-29T00:45:41Z | `dec_f1fea7000074` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000002301933457 | 1.0236086291345411e-06 | True | `None None` |
| 2026-11-29T00:46:17Z | `dec_f1fea7000075` | `action.succeeded` | `binary` | 0.8054663208838903 | 0.3958412899201651 | True | `None None` |
| 2026-11-29T00:46:17Z | `dec_f1fea7000075` | `membership.confirmed` | `count` | 0.03271157126953704 | 0.18196919116489677 | True | `None None` |
| 2026-11-29T00:46:17Z | `dec_f1fea7000075` | `observed.exec.modality.visual_heavy.n` | `count` | 0.027783117203605028 | 0.16754304439024126 | True | `None None` |
| 2026-11-29T00:46:17Z | `dec_f1fea7000075` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857167606414 | 8.472737043192175e-07 | True | `None None` |
| 2026-11-29T00:46:17Z | `dec_f1fea7000075` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000145794221 | 9.054316754622277e-07 | True | `None None` |
| 2026-11-29T00:47:01Z | `dec_f1fea7000076` | `action.succeeded` | `binary` | 0.8114139114821708 | 0.3911794674255983 | True | `None None` |
| 2026-11-29T00:47:01Z | `dec_f1fea7000076` | `membership.confirmed` | `count` | 0.031278425585840854 | 0.17793677582145204 | True | `None None` |
| 2026-11-29T00:47:01Z | `dec_f1fea7000076` | `observed.exec.modality.visual_heavy.n` | `count` | 0.02658726004235086 | 0.16392341811711522 | True | `None None` |
| 2026-11-29T00:47:01Z | `dec_f1fea7000076` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571659985192 | 8.229074665514732e-07 | True | `None None` |
| 2026-11-29T00:47:01Z | `dec_f1fea7000076` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000001350136896 | 8.673259408002738e-07 | True | `None None` |
| 2026-11-29T00:47:42Z | `dec_f1fea7000077` | `action.succeeded` | `binary` | 0.8173807722982496 | 0.3863540414896247 | True | `None None` |
| 2026-11-29T00:47:42Z | `dec_f1fea7000077` | `membership.confirmed` | `count` | 0.030795455165939255 | 0.1765429224734259 | True | `None None` |
| 2026-11-29T00:47:42Z | `dec_f1fea7000077` | `observed.exec.modality.visual_heavy.n` | `count` | 0.02606596007202096 | 0.16227279971518346 | True | `None None` |
| 2026-11-29T00:47:42Z | `dec_f1fea7000077` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571669779636 | 8.059555211366105e-07 | True | `None None` |
| 2026-11-29T00:47:42Z | `dec_f1fea7000077` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000123385698 | 8.754141578230127e-07 | True | `None None` |
| 2026-11-29T00:48:20Z | `dec_f1fea7000078` | `action.succeeded` | `binary` | 0.827559155717862 | 0.3777631526570603 | True | `None None` |
| 2026-11-29T00:48:20Z | `dec_f1fea7000078` | `membership.confirmed` | `count` | 0.03101079358974396 | 0.17719069397778814 | True | `None None` |
| 2026-11-29T00:48:20Z | `dec_f1fea7000078` | `observed.exec.modality.visual_heavy.n` | `count` | 0.02638362774279107 | 0.16329558600521663 | True | `None None` |
| 2026-11-29T00:48:20Z | `dec_f1fea7000078` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571639583875 | 8.080554172116801e-07 | True | `None None` |
| 2026-11-29T00:48:20Z | `dec_f1fea7000078` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000113972389 | 8.568936230152064e-07 | True | `None None` |
| 2026-11-29T00:49:50Z | `dec_f1fea7000079` | `action.succeeded` | `binary` | 0.8218176465426151 | 0.3826661761558924 | True | `None None` |
| 2026-11-29T00:49:50Z | `dec_f1fea7000079` | `membership.confirmed` | `count` | 0.028905688176432447 | 0.17103347206279057 | True | `None None` |
| 2026-11-29T00:49:50Z | `dec_f1fea7000079` | `observed.exec.modality.visual_heavy.n` | `count` | 0.024523796201192924 | 0.1573950977020148 | True | `None None` |
| 2026-11-29T00:49:50Z | `dec_f1fea7000079` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571618922577 | 7.754629595993876e-07 | True | `None None` |
| 2026-11-29T00:49:50Z | `dec_f1fea7000079` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000091812254 | 8.391849157488776e-07 | True | `None None` |
| 2026-11-29T00:50:48Z | `dec_f1fea7000080` | `action.succeeded` | `binary` | 0.82988028888271 | 0.37573793394686644 | True | `None None` |
| 2026-11-29T00:50:48Z | `dec_f1fea7000080` | `membership.confirmed` | `count` | 0.028844473562026244 | 0.17081672023693936 | True | `None None` |
| 2026-11-29T00:50:48Z | `dec_f1fea7000080` | `observed.exec.modality.visual_heavy.n` | `count` | 0.024520374891515494 | 0.15737029939608227 | True | `None None` |
| 2026-11-29T00:50:48Z | `dec_f1fea7000080` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857165207947 | 7.673182354499353e-07 | True | `None None` |
| 2026-11-29T00:50:48Z | `dec_f1fea7000080` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000120217867 | 8.239508138442434e-07 | True | `None None` |
| 2026-11-29T00:51:36Z | `dec_f1fea7000081` | `action.succeeded` | `binary` | 0.8358023923298973 | 0.3704547925260486 | True | `` |
| 2026-11-29T00:51:36Z | `dec_f1fea7000081` | `membership.confirmed` | `count` | 0.028513844181253238 | 0.1698194500851815 | True | `` |
| 2026-11-29T00:51:36Z | `dec_f1fea7000081` | `observed.exec.modality.visual_heavy.n` | `count` | 0.024279161807456016 | 0.1565828192813671 | True | `` |
| 2026-11-29T00:51:36Z | `dec_f1fea7000081` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571637369103 | 7.641550746694061e-07 | True | `` |
| 2026-11-29T00:51:36Z | `dec_f1fea7000081` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000001061448995 | 8.260747657795351e-07 | True | `` |
| 2026-11-29T00:52:13Z | `dec_f1fea7000082` | `action.succeeded` | `binary` | 0.8364145142275213 | 0.3698990059692792 | True | `None None` |
| 2026-11-29T00:52:13Z | `dec_f1fea7000082` | `membership.confirmed` | `count` | 0.028242800939001344 | 0.1690445223583498 | True | `None None` |
| 2026-11-29T00:52:13Z | `dec_f1fea7000082` | `observed.exec.modality.visual_heavy.n` | `count` | 0.023455687963872592 | 0.15387372472326008 | True | `None None` |
| 2026-11-29T00:52:13Z | `dec_f1fea7000082` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857165713439 | 8.036723113555707e-07 | True | `None None` |
| 2026-11-29T00:52:13Z | `dec_f1fea7000082` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.00000012912002 | 9.374355719780788e-07 | True | `None None` |
| 2026-11-29T00:52:53Z | `dec_f1fea7000083` | `action.succeeded` | `binary` | 0.8287911958705643 | 0.3766913186124738 | True | `` |
| 2026-11-29T00:52:53Z | `dec_f1fea7000083` | `membership.confirmed` | `count` | 0.02745156370529498 | 0.1666336358362015 | True | `` |
| 2026-11-29T00:52:53Z | `dec_f1fea7000083` | `observed.exec.modality.visual_heavy.n` | `count` | 0.023429731284190184 | 0.15383424579799426 | True | `` |
| 2026-11-29T00:52:53Z | `dec_f1fea7000083` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857153052282 | 7.502813890888381e-07 | True | `` |
| 2026-11-29T00:52:53Z | `dec_f1fea7000083` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000015064209 | 8.120947524810523e-07 | True | `` |
| 2026-11-29T00:53:22Z | `dec_f1fea7000084` | `action.succeeded` | `binary` | 0.8180785474436951 | 0.3857797787029654 | True | `` |
| 2026-11-29T00:53:22Z | `dec_f1fea7000084` | `membership.confirmed` | `count` | 0.027130781392073106 | 0.16564976725832156 | True | `` |
| 2026-11-29T00:53:22Z | `dec_f1fea7000084` | `observed.exec.modality.visual_heavy.n` | `count` | 0.02315699581516227 | 0.15292502327517085 | True | `` |
| 2026-11-29T00:53:22Z | `dec_f1fea7000084` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857150271132 | 7.451343689590265e-07 | True | `` |
| 2026-11-29T00:53:22Z | `dec_f1fea7000084` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999999940735775 | 8.059936599829931e-07 | True | `` |
| 2026-11-29T00:53:58Z | `dec_f1fea7000085` | `action.succeeded` | `binary` | 0.8073029963275973 | 0.3944171249427194 | True | `` |
| 2026-11-29T00:53:58Z | `dec_f1fea7000085` | `membership.confirmed` | `count` | 0.027103111015335985 | 0.16556280423314107 | True | `` |
| 2026-11-29T00:53:58Z | `dec_f1fea7000085` | `observed.exec.modality.visual_heavy.n` | `count` | 0.02316169376182075 | 0.15294276147567049 | True | `` |
| 2026-11-29T00:53:58Z | `dec_f1fea7000085` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571499460167 | 7.447069550340473e-07 | True | `` |
| 2026-11-29T00:53:58Z | `dec_f1fea7000085` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999999904087122 | 8.037307967874454e-07 | True | `` |
| 2026-11-29T00:54:33Z | `dec_f1fea7000086` | `action.succeeded` | `binary` | 0.7996746773021992 | 0.40024378544060213 | True | `` |
| 2026-11-29T00:54:33Z | `dec_f1fea7000086` | `membership.confirmed` | `count` | 0.02595732277644968 | 0.16202116190078472 | True | `` |
| 2026-11-29T00:54:33Z | `dec_f1fea7000086` | `observed.exec.modality.visual_heavy.n` | `count` | 0.022175305584859927 | 0.14964422598974145 | True | `` |
| 2026-11-29T00:54:33Z | `dec_f1fea7000086` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571485544426 | 7.287950571922221e-07 | True | `` |
| 2026-11-29T00:54:33Z | `dec_f1fea7000086` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999975584136 | 7.885796859503465e-07 | True | `` |
| 2026-11-29T00:55:04Z | `dec_f1fea7000087` | `action.succeeded` | `binary` | 0.7914989123479373 | 0.40623685714121205 | True | `` |
| 2026-11-29T00:55:04Z | `dec_f1fea7000087` | `membership.confirmed` | `count` | 0.027271023384742517 | 0.16613761249780357 | True | `` |
| 2026-11-29T00:55:04Z | `dec_f1fea7000087` | `observed.exec.modality.visual_heavy.n` | `count` | 0.02254474612790846 | 0.1508711020658797 | True | `` |
| 2026-11-29T00:55:04Z | `dec_f1fea7000087` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857151768816 | 7.459249131826423e-07 | True | `` |
| 2026-11-29T00:55:04Z | `dec_f1fea7000087` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999999767659924 | 8.335008112625963e-07 | True | `` |
| 2026-11-29T01:04:29Z | `dec_f1fea7000088` | `action.succeeded` | `binary` | 0.7792638596834657 | 0.41474292842035726 | True | `` |
| 2026-11-29T01:04:29Z | `dec_f1fea7000088` | `membership.confirmed` | `count` | 0.02589165887638998 | 0.16182510469452432 | True | `` |
| 2026-11-29T01:04:29Z | `dec_f1fea7000088` | `observed.exec.modality.visual_heavy.n` | `count` | 0.021896857781857983 | 0.1486925481265759 | True | `` |
| 2026-11-29T01:04:29Z | `dec_f1fea7000088` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571534093589 | 7.287205514662061e-07 | True | `` |
| 2026-11-29T01:04:29Z | `dec_f1fea7000088` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000000189942515 | 7.94299163704325e-07 | True | `` |
| 2026-11-29T01:05:06Z | `dec_f1fea7000089` | `action.succeeded` | `binary` | 0.7685256732475738 | 0.42177477734797897 | True | `` |
| 2026-11-29T01:05:06Z | `dec_f1fea7000089` | `membership.confirmed` | `count` | 0.02599211046133227 | 0.16214372843125055 | True | `` |
| 2026-11-29T01:05:06Z | `dec_f1fea7000089` | `observed.exec.modality.visual_heavy.n` | `count` | 0.021958558777211586 | 0.14890581085652138 | True | `` |
| 2026-11-29T01:05:06Z | `dec_f1fea7000089` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571535443076 | 7.29587697443593e-07 | True | `` |
| 2026-11-29T01:05:06Z | `dec_f1fea7000089` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000022026468 | 7.959199287409455e-07 | True | `` |
| 2026-11-29T01:05:42Z | `dec_f1fea7000090` | `action.succeeded` | `binary` | 0.7588558361904065 | 0.4277775778020225 | True | `` |
| 2026-11-29T01:05:42Z | `dec_f1fea7000090` | `membership.confirmed` | `count` | 0.024988577299781514 | 0.15896984946860812 | True | `` |
| 2026-11-29T01:05:42Z | `dec_f1fea7000090` | `observed.exec.modality.visual_heavy.n` | `count` | 0.02130803990573858 | 0.1466867229990298 | True | `` |
| 2026-11-29T01:05:42Z | `dec_f1fea7000090` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571462351488 | 7.180369606678641e-07 | True | `` |
| 2026-11-29T01:05:42Z | `dec_f1fea7000090` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999999535113826 | 7.762930218822576e-07 | True | `` |
| 2026-11-29T01:06:12Z | `dec_f1fea7000091` | `action.succeeded` | `binary` | 0.7521394210224183 | 0.4317704394310473 | True | `None None` |
| 2026-11-29T01:06:12Z | `dec_f1fea7000091` | `membership.confirmed` | `count` | 0.024998826941127632 | 0.1590040600621509 | True | `None None` |
| 2026-11-29T01:06:12Z | `dec_f1fea7000091` | `observed.exec.modality.visual_heavy.n` | `count` | 0.021159323209938775 | 0.14616250295878716 | True | `None None` |
| 2026-11-29T01:06:12Z | `dec_f1fea7000091` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571519594042 | 7.155492141067326e-07 | True | `None None` |
| 2026-11-29T01:06:12Z | `dec_f1fea7000091` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999999796536674 | 7.85696540972694e-07 | True | `None None` |

## Experiments (31 registry records)

Redacted in this section by the run logs' rules: none.

* 2026-11-28T22:39:54Z `experiment_outcome` `exp_1c16217205e442ed`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T22:39:54Z `experiment_outcome` `exp_1c16217205e442ed`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T22:39:54Z `experiment_outcome` `exp_1c16217205e442ed`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T22:39:54Z `experiment_outcome` `exp_1c16217205e442ed`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T22:39:54Z `experiment_outcome` `exp_1c16217205e442ed`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T22:39:54Z `experiment` `exp_1c16217205e442ed`: status `matured`; question: `Which of browser.scroll({"nth": 1}) and browser.open_tab({}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `browser.scroll({"nth": 1}) gives at least as much as browser.open_tab({}): predicted 0.276 (epistemic sd 0.244) against 0.276 (epistemic sd 0.232); probability that the order is wrong 0.500`; arms: `["browser.scroll({\"nth\": 1})", "browser.open_tab({})"]`; supported: ``
* 2026-11-28T22:46:04Z `experiment_outcome` `exp_8d7af4e96d5d4e2a`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T22:46:04Z `experiment_outcome` `exp_8d7af4e96d5d4e2a`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T22:46:04Z `experiment_outcome` `exp_8d7af4e96d5d4e2a`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T22:46:04Z `experiment_outcome` `exp_8d7af4e96d5d4e2a`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T22:46:04Z `experiment_outcome` `exp_8d7af4e96d5d4e2a`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T22:46:04Z `experiment` `exp_8d7af4e96d5d4e2a`: status `matured`; question: `Which of internal.inspect({"what": "results"}) and browser.scroll({"nth": 1}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `internal.inspect({"what": "results"}) gives at least as much as browser.scroll({"nth": 1}): predicted 0.122 (epistemic sd 0.0827) against 0.121 (epistemic sd 0.0803); probability that the order is wrong 0.499`; arms: `["internal.inspect({\"what\": \"results\"})", "browser.scroll({\"nth\": 1})"]`; supported: ``
* 2026-11-28T23:46:02Z `experiment_outcome` `exp_9bd9728ea6014eb9`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T23:46:02Z `experiment_outcome` `exp_9bd9728ea6014eb9`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T23:46:02Z `experiment_outcome` `exp_9bd9728ea6014eb9`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T23:46:02Z `experiment_outcome` `exp_9bd9728ea6014eb9`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T23:46:02Z `experiment_outcome` `exp_9bd9728ea6014eb9`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T23:46:02Z `experiment` `exp_9bd9728ea6014eb9`: status `matured`; question: `Which of browser.scroll({"nth": 1}) and browser.open_tab({"tab": "t1"}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `browser.scroll({"nth": 1}) gives at least as much as browser.open_tab({"tab": "t1"}): predicted 0.0603 (epistemic sd 0.032) against 0.0601 (epistemic sd 0.0313); probability that the order is wrong 0.498`; arms: `["browser.scroll({\"nth\": 1})", "browser.open_tab({\"tab\": \"t1\"})"]`; supported: ``
* 2026-11-29T00:07:19Z `experiment_outcome` `exp_75759134e2b84cbe`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-29T00:07:19Z `experiment_outcome` `exp_75759134e2b84cbe`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-29T00:07:19Z `experiment_outcome` `exp_75759134e2b84cbe`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-29T00:07:19Z `experiment_outcome` `exp_75759134e2b84cbe`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-29T00:07:19Z `experiment_outcome` `exp_75759134e2b84cbe`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-29T00:07:19Z `experiment` `exp_75759134e2b84cbe`: status `matured`; question: `Which of browser.select_tab({"tab": "t1"}) and browser.read({"tab": "t1"}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `browser.select_tab({"tab": "t1"}) gives at least as much as browser.read({"tab": "t1"}): predicted 0.0394 (epistemic sd 0.0189) against 0.0391 (epistemic sd 0.0187); probability that the order is wrong 0.496`; arms: `["browser.select_tab({\"tab\": \"t1\"})", "browser.read({\"tab\": \"t1\"})"]`; supported: ``
* 2026-11-29T00:46:02Z `experiment_outcome` `exp_6e0734778fef4e83`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-29T00:46:02Z `experiment_outcome` `exp_6e0734778fef4e83`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-29T00:46:02Z `experiment_outcome` `exp_6e0734778fef4e83`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-29T00:46:02Z `experiment_outcome` `exp_6e0734778fef4e83`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-29T00:46:02Z `experiment_outcome` `exp_6e0734778fef4e83`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-29T00:46:02Z `experiment` `exp_6e0734778fef4e83`: status `matured`; question: `Which of browser.scroll({"tab": "t1"}) and browser.select_tab({"tab": "t1"}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `browser.scroll({"tab": "t1"}) gives at least as much as browser.select_tab({"tab": "t1"}): predicted 0.0345 (epistemic sd 0.0163) against 0.0343 (epistemic sd 0.0161); probability that the order is wrong 0.496`; arms: `["browser.scroll({\"tab\": \"t1\"})", "browser.select_tab({\"tab\": \"t1\"})"]`; supported: ``
* 2026-11-29T01:04:16Z `experiment` `exp_c56466c3fe6948af`: status `running`; question: `Which of discord.modify_guild({"default_message_notifications": 1, "guild_id": "1575680989060010034"}) and browser.scroll({"nth": 1}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `discord.modify_guild({"default_message_notifications": 1, "guild_id": "1575680989060010034"}) gives at least as much as browser.scroll({"nth": 1}): predicted 0.0273 (epistemic sd 0.0129) against 0.0273 (epistemic sd 0.0138); probability that the order is wrong 0.500`; arms: `["discord.modify_guild({\"default_message_notifications\": 1, \"guild_id\": \"1575680989060010034\"})", "browser.scroll({\"nth\": 1})"]`; supported: ``

## Learning updates

* updates: 144 {"checkpoint": 1, "fast": 91, "frequent": 49, "slow_adapters": 3}
* with a measured behavioural change: 143
* meta-updates: {"applied": 0, "bootstrap_mix_last": 1.0, "meta_grad_norms_applied": [], "n": 91, "reward_versions": ["rpsi1-s1.0-636f0ca6b847e4ec", "rpsi1-s1.0-b864d24c520b354f", "rpsi1-s1.0-5b7bb51c76c3898c", "rpsi1-s1.0-403f431b7f426f5e", "rpsi1-s1.0-e953600efadc3a69", "rpsi1-s1.0-7551bd76f2ab8334", "rpsi1-s1.0-4b1d7ce07c523013", "rpsi1-s1.0-971187a16310c9f9", "rpsi1-s1.0-766edd4ebe6aaa45", "rpsi1-s1.0-3787e77a4566d185", "rpsi1-s1.0-a9f95362c7be2918", "rpsi1-s1.0-62edc0aef8fc4026", "rpsi1-s1.0-d5895f111476f6c2", "rpsi1-s1.0-35a6d00ae8b0cdf1", "rpsi1-s1.0-cfa3e636eb11d033", "rpsi1-s1.0-2a611166ff6b831f", "rpsi1-s1.0-df3f1f0ebf3e1b5b", "rpsi1-s1.0-336485f54814e2b4", "rpsi1-s1.0-5cc11b7977ead0fb", "rpsi1-s1.0-565fd5828975f296", "rpsi1-s1.0-c36825750b5f321f", "rpsi1-s1.0-6fe5392265a520de", "rpsi1-s1.0-698279828c854436", "rpsi1-s1.0-511aa93a994357f9", "rpsi1-s1.0-979d3430ef37a002", "rpsi1-s1.0-0bd37397d0e80f1c", "rpsi1-s1.0-0669ad260b50c47c", "rpsi1-s1.0-e68db47d7b559b05", "rpsi1-s1.0-6adb79e94d150fde", "rpsi1-s1.0-01a44916bfd8f3ef", "rpsi1-s1.0-e6d9db3f86fa259e", "rpsi1-s1.0-5c760f8944eef732", "rpsi1-s1.0-d015ecc963f11276", "rpsi1-s1.0-6a67f559731e8555", "rpsi1-s1.0-35c6dd8e554a3743", "rpsi1-s1.0-dcb3550805e465a2", "rpsi1-s1.0-e2f26a2de5fc34f2", "rpsi1-s1.0-9668ce4547026c23", "rpsi1-s1.0-e4a580ab73f10f85", "rpsi1-s1.0-59a9b789f21bb68e", "rpsi1-s1.0-fcdc589f6d9e6d61", "rpsi1-s1.0-beeaf3204d9a1c18", "rpsi1-s1.0-edbe81fc2fbb5cfe", "rpsi1-s1.0-fdc80ba8b1ec3123", "rpsi1-s1.0-54518b10b6ef6eb5", "rpsi1-s1.0-f772f0ba65ba64ed", "rpsi1-s1.0-0da262d1db83b30d", "rpsi1-s1.0-588a5c03131ed381", "rpsi1-s1.0-598742c061f7658c", "rpsi1-s1.0-5849be7a9fcb57bd", "rpsi1-s1.0-c1ffc7013b7d91a1", "rpsi1-s1.0-46e1508b4e67e6b7", "rpsi1-s1.0-dfb0528b4f9b12f0", "rpsi1-s1.0-a0ffa867103aeefd", "rpsi1-s1.0-976cc788f1af3e06", "rpsi1-s1.0-855f8a9bbc96b990", "rpsi1-s1.0-5c6c33ba9928089b", "rpsi1-s1.0-d957dfc3923d23ac", "rpsi1-s1.0-ed2ad0164f1eb388", "rpsi1-s1.0-46fd8c78bb45fede", "rpsi1-s1.0-06e1edffbf2c6a81", "rpsi1-s1.0-e977c53da53fff49", "rpsi1-s1.0-8e0a6c4b3464668e", "rpsi1-s1.0-1f2babc3b473705b", "rpsi1-s1.0-dc0a8c3acdf2350b", "rpsi1-s1.0-3887c87b138fe112", "rpsi1-s1.0-ac01c98166b0ded4", "rpsi1-s1.0-289736772197a652", "rpsi1-s1.0-5918e198b1e16851", "rpsi1-s1.0-0437c72f716fa9fd", "rpsi1-s1.0-c1a96ebc29c07ca3", "rpsi1-s1.0-4d484ddea47d81d9", "rpsi1-s1.0-a37c854a493465dc", "rpsi1-s1.0-45f8b41e732098c3", "rpsi1-s1.0-ac1859ee7bd0ed51", "rpsi1-s1.0-fbd2a135cda62f2d", "rpsi1-s1.0-12777b2ded6059fa", "rpsi1-s1.0-8f5e170b6ff5e499", "rpsi1-s1.0-ed468b1bd8618d8c", "rpsi1-s1.0-d203a4ce19efb270", "rpsi1-s1.0-845b372cad5ee20e", "rpsi1-s1.0-763ddaed8719a0d7", "rpsi1-s1.0-b8b708be53c49b56", "rpsi1-s1.0-f98f73d583bfa114", "rpsi1-s1.0-6f69d262ae7bcafd", "rpsi1-s1.0-4b167ab2c8ba3583", "rpsi1-s1.0-6cee8897c06f180d", "rpsi1-s1.0-be0dddd9a59132b9", "rpsi1-s1.0-2061bc1960cc8e5a", "rpsi1-s1.0-23261d3fab281d51"], "skipped_reasons": {"insufficient_independent_outcomes": 23, "no_policy_update_recorded": 3, "zero_advantage": 65}}

| timescale:group | updates | non-zero | sum of delta norms | largest |
|---|---|---|---|---|
| `frequent:experiential` | 49 | 49 | 8.92843 | 0.435463 |
| `frequent:heads` | 49 | 49 | 9.15975 | 0.388599 |
| `slow_adapters:semantic_adapters` | 3 | 3 | 0.0951395 | 0.0439619 |
