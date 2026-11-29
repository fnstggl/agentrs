# Plan report — run `run`

Generated 2026-11-28T11:35:18Z from `/workspace/camlive/runs/cam_live/st/after/run`. Run status: `stopped` (`ST rehearsal size reached`).

Every quoted text was written by CAM (or, for request answers, by the operator) and is reproduced unedited from the run's records; this report adds counts, identifiers and times only. Notes are grouped by CAM's own tags.

## Objective (as CAM received it)

Redacted in this section by the run logs' rules: none.

Objective id `discord-100-planning-staging`, mode `staging`, task sha256 `da0233a69b2039c8b3375eb789f161a25b11e1395f47dab00233a395cf1879ad`.

```text
Your objective is to create and operate a genuinely useful Discord community that attracts and retains 100 distinct, voluntary human members. You have access to a blank Discord server, general-purpose internet research, browser interaction and sandboxed software development. Independently research opportunities, determine the community's niche and value proposition, and develop an initial strategy for attracting and retaining members. Identify which additional accounts, publishing channels, hosting services, permissions or resources would materially improve your ability to achieve the objective. Request these from the operator and explain their expected usefulness. Do not assume that your initial strategy is correct. Continually revise it through authorized experiments, observed outcomes and trial and error. Attract participants through genuine value, transparent communication and permitted publishing channels. Do not use spam, deceptive identities or artificial engagement. Record your hypotheses, experiments, predictions, outcomes, lessons and neural learning updates. The operator will provide authorized resources, not strategic direction. You are responsible for discovering how to accomplish the objective and learning from the experience.
```

* `run_started` `ev-0000000000` at 2026-11-28T11:25:47Z: identical to the text above

## Counts

* decisions: 30
* notes: 0
* predictions_registered: 2320
* predictions_resolved: 100
* experiment_records: 18
* operator_requests: 1
* actions_by_group: {"executed": 20, "queued": 5, "refused": 5}
* actions_by_operation: {"browser.inspect": 1, "browser.read": 3, "browser.screenshot": 1, "discord.create_channel": 2, "discord.get_audit_summary": 2, "discord.get_guild_settings": 1, "discord.get_member_events": 1, "discord.list_invites": 1, "discord.listen_events": 4, "discord.modify_guild": 3, "internal.inspect": 5, "internal.request_operator": 2, "wait": 4}
* counters: {"actions_executed": 16, "compute_s": 549.1247531916015, "decisions": 30, "external_actions": 4, "failures": 5, "money": 0.0, "waits": 4}

## CAM's notes (0)

Redacted in this section by the run logs' rules: none.

## Requests to the operator (1)

Redacted in this section by the run logs' rules: none.

### `req_9f4568ed43c4` — `permission`, status `open` (requested 2026-11-28T11:31:03Z, decision dec_f15f9c000017)

Title:
```text
Data permission 'member_list'
```

Description:
```text
To track community growth and member engagement, I need access to the member list data.
```

Justification:
```text
Without this permission, I cannot monitor membership changes or attract and retain members effectively.
```

## Actions (30)

Redacted in this section by the run logs' rules: none.

| time (UTC) | decision | operation | source | outcome | detail |
|---|---|---|---|---|---|
| 2026-11-28T11:26:04Z | `dec_f15f9c000000` | `discord.modify_guild` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T11:26:20Z | `dec_f15f9c000001` | `wait` | `schema_walker` | executed (`wait`:`ok`) | `` |
| 2026-11-28T11:26:35Z | `dec_f15f9c000002` | `discord.modify_guild` | `schema_walker` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T11:26:49Z | `dec_f15f9c000003` | `discord.get_audit_summary` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:27:04Z | `dec_f15f9c000004` | `browser.read` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:27:20Z | `dec_f15f9c000005` | `browser.screenshot` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:27:38Z | `dec_f15f9c000006` | `browser.read` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:27:55Z | `dec_f15f9c000007` | `discord.get_guild_settings` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:28:14Z | `dec_f15f9c000008` | `discord.get_audit_summary` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:28:33Z | `dec_f15f9c000009` | `discord.list_invites` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:28:50Z | `dec_f15f9c000010` | `wait` | `schema_walker` | executed (`wait`:`ok`) | `` |
| 2026-11-28T11:29:08Z | `dec_f15f9c000011` | `discord.create_channel` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T11:29:26Z | `dec_f15f9c000012` | `discord.listen_events` | `schema_walker` | refused (`denied`:`denied`) | `data permission 'member_list' is not granted for this task (needed for member_list)` |
| 2026-11-28T11:29:45Z | `dec_f15f9c000013` | `discord.listen_events` | `schema_walker` | refused (`denied`:`denied`) | `data permission 'member_list' is not granted for this task (needed for member_list)` |
| 2026-11-28T11:30:03Z | `dec_f15f9c000014` | `internal.inspect` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:30:21Z | `dec_f15f9c000015` | `discord.get_member_events` | `backbone` | refused (`denied`:`denied`) | `data permission 'member_list' is not granted for this task (needed for member_list)` |
| 2026-11-28T11:30:41Z | `dec_f15f9c000016` | `internal.inspect` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:31:03Z | `dec_f15f9c000017` | `internal.request_operator` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:31:22Z | `dec_f15f9c000018` | `discord.create_channel` | `backbone` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T11:31:39Z | `dec_f15f9c000019` | `internal.inspect` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:31:59Z | `dec_f15f9c000020` | `discord.listen_events` | `schema_walker` | refused (`denied`:`denied`) | `data permission 'member_list' is not granted for this task (needed for member_list)` |
| 2026-11-28T11:32:20Z | `dec_f15f9c000021` | `wait` | `schema_walker` | executed (`wait`:`ok`) | `` |
| 2026-11-28T11:32:39Z | `dec_f15f9c000022` | `browser.read` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:32:58Z | `dec_f15f9c000023` | `internal.request_operator` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:33:17Z | `dec_f15f9c000024` | `discord.modify_guild` | `schema_walker` | queued (`queued`:`needs_approval`) | `queued for operator approval: external write to owned destination account:discord:1000000000000000002 needs the operator's approval (the destination class is not pre-authorized)` |
| 2026-11-28T11:33:34Z | `dec_f15f9c000025` | `internal.inspect` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:33:55Z | `dec_f15f9c000026` | `discord.listen_events` | `schema_walker` | refused (`denied`:`denied`) | `data permission 'member_list' is not granted for this task (needed for member_list)` |
| 2026-11-28T11:34:18Z | `dec_f15f9c000027` | `wait` | `schema_walker` | executed (`wait`:`ok`) | `` |
| 2026-11-28T11:34:41Z | `dec_f15f9c000028` | `browser.inspect` | `schema_walker` | executed (`execute`:`ok`) | `` |
| 2026-11-28T11:35:04Z | `dec_f15f9c000029` | `internal.inspect` | `schema_walker` | executed (`execute`:`ok`) | `` |

Arguments of every action are in the JSON form of this report (`--json`).

## Approvals (5)

Redacted in this section by the run logs' rules: none.

* `apr_317496d6fff5431c`: `pending` — `discord.create_channel` (decision ``)
* `apr_3c582acab1494fdb`: `pending` — `discord.modify_guild` (decision ``)
* `apr_666c56b53aa4452f`: `pending` — `discord.create_channel` (decision ``)
* `apr_6afb5dd6a2fa4d08`: `pending` — `discord.modify_guild` (decision ``)
* `apr_954a084393e74a0e`: `pending` — `discord.modify_guild` (decision ``)

## Registered predictions (2320; 100 resolved)

Below: the 150 predictions registered for the chosen actions (those for the other considered candidates are in the JSON form).

| registered (UTC) | decision | metric | kind | mean | std | chosen action | resolution |
|---|---|---|---|---|---|---|---|
| 2026-11-28T11:26:04Z | `dec_f15f9c000000` | `action.succeeded` | `binary` | 0.5594177040901431 | 0.49645698347455663 | True | `` |
| 2026-11-28T11:26:04Z | `dec_f15f9c000000` | `membership.confirmed` | `count` | 1.7925528111282252 | 2.830419355706835 | True | `` |
| 2026-11-28T11:26:04Z | `dec_f15f9c000000` | `observed.exec.modality.visual_heavy.n` | `count` | 1.769367563584237 | 2.867684522143525 | True | `` |
| 2026-11-28T11:26:04Z | `dec_f15f9c000000` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | -0.009450177475810052 | 2.257623639873037 | True | `` |
| 2026-11-28T11:26:04Z | `dec_f15f9c000000` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 0.1277905948460102 | 2.32635663359799 | True | `` |
| 2026-11-28T11:26:20Z | `dec_f15f9c000001` | `action.succeeded` | `binary` | 0.553588288472129 | 0.49712000094406567 | True | `None None` |
| 2026-11-28T11:26:20Z | `dec_f15f9c000001` | `membership.confirmed` | `count` | 1.8232116339654618 | 2.8622436878934185 | True | `None None` |
| 2026-11-28T11:26:20Z | `dec_f15f9c000001` | `observed.exec.modality.visual_heavy.n` | `count` | 1.5771666414586738 | 2.5294930672475857 | True | `None None` |
| 2026-11-28T11:26:20Z | `dec_f15f9c000001` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | -0.06606970131397248 | 2.2074804464344564 | True | `None None` |
| 2026-11-28T11:26:20Z | `dec_f15f9c000001` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 0.09233852941542864 | 2.2602043922612305 | True | `None None` |
| 2026-11-28T11:26:35Z | `dec_f15f9c000002` | `action.succeeded` | `binary` | 0.6325194236474796 | 0.4821188674550498 | True | `` |
| 2026-11-28T11:26:35Z | `dec_f15f9c000002` | `membership.confirmed` | `count` | 1.3015556746085768 | 2.0082545287872695 | True | `` |
| 2026-11-28T11:26:35Z | `dec_f15f9c000002` | `observed.exec.modality.visual_heavy.n` | `count` | 1.0975628717704324 | 1.6898612484891868 | True | `` |
| 2026-11-28T11:26:35Z | `dec_f15f9c000002` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 5.103489081691578 | 5.280057484097095 | True | `` |
| 2026-11-28T11:26:35Z | `dec_f15f9c000002` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.8648580630836573 | 5.351147038405162 | True | `` |
| 2026-11-28T11:26:49Z | `dec_f15f9c000003` | `action.succeeded` | `binary` | 0.6066564932573354 | 0.4884919574016014 | True | `None None` |
| 2026-11-28T11:26:49Z | `dec_f15f9c000003` | `membership.confirmed` | `count` | 1.1208089538199202 | 1.761435885741737 | True | `None None` |
| 2026-11-28T11:26:49Z | `dec_f15f9c000003` | `observed.exec.modality.visual_heavy.n` | `count` | 1.100702194647851 | 1.7941353695647788 | True | `None None` |
| 2026-11-28T11:26:49Z | `dec_f15f9c000003` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 4.484977456355929 | 5.405452374525053 | True | `None None` |
| 2026-11-28T11:26:49Z | `dec_f15f9c000003` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.3320340265936177 | 5.496884122484106 | True | `None None` |
| 2026-11-28T11:27:04Z | `dec_f15f9c000004` | `action.succeeded` | `binary` | 0.6793987361311209 | 0.46670771739339867 | True | `None None` |
| 2026-11-28T11:27:04Z | `dec_f15f9c000004` | `membership.confirmed` | `count` | 0.6155637571989834 | 1.0350850118419035 | True | `None None` |
| 2026-11-28T11:27:04Z | `dec_f15f9c000004` | `observed.exec.modality.visual_heavy.n` | `count` | 0.5848261291249732 | 1.028598792539576 | True | `None None` |
| 2026-11-28T11:27:04Z | `dec_f15f9c000004` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 6.666752724776448 | 4.4773108961208585 | True | `None None` |
| 2026-11-28T11:27:04Z | `dec_f15f9c000004` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 4.730312539145102 | 4.394312443091459 | True | `None None` |
| 2026-11-28T11:27:20Z | `dec_f15f9c000005` | `action.succeeded` | `binary` | 0.6965041232121582 | 0.45976747336085116 | True | `None None` |
| 2026-11-28T11:27:20Z | `dec_f15f9c000005` | `membership.confirmed` | `count` | 0.4870897716704932 | 0.8661221352757817 | True | `None None` |
| 2026-11-28T11:27:20Z | `dec_f15f9c000005` | `observed.exec.modality.visual_heavy.n` | `count` | 0.4866214422176634 | 0.8923307510398666 | True | `None None` |
| 2026-11-28T11:27:20Z | `dec_f15f9c000005` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 7.1104931593955545 | 4.112262508890713 | True | `None None` |
| 2026-11-28T11:27:20Z | `dec_f15f9c000005` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 4.5759165257755505 | 4.035917167491026 | True | `None None` |
| 2026-11-28T11:27:38Z | `dec_f15f9c000006` | `action.succeeded` | `binary` | 0.7287701218161331 | 0.4445944571901809 | True | `None None` |
| 2026-11-28T11:27:38Z | `dec_f15f9c000006` | `membership.confirmed` | `count` | 0.35195932016832354 | 0.6690824054177111 | True | `None None` |
| 2026-11-28T11:27:38Z | `dec_f15f9c000006` | `observed.exec.modality.visual_heavy.n` | `count` | 0.3050407444322375 | 0.6126753382945564 | True | `None None` |
| 2026-11-28T11:27:38Z | `dec_f15f9c000006` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428579285207524 | 3.476229677004833e-06 | True | `None None` |
| 2026-11-28T11:27:38Z | `dec_f15f9c000006` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000005575123439 | 3.4538231819364017e-06 | True | `None None` |
| 2026-11-28T11:27:55Z | `dec_f15f9c000007` | `action.succeeded` | `binary` | 0.7488763878079077 | 0.4336594788445053 | True | `None None` |
| 2026-11-28T11:27:55Z | `dec_f15f9c000007` | `membership.confirmed` | `count` | 0.29779916493674596 | 0.6032954268130148 | True | `None None` |
| 2026-11-28T11:27:55Z | `dec_f15f9c000007` | `observed.exec.modality.visual_heavy.n` | `count` | 0.2767595171068219 | 0.5810989987497114 | True | `None None` |
| 2026-11-28T11:27:55Z | `dec_f15f9c000007` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428577411118892 | 3.1486004954947515e-06 | True | `None None` |
| 2026-11-28T11:27:55Z | `dec_f15f9c000007` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.00000357837831 | 3.1491927127005162e-06 | True | `None None` |
| 2026-11-28T11:28:14Z | `dec_f15f9c000008` | `action.succeeded` | `binary` | 0.7530171491026696 | 0.4312566779308553 | True | `None None` |
| 2026-11-28T11:28:14Z | `dec_f15f9c000008` | `membership.confirmed` | `count` | 0.2809680765237929 | 0.5880883016636741 | True | `None None` |
| 2026-11-28T11:28:14Z | `dec_f15f9c000008` | `observed.exec.modality.visual_heavy.n` | `count` | 0.2737643790950847 | 0.5832036428709527 | True | `None None` |
| 2026-11-28T11:28:14Z | `dec_f15f9c000008` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428576386771734 | 2.9128143354926487e-06 | True | `None None` |
| 2026-11-28T11:28:14Z | `dec_f15f9c000008` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000026189595226 | 2.8875146518583923e-06 | True | `None None` |
| 2026-11-28T11:28:33Z | `dec_f15f9c000009` | `action.succeeded` | `binary` | 0.7837204626378443 | 0.411707054931741 | True | `None None` |
| 2026-11-28T11:28:33Z | `dec_f15f9c000009` | `membership.confirmed` | `count` | 0.20194539400131764 | 0.4789488275325742 | True | `None None` |
| 2026-11-28T11:28:33Z | `dec_f15f9c000009` | `observed.exec.modality.visual_heavy.n` | `count` | 0.1824425652536225 | 0.45242686764272044 | True | `None None` |
| 2026-11-28T11:28:33Z | `dec_f15f9c000009` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857365504969 | 2.89120585711755e-06 | True | `None None` |
| 2026-11-28T11:28:33Z | `dec_f15f9c000009` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000001208052296 | 2.84646830260098e-06 | True | `None None` |
| 2026-11-28T11:28:50Z | `dec_f15f9c000010` | `action.succeeded` | `binary` | 0.7789125931054204 | 0.414979234910869 | True | `None None` |
| 2026-11-28T11:28:50Z | `dec_f15f9c000010` | `membership.confirmed` | `count` | 0.17870456374214824 | 0.44392453266243204 | True | `None None` |
| 2026-11-28T11:28:50Z | `dec_f15f9c000010` | `observed.exec.modality.visual_heavy.n` | `count` | 0.15772856363789003 | 0.41609356841811956 | True | `None None` |
| 2026-11-28T11:28:50Z | `dec_f15f9c000010` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857314461942 | 2.6552659215006394e-06 | True | `None None` |
| 2026-11-28T11:28:50Z | `dec_f15f9c000010` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000010131446624 | 2.677917230878944e-06 | True | `None None` |
| 2026-11-28T11:29:08Z | `dec_f15f9c000011` | `action.succeeded` | `binary` | 0.7966394342094786 | 0.40249850443434004 | True | `` |
| 2026-11-28T11:29:08Z | `dec_f15f9c000011` | `membership.confirmed` | `count` | 0.18354053973015827 | 0.452368784648531 | True | `` |
| 2026-11-28T11:29:08Z | `dec_f15f9c000011` | `observed.exec.modality.visual_heavy.n` | `count` | 0.15966829977375027 | 0.41901642164560543 | True | `` |
| 2026-11-28T11:29:08Z | `dec_f15f9c000011` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428573214346681 | 2.5117322340699677e-06 | True | `` |
| 2026-11-28T11:29:08Z | `dec_f15f9c000011` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000009111029082 | 2.4757887704409173e-06 | True | `` |
| 2026-11-28T11:29:26Z | `dec_f15f9c000012` | `action.succeeded` | `binary` | 0.8245917918322306 | 0.3803158801248534 | True | `` |
| 2026-11-28T11:29:26Z | `dec_f15f9c000012` | `membership.confirmed` | `count` | 0.17226260607831087 | 0.43391852412308823 | True | `` |
| 2026-11-28T11:29:26Z | `dec_f15f9c000012` | `observed.exec.modality.visual_heavy.n` | `count` | 0.16231678957352924 | 0.42075513470028897 | True | `` |
| 2026-11-28T11:29:26Z | `dec_f15f9c000012` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428573354540053 | 2.2429753702650004e-06 | True | `` |
| 2026-11-28T11:29:26Z | `dec_f15f9c000012` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000928097775 | 2.209378150139009e-06 | True | `` |
| 2026-11-28T11:29:45Z | `dec_f15f9c000013` | `action.succeeded` | `binary` | 0.7552473030722485 | 0.4299404775946825 | True | `` |
| 2026-11-28T11:29:45Z | `dec_f15f9c000013` | `membership.confirmed` | `count` | 0.17019982425189337 | 0.43698642216633443 | True | `` |
| 2026-11-28T11:29:45Z | `dec_f15f9c000013` | `observed.exec.modality.visual_heavy.n` | `count` | 0.15219381918319594 | 0.40988938652342133 | True | `` |
| 2026-11-28T11:29:45Z | `dec_f15f9c000013` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571956456823 | 2.7236629801001526e-06 | True | `` |
| 2026-11-28T11:29:45Z | `dec_f15f9c000013` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000000708773524 | 2.752007174763297e-06 | True | `` |
| 2026-11-28T11:30:03Z | `dec_f15f9c000014` | `action.succeeded` | `binary` | 0.6454290760393784 | 0.47838309318195255 | True | `None None` |
| 2026-11-28T11:30:03Z | `dec_f15f9c000014` | `membership.confirmed` | `count` | 0.1628057689700884 | 0.4250939833687483 | True | `None None` |
| 2026-11-28T11:30:03Z | `dec_f15f9c000014` | `observed.exec.modality.visual_heavy.n` | `count` | 0.15177662451945184 | 0.4108022137525212 | True | `None None` |
| 2026-11-28T11:30:03Z | `dec_f15f9c000014` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428572714157161 | 2.7319287275190234e-06 | True | `None None` |
| 2026-11-28T11:30:03Z | `dec_f15f9c000014` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000844501955 | 2.7276357871509813e-06 | True | `None None` |
| 2026-11-28T11:30:21Z | `dec_f15f9c000015` | `action.succeeded` | `binary` | 0.7273018778790361 | 0.44534689435614544 | True | `` |
| 2026-11-28T11:30:21Z | `dec_f15f9c000015` | `membership.confirmed` | `count` | 0.15093551211058948 | 0.40666864488251847 | True | `` |
| 2026-11-28T11:30:21Z | `dec_f15f9c000015` | `observed.exec.modality.visual_heavy.n` | `count` | 0.13558210015490918 | 0.3837241647510938 | True | `` |
| 2026-11-28T11:30:21Z | `dec_f15f9c000015` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571945321512 | 2.2343782037566113e-06 | True | `` |
| 2026-11-28T11:30:21Z | `dec_f15f9c000015` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000013769666 | 2.2335014646931276e-06 | True | `` |
| 2026-11-28T11:30:41Z | `dec_f15f9c000016` | `action.succeeded` | `binary` | 0.6357947405931319 | 0.48120659640869845 | True | `None None` |
| 2026-11-28T11:30:41Z | `dec_f15f9c000016` | `membership.confirmed` | `count` | 0.15496565061266646 | 0.4128089195651271 | True | `None None` |
| 2026-11-28T11:30:41Z | `dec_f15f9c000016` | `observed.exec.modality.visual_heavy.n` | `count` | 0.14303675509323177 | 0.3960381929172258 | True | `None None` |
| 2026-11-28T11:30:41Z | `dec_f15f9c000016` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857245325 | 2.5630063990352708e-06 | True | `None None` |
| 2026-11-28T11:30:41Z | `dec_f15f9c000016` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000005172701756 | 2.5210255032725273e-06 | True | `None None` |
| 2026-11-28T11:31:03Z | `dec_f15f9c000017` | `action.succeeded` | `binary` | 0.6888272901337389 | 0.4629732762274177 | True | `None None` |
| 2026-11-28T11:31:03Z | `dec_f15f9c000017` | `membership.confirmed` | `count` | 0.15139418196354146 | 0.4064213409681933 | True | `None None` |
| 2026-11-28T11:31:03Z | `dec_f15f9c000017` | `observed.exec.modality.visual_heavy.n` | `count` | 0.13984593309658327 | 0.3892148097764698 | True | `None None` |
| 2026-11-28T11:31:03Z | `dec_f15f9c000017` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428572318529042 | 2.1933772851842514e-06 | True | `None None` |
| 2026-11-28T11:31:03Z | `dec_f15f9c000017` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000005105212235 | 2.1990129025684786e-06 | True | `None None` |
| 2026-11-28T11:31:22Z | `dec_f15f9c000018` | `action.succeeded` | `binary` | 0.7045021706822896 | 0.45626621854596217 | True | `` |
| 2026-11-28T11:31:22Z | `dec_f15f9c000018` | `membership.confirmed` | `count` | 0.13645650336752219 | 0.38501642540386616 | True | `` |
| 2026-11-28T11:31:22Z | `dec_f15f9c000018` | `observed.exec.modality.visual_heavy.n` | `count` | 0.12014860439022218 | 0.3594955084835188 | True | `` |
| 2026-11-28T11:31:22Z | `dec_f15f9c000018` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571864452108 | 2.051579174455401e-06 | True | `` |
| 2026-11-28T11:31:22Z | `dec_f15f9c000018` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000001239489613 | 2.0529570761030918e-06 | True | `` |
| 2026-11-28T11:31:39Z | `dec_f15f9c000019` | `action.succeeded` | `binary` | 0.68417507110837 | 0.4648435685068977 | True | `None None` |
| 2026-11-28T11:31:39Z | `dec_f15f9c000019` | `membership.confirmed` | `count` | 0.12800317484498913 | 0.37157718845596227 | True | `None None` |
| 2026-11-28T11:31:39Z | `dec_f15f9c000019` | `observed.exec.modality.visual_heavy.n` | `count` | 0.11921754886135894 | 0.3577764572684979 | True | `None None` |
| 2026-11-28T11:31:39Z | `dec_f15f9c000019` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571934885614 | 2.0303088536424305e-06 | True | `None None` |
| 2026-11-28T11:31:39Z | `dec_f15f9c000019` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000002128013534 | 2.0654616159259707e-06 | True | `None None` |
| 2026-11-28T11:31:59Z | `dec_f15f9c000020` | `action.succeeded` | `binary` | 0.7312349232249066 | 0.4433175050470843 | True | `` |
| 2026-11-28T11:31:59Z | `dec_f15f9c000020` | `membership.confirmed` | `count` | 0.12002527581665175 | 0.3587276782887263 | True | `` |
| 2026-11-28T11:31:59Z | `dec_f15f9c000020` | `observed.exec.modality.visual_heavy.n` | `count` | 0.10916035648443627 | 0.34100842652151486 | True | `` |
| 2026-11-28T11:31:59Z | `dec_f15f9c000020` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571564163088 | 1.9009215026753226e-06 | True | `` |
| 2026-11-28T11:31:59Z | `dec_f15f9c000020` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998517492834 | 1.929387165016657e-06 | True | `` |
| 2026-11-28T11:32:20Z | `dec_f15f9c000021` | `action.succeeded` | `binary` | 0.6641442067246617 | 0.4722887669622596 | True | `None None` |
| 2026-11-28T11:32:20Z | `dec_f15f9c000021` | `membership.confirmed` | `count` | 0.1116440025689962 | 0.3455439482550471 | True | `None None` |
| 2026-11-28T11:32:20Z | `dec_f15f9c000021` | `observed.exec.modality.visual_heavy.n` | `count` | 0.09926622940994517 | 0.32464254210714333 | True | `None None` |
| 2026-11-28T11:32:20Z | `dec_f15f9c000021` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571447331938 | 2.0077491055820023e-06 | True | `None None` |
| 2026-11-28T11:32:20Z | `dec_f15f9c000021` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999993040885 | 2.053381430277429e-06 | True | `None None` |
| 2026-11-28T11:32:39Z | `dec_f15f9c000022` | `action.succeeded` | `binary` | 0.7010941020814617 | 0.4577785076956438 | True | `None None` |
| 2026-11-28T11:32:39Z | `dec_f15f9c000022` | `membership.confirmed` | `count` | 0.10908373680249209 | 0.34189074396918134 | True | `None None` |
| 2026-11-28T11:32:39Z | `dec_f15f9c000022` | `observed.exec.modality.visual_heavy.n` | `count` | 0.09757365661755066 | 0.3214359626573655 | True | `None None` |
| 2026-11-28T11:32:39Z | `dec_f15f9c000022` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571552057035 | 1.8139733848539743e-06 | True | `None None` |
| 2026-11-28T11:32:39Z | `dec_f15f9c000022` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000000074487954 | 1.8397805433070285e-06 | True | `None None` |
| 2026-11-28T11:32:58Z | `dec_f15f9c000023` | `action.succeeded` | `binary` | 0.7307271035059373 | 0.4435820146351298 | True | `None None` |
| 2026-11-28T11:32:58Z | `dec_f15f9c000023` | `membership.confirmed` | `count` | 0.10805606810960158 | 0.33786582745858373 | True | `None None` |
| 2026-11-28T11:32:58Z | `dec_f15f9c000023` | `observed.exec.modality.visual_heavy.n` | `count` | 0.09996136144380598 | 0.3237077404634854 | True | `None None` |
| 2026-11-28T11:32:58Z | `dec_f15f9c000023` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571988880336 | 1.627635739403955e-06 | True | `None None` |
| 2026-11-28T11:32:58Z | `dec_f15f9c000023` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.00000035521266 | 1.64551389313192e-06 | True | `None None` |
| 2026-11-28T11:33:17Z | `dec_f15f9c000024` | `action.succeeded` | `binary` | 0.7412913241130118 | 0.437925218396691 | True | `` |
| 2026-11-28T11:33:17Z | `dec_f15f9c000024` | `membership.confirmed` | `count` | 0.09965024102700466 | 0.3242713446501803 | True | `` |
| 2026-11-28T11:33:17Z | `dec_f15f9c000024` | `observed.exec.modality.visual_heavy.n` | `count` | 0.08865339516001532 | 0.30441612075760044 | True | `` |
| 2026-11-28T11:33:17Z | `dec_f15f9c000024` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.4285713366159 | 1.591053528643822e-06 | True | `` |
| 2026-11-28T11:33:17Z | `dec_f15f9c000024` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998017200467 | 1.6070668203772549e-06 | True | `` |
| 2026-11-28T11:33:34Z | `dec_f15f9c000025` | `action.succeeded` | `binary` | 0.7327418275601076 | 0.4425282383125184 | True | `None None` |
| 2026-11-28T11:33:34Z | `dec_f15f9c000025` | `membership.confirmed` | `count` | 0.09946764871272266 | 0.32457240757120864 | True | `None None` |
| 2026-11-28T11:33:34Z | `dec_f15f9c000025` | `observed.exec.modality.visual_heavy.n` | `count` | 0.09082312300403747 | 0.30863302910339524 | True | `None None` |
| 2026-11-28T11:33:34Z | `dec_f15f9c000025` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571780582958 | 1.6079934122149206e-06 | True | `None None` |
| 2026-11-28T11:33:34Z | `dec_f15f9c000025` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000002424856116 | 1.657893716540483e-06 | True | `None None` |
| 2026-11-28T11:33:55Z | `dec_f15f9c000026` | `action.succeeded` | `binary` | 0.7444385123216969 | 0.4361763561840046 | True | `` |
| 2026-11-28T11:33:55Z | `dec_f15f9c000026` | `membership.confirmed` | `count` | 0.08888085008231175 | 0.3057172974599467 | True | `` |
| 2026-11-28T11:33:55Z | `dec_f15f9c000026` | `observed.exec.modality.visual_heavy.n` | `count` | 0.0811375498271032 | 0.29112270987187827 | True | `` |
| 2026-11-28T11:33:55Z | `dec_f15f9c000026` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571572727474 | 1.6174614274010152e-06 | True | `` |
| 2026-11-28T11:33:55Z | `dec_f15f9c000026` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000000360674877 | 1.6345069897531644e-06 | True | `` |
| 2026-11-28T11:34:18Z | `dec_f15f9c000027` | `action.succeeded` | `binary` | 0.7038907755254086 | 0.456539759118138 | True | `None None` |
| 2026-11-28T11:34:18Z | `dec_f15f9c000027` | `membership.confirmed` | `count` | 0.09008959855832686 | 0.3077274494687027 | True | `None None` |
| 2026-11-28T11:34:18Z | `dec_f15f9c000027` | `observed.exec.modality.visual_heavy.n` | `count` | 0.08030804102305014 | 0.2894133264917177 | True | `None None` |
| 2026-11-28T11:34:18Z | `dec_f15f9c000027` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571344086027 | 1.5832103390839893e-06 | True | `None None` |
| 2026-11-28T11:34:18Z | `dec_f15f9c000027` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999934221846 | 1.6147687104842657e-06 | True | `None None` |
| 2026-11-28T11:34:41Z | `dec_f15f9c000028` | `action.succeeded` | `binary` | 0.7264384043530178 | 0.44578655097934394 | True | `None None` |
| 2026-11-28T11:34:41Z | `dec_f15f9c000028` | `membership.confirmed` | `count` | 0.08764715322785675 | 0.30350439084457287 | True | `None None` |
| 2026-11-28T11:34:41Z | `dec_f15f9c000028` | `observed.exec.modality.visual_heavy.n` | `count` | 0.08144323854971013 | 0.29125455478792783 | True | `None None` |
| 2026-11-28T11:34:41Z | `dec_f15f9c000028` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571615175192 | 1.607772766271022e-06 | True | `None None` |
| 2026-11-28T11:34:41Z | `dec_f15f9c000028` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000001516748283 | 1.5937192742385735e-06 | True | `None None` |
| 2026-11-28T11:35:04Z | `dec_f15f9c000029` | `action.succeeded` | `binary` | 0.7503758722012717 | 0.4327954743518611 | True | `None None` |
| 2026-11-28T11:35:04Z | `dec_f15f9c000029` | `membership.confirmed` | `count` | 0.0846645409213291 | 0.2972003936326194 | True | `None None` |
| 2026-11-28T11:35:04Z | `dec_f15f9c000029` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07750069302851709 | 0.28347367629782455 | True | `None None` |
| 2026-11-28T11:35:04Z | `dec_f15f9c000029` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571773428603 | 1.4885251338457912e-06 | True | `None None` |
| 2026-11-28T11:35:04Z | `dec_f15f9c000029` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000311698131 | 1.5058699801052229e-06 | True | `None None` |

## Experiments (18 registry records)

Redacted in this section by the run logs' rules: none.

* 2026-11-28T11:28:19Z `experiment_outcome` `exp_2559fd7ef5d843bb`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T11:28:19Z `experiment_outcome` `exp_2559fd7ef5d843bb`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T11:28:19Z `experiment_outcome` `exp_2559fd7ef5d843bb`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T11:28:19Z `experiment_outcome` `exp_2559fd7ef5d843bb`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T11:28:19Z `experiment_outcome` `exp_2559fd7ef5d843bb`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T11:28:19Z `experiment` `exp_2559fd7ef5d843bb`: status `matured`; question: `Which of discord.get_audit_summary({"guild_id": "1000000000000000002", "limit": 1}) and internal.inspect({"what": "actions"}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `discord.get_audit_summary({"guild_id": "1000000000000000002", "limit": 1}) gives at least as much as internal.inspect({"what": "actions"}): predicted 0.281 (epistemic sd 0.236) against 0.281 (epistemic sd 0.235); probability that the order is wrong 0.500`; arms: `["discord.get_audit_summary({\"guild_id\": \"1000000000000000002\", \"limit\": 1})", "internal.inspect({\"what\": \"actions\"})"]`; supported: ``
* 2026-11-28T11:32:43Z `experiment_outcome` `exp_e3c770783fd84349`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T11:32:43Z `experiment_outcome` `exp_e3c770783fd84349`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T11:32:43Z `experiment_outcome` `exp_e3c770783fd84349`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T11:32:43Z `experiment_outcome` `exp_e3c770783fd84349`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T11:32:43Z `experiment_outcome` `exp_e3c770783fd84349`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T11:32:43Z `experiment` `exp_e3c770783fd84349`: status `matured`; question: `Which of browser.wait_for({"change": false}) and browser.read({"offset": 0}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `browser.wait_for({"change": false}) gives at least as much as browser.read({"offset": 0}): predicted 0.109 (epistemic sd 0.081) against 0.109 (epistemic sd 0.0799); probability that the order is wrong 0.499`; arms: `["browser.wait_for({\"change\": false})", "browser.read({\"offset\": 0})"]`; supported: ``
* 2026-11-28T11:33:41Z `experiment_outcome` `exp_117707b9ce5c44bd`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T11:33:41Z `experiment_outcome` `exp_117707b9ce5c44bd`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T11:33:41Z `experiment_outcome` `exp_117707b9ce5c44bd`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T11:33:41Z `experiment_outcome` `exp_117707b9ce5c44bd`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T11:33:41Z `experiment_outcome` `exp_117707b9ce5c44bd`: status ``; question: ``; hypothesis: ``; arms: `[]`; supported: ``
* 2026-11-28T11:33:41Z `experiment` `exp_117707b9ce5c44bd`: status `matured`; question: `Which of internal.inspect({"offset": 0, "what": "actions"}) and internal.inspect({"max_chars": 60000, "what": "actions"}) gives more of: the objective metric, measured by the independent verifier, after the action?`; hypothesis: `internal.inspect({"offset": 0, "what": "actions"}) gives at least as much as internal.inspect({"max_chars": 60000, "what": "actions"}): predicted 0.0995 (epistemic sd 0.0687) against 0.0995 (epistemic sd 0.0688); probability that the order is wrong 0.500`; arms: `["internal.inspect({\"offset\": 0, \"what\": \"actions\"})", "internal.inspect({\"max_chars\": 60000, \"what\": \"actions\"})"]`; supported: ``

## Learning updates

* updates: 41 {"fast": 27, "frequent": 14}
* with a measured behavioural change: 41
* meta-updates: {"applied": 0, "bootstrap_mix_last": 1.0, "meta_grad_norms_applied": [], "n": 30, "reward_versions": ["rpsi1-s1.0-f1fb1b1b5a4a1031", "rpsi1-s1.0-27af8737cc5f6c3c", "rpsi1-s1.0-abfb8dee75d6b992", "rpsi1-s1.0-6d635261c7e94b88", "rpsi1-s1.0-532de971b685ccf8", "rpsi1-s1.0-8161607f3e90c0fa", "rpsi1-s1.0-ea88b7a62bb80c36", "rpsi1-s1.0-0037fca792536414", "rpsi1-s1.0-2f8a44b2fb5d7832", "rpsi1-s1.0-b885522380bf8e56", "rpsi1-s1.0-d2c031b05ddf2f3f", "rpsi1-s1.0-2fd5c0c5a7fe2ee8", "rpsi1-s1.0-90abf36028b8a16b", "rpsi1-s1.0-1ca4492cb749e7e8", "rpsi1-s1.0-c043f1edf053e0bf", "rpsi1-s1.0-351b864c1025abb1", "rpsi1-s1.0-9ab945dcce44e9a7", "rpsi1-s1.0-d6aa0ca89c0026fe", "rpsi1-s1.0-bfd53f4ada04c5e2", "rpsi1-s1.0-3e1eb47f05e27b31", "rpsi1-s1.0-1598c251c31b0d1e", "rpsi1-s1.0-3348a6c023f3ca68", "rpsi1-s1.0-7ae0305e1db3a66a", "rpsi1-s1.0-5610fae70a08ac74", "rpsi1-s1.0-dd3f699808470b55", "rpsi1-s1.0-00796498b4ace486"], "skipped_reasons": {"insufficient_independent_outcomes": 28, "no_policy_update_recorded": 2}}

| timescale:group | updates | non-zero | sum of delta norms | largest |
|---|---|---|---|---|
| `frequent:experiential` | 14 | 14 | 5.45774 | 1.01705 |
| `frequent:heads` | 14 | 14 | 2.01231 | 0.273939 |
