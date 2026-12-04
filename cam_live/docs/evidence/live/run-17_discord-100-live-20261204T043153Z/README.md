# CAM Live run 17: `discord-100-live-20261204T043153Z`

CAM's own recorded logs of live run 17 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 36 lines, 7.9 MB, 9 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-4), [part-0002.jsonl](decisions/part-0002.jsonl) (5-8), [part-0003.jsonl](decisions/part-0003.jsonl) (9-12), [part-0004.jsonl](decisions/part-0004.jsonl) (13-16), [part-0005.jsonl](decisions/part-0005.jsonl) (17-20), [part-0006.jsonl](decisions/part-0006.jsonl) (21-24), [part-0007.jsonl](decisions/part-0007.jsonl) (25-28), [part-0008.jsonl](decisions/part-0008.jsonl) (29-32), [part-0009.jsonl](decisions/part-0009.jsonl) (33-36)

### events.jsonl — 758 lines, 1.1 MB, 2 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-651), [part-0002.jsonl](events/part-0002.jsonl) (652-758)

### learning_updates.jsonl — 170 lines, 0.4 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-170)

### meta_updates.jsonl — 37 lines, 0.0 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-37)

### predictions.jsonl — 4284 lines, 4.8 MB, 6 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-794), [part-0002.jsonl](predictions/part-0002.jsonl) (795-1591), [part-0003.jsonl](predictions/part-0003.jsonl) (1592-2389), [part-0004.jsonl](predictions/part-0004.jsonl) (2390-3185), [part-0005.jsonl](predictions/part-0005.jsonl) (3186-3983), [part-0006.jsonl](predictions/part-0006.jsonl) (3984-4284)

### obstacles.jsonl — 18 lines, 0.0 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-18)

Not written by this run: experiments.jsonl.

## Decisions

Reasoning finished: samples whose reasoning concluded within the budget, of those drawn.

| # | time (UTC) | selection mode | chosen operation | reasoning finished | record |
|---|---|---|---|---|---|
| 1 | 2026-12-04 04:37:59 | experiment | `web.search` | 0/4 | [part 0001](decisions/part-0001.jsonl) |
| 2 | 2026-12-04 04:42:23 | ordinary | `discord.get_member_events` | 0/4 | [part 0001](decisions/part-0001.jsonl) |
| 3 | 2026-12-04 04:46:23 | ordinary | `discord.list_channels` | 1/4 | [part 0001](decisions/part-0001.jsonl) |
| 4 | 2026-12-04 04:49:35 | ordinary | `browser.navigate` | 4/4 | [part 0001](decisions/part-0001.jsonl) |
| 5 | 2026-12-04 04:53:15 | ordinary | `account.list` | 3/4 | [part 0002](decisions/part-0002.jsonl) |
| 6 | 2026-12-04 04:57:25 | ordinary | `account.list` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 7 | 2026-12-04 05:01:35 | probe | `discord.get_guild_stats` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 8 | 2026-12-04 05:08:47 | ordinary | `web.fetch` | 3/4 | [part 0002](decisions/part-0002.jsonl) |
| 9 | 2026-12-04 05:12:56 | experiment | `internal.inspect` | 0/4 | [part 0003](decisions/part-0003.jsonl) |
| 10 | 2026-12-04 05:16:54 | experiment | `browser.open_tab` | 1/4 | [part 0003](decisions/part-0003.jsonl) |
| 11 | 2026-12-04 05:21:14 | probe | `internal.inspect` | 0/4 | [part 0003](decisions/part-0003.jsonl) |
| 12 | 2026-12-04 05:25:28 | experiment | `internal.inspect` | 0/4 | [part 0003](decisions/part-0003.jsonl) |
| 13 | 2026-12-04 05:29:04 | experiment | `discord.list_invites` | 2/4 | [part 0004](decisions/part-0004.jsonl) |
| 14 | 2026-12-04 05:33:44 | ordinary | `discord.get_member_events` | 1/4 | [part 0004](decisions/part-0004.jsonl) |
| 15 | 2026-12-04 05:38:13 | ordinary | `sandbox.list_files` | 1/4 | [part 0004](decisions/part-0004.jsonl) |
| 16 | 2026-12-04 05:42:01 | ordinary | `discord.list_channels` | 1/4 | [part 0004](decisions/part-0004.jsonl) |
| 17 | 2026-12-04 05:46:16 | experiment | `browser.wait_for` | 0/4 | [part 0005](decisions/part-0005.jsonl) |
| 18 | 2026-12-04 05:50:10 | probe | `browser.navigate` | 1/4 | [part 0005](decisions/part-0005.jsonl) |
| 19 | 2026-12-04 05:54:28 | ordinary | `internal.inspect` | 0/4 | [part 0005](decisions/part-0005.jsonl) |
| 20 | 2026-12-04 06:02:28 | experiment | `publish.status` | 1/4 | [part 0005](decisions/part-0005.jsonl) |
| 21 | 2026-12-04 06:06:45 | ordinary | `account.list` | 2/4 | [part 0006](decisions/part-0006.jsonl) |
| 22 | 2026-12-04 06:11:08 | ordinary | `internal.inspect` | 0/4 | [part 0006](decisions/part-0006.jsonl) |
| 23 | 2026-12-04 06:15:06 | experiment | `browser.screenshot` | 0/4 | [part 0006](decisions/part-0006.jsonl) |
| 24 | 2026-12-04 06:19:11 | ordinary | `discord.get_guild_stats` | 1/4 | [part 0006](decisions/part-0006.jsonl) |
| 25 | 2026-12-04 06:23:28 | probe | `web.fetch` | 1/4 | [part 0007](decisions/part-0007.jsonl) |
| 26 | 2026-12-04 06:27:48 | probe | `internal.inspect` | 0/4 | [part 0007](decisions/part-0007.jsonl) |
| 27 | 2026-12-04 06:31:35 | experiment | `browser.download` | 1/4 | [part 0007](decisions/part-0007.jsonl) |
| 28 | 2026-12-04 06:35:36 | experiment | `discord.get_identity` | 1/4 | [part 0007](decisions/part-0007.jsonl) |
| 29 | 2026-12-04 06:40:17 | ordinary | `discord.list_invites` | 2/4 | [part 0008](decisions/part-0008.jsonl) |
| 30 | 2026-12-04 06:44:28 | experiment | `browser.screenshot` | 0/4 | [part 0008](decisions/part-0008.jsonl) |
| 31 | 2026-12-04 06:49:13 | experiment | `discord.get_member_events` | 0/4 | [part 0008](decisions/part-0008.jsonl) |
| 32 | 2026-12-04 06:56:13 | ordinary | `internal.inspect` | 1/4 | [part 0008](decisions/part-0008.jsonl) |
| 33 | 2026-12-04 07:00:25 | experiment | `browser.open_tab` | 1/4 | [part 0009](decisions/part-0009.jsonl) |
| 34 | 2026-12-04 07:04:40 | experiment | `discord.list_events` | 2/4 | [part 0009](decisions/part-0009.jsonl) |
| 35 | 2026-12-04 07:07:45 | experiment | `sandbox.list_files` | 4/4 | [part 0009](decisions/part-0009.jsonl) |
| 36 | 2026-12-04 07:11:49 | probe | `internal.inspect` | 2/4 | [part 0009](decisions/part-0009.jsonl) |
