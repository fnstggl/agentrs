# CAM Live run 12: `discord-100-live-20261203T131540Z`

CAM's own recorded logs of live run 12 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 36 lines, 7.9 MB, 9 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-4), [part-0002.jsonl](decisions/part-0002.jsonl) (5-8), [part-0003.jsonl](decisions/part-0003.jsonl) (9-12), [part-0004.jsonl](decisions/part-0004.jsonl) (13-16), [part-0005.jsonl](decisions/part-0005.jsonl) (17-20), [part-0006.jsonl](decisions/part-0006.jsonl) (21-24), [part-0007.jsonl](decisions/part-0007.jsonl) (25-28), [part-0008.jsonl](decisions/part-0008.jsonl) (29-32), [part-0009.jsonl](decisions/part-0009.jsonl) (33-36)

### events.jsonl — 740 lines, 1.0 MB, 2 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-664), [part-0002.jsonl](events/part-0002.jsonl) (665-740)

### learning_updates.jsonl — 167 lines, 0.4 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-167)

### meta_updates.jsonl — 37 lines, 0.0 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-37)

### predictions.jsonl — 4284 lines, 4.8 MB, 6 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-795), [part-0002.jsonl](predictions/part-0002.jsonl) (796-1593), [part-0003.jsonl](predictions/part-0003.jsonl) (1594-2391), [part-0004.jsonl](predictions/part-0004.jsonl) (2392-3187), [part-0005.jsonl](predictions/part-0005.jsonl) (3188-3985), [part-0006.jsonl](predictions/part-0006.jsonl) (3986-4284)

### obstacles.jsonl — 34 lines, 0.1 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-34)

Not written by this run: experiments.jsonl.

## Decisions

Reasoning finished: samples whose reasoning concluded within the budget, of those drawn.

| # | time (UTC) | selection mode | chosen operation | reasoning finished | record |
|---|---|---|---|---|---|
| 1 | 2026-12-03 13:20:11 | ordinary | `account.list` | 4/4 | [part 0001](decisions/part-0001.jsonl) |
| 2 | 2026-12-03 13:23:48 | ordinary | `discord.get_guild_stats` | 2/4 | [part 0001](decisions/part-0001.jsonl) |
| 3 | 2026-12-03 13:26:58 | ordinary | `web.fetch` | 1/4 | [part 0001](decisions/part-0001.jsonl) |
| 4 | 2026-12-03 13:30:42 | ordinary | `web.fetch` | 3/4 | [part 0001](decisions/part-0001.jsonl) |
| 5 | 2026-12-03 13:34:02 | ordinary | `web.fetch` | 3/4 | [part 0002](decisions/part-0002.jsonl) |
| 6 | 2026-12-03 13:37:01 | ordinary | `web.search` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 7 | 2026-12-03 13:40:20 | ordinary | `discord.list_channels` | 3/4 | [part 0002](decisions/part-0002.jsonl) |
| 8 | 2026-12-03 13:44:01 | ordinary | `discord.list_channels` | 0/4 | [part 0002](decisions/part-0002.jsonl) |
| 9 | 2026-12-03 13:47:13 | ordinary | `discord.list_invites` | 0/4 | [part 0003](decisions/part-0003.jsonl) |
| 10 | 2026-12-03 13:50:32 | probe | `browser.navigate` | 2/4 | [part 0003](decisions/part-0003.jsonl) |
| 11 | 2026-12-03 13:54:12 | ordinary | `browser.navigate` | 3/4 | [part 0003](decisions/part-0003.jsonl) |
| 12 | 2026-12-03 13:58:26 | ordinary | `discord.get_guild_stats` | 3/4 | [part 0003](decisions/part-0003.jsonl) |
| 13 | 2026-12-03 14:02:22 | ordinary | `browser.navigate` | 1/4 | [part 0004](decisions/part-0004.jsonl) |
| 14 | 2026-12-03 14:06:43 | experiment | `internal.inspect` | 1/4 | [part 0004](decisions/part-0004.jsonl) |
| 15 | 2026-12-03 14:10:56 | probe | `internal.inspect` | 3/4 | [part 0004](decisions/part-0004.jsonl) |
| 16 | 2026-12-03 14:15:11 | experiment | `publish.status` | 0/4 | [part 0004](decisions/part-0004.jsonl) |
| 17 | 2026-12-03 14:19:09 | ordinary | `web.fetch` | 0/4 | [part 0005](decisions/part-0005.jsonl) |
| 18 | 2026-12-03 14:22:35 | experiment | `browser.wait_for` | 4/4 | [part 0005](decisions/part-0005.jsonl) |
| 19 | 2026-12-03 14:25:41 | ordinary | `discord.get_guild_settings` | 3/4 | [part 0005](decisions/part-0005.jsonl) |
| 20 | 2026-12-03 14:29:04 | ordinary | `discord.get_guild_stats` | 1/4 | [part 0005](decisions/part-0005.jsonl) |
| 21 | 2026-12-03 14:31:40 | ordinary | `account.list` | 4/4 | [part 0006](decisions/part-0006.jsonl) |
| 22 | 2026-12-03 14:35:00 | ordinary | `discord.list_channels` | 4/4 | [part 0006](decisions/part-0006.jsonl) |
| 23 | 2026-12-03 14:38:36 | ordinary | `discord.get_member_events` | 3/4 | [part 0006](decisions/part-0006.jsonl) |
| 24 | 2026-12-03 14:42:01 | ordinary | `sandbox.list_files` | 2/4 | [part 0006](decisions/part-0006.jsonl) |
| 25 | 2026-12-03 14:45:08 | probe | `browser.navigate` | 3/4 | [part 0007](decisions/part-0007.jsonl) |
| 26 | 2026-12-03 14:49:33 | ordinary | `web.search` | 1/4 | [part 0007](decisions/part-0007.jsonl) |
| 27 | 2026-12-03 14:54:03 | experiment | `web.search` | 0/4 | [part 0007](decisions/part-0007.jsonl) |
| 28 | 2026-12-03 14:58:22 | ordinary | `account.create_credential` | 1/4 | [part 0007](decisions/part-0007.jsonl) |
| 29 | 2026-12-03 15:02:30 | ordinary | `discord.get_guild_stats` | 0/4 | [part 0008](decisions/part-0008.jsonl) |
| 30 | 2026-12-03 15:05:52 | experiment | `browser.open_tab` | 3/4 | [part 0008](decisions/part-0008.jsonl) |
| 31 | 2026-12-03 15:09:18 | ordinary | `discord.get_member_events` | 3/4 | [part 0008](decisions/part-0008.jsonl) |
| 32 | 2026-12-03 15:13:27 | ordinary | `web.search` | 3/4 | [part 0008](decisions/part-0008.jsonl) |
| 33 | 2026-12-03 15:17:51 | ordinary | `web.fetch` | 1/4 | [part 0009](decisions/part-0009.jsonl) |
| 34 | 2026-12-03 15:21:44 | probe | `internal.inspect` | 1/4 | [part 0009](decisions/part-0009.jsonl) |
| 35 | 2026-12-03 15:26:38 | experiment | `wait` | 3/4 | [part 0009](decisions/part-0009.jsonl) |
| 36 | 2026-12-03 15:29:09 | experiment | `internal.inspect` | 4/4 | [part 0009](decisions/part-0009.jsonl) |
