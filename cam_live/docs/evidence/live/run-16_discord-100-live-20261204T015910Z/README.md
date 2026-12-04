# CAM Live run 16: `discord-100-live-20261204T015910Z`

CAM's own recorded logs of live run 16 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 36 lines, 7.9 MB, 9 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-4), [part-0002.jsonl](decisions/part-0002.jsonl) (5-8), [part-0003.jsonl](decisions/part-0003.jsonl) (9-12), [part-0004.jsonl](decisions/part-0004.jsonl) (13-16), [part-0005.jsonl](decisions/part-0005.jsonl) (17-20), [part-0006.jsonl](decisions/part-0006.jsonl) (21-24), [part-0007.jsonl](decisions/part-0007.jsonl) (25-28), [part-0008.jsonl](decisions/part-0008.jsonl) (29-32), [part-0009.jsonl](decisions/part-0009.jsonl) (33-36)

### events.jsonl — 747 lines, 1.0 MB, 2 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-663), [part-0002.jsonl](events/part-0002.jsonl) (664-747)

### learning_updates.jsonl — 167 lines, 0.4 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-167)

### meta_updates.jsonl — 37 lines, 0.0 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-37)

### predictions.jsonl — 4277 lines, 4.8 MB, 6 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-795), [part-0002.jsonl](predictions/part-0002.jsonl) (796-1589), [part-0003.jsonl](predictions/part-0003.jsonl) (1590-2387), [part-0004.jsonl](predictions/part-0004.jsonl) (2388-3182), [part-0005.jsonl](predictions/part-0005.jsonl) (3183-3979), [part-0006.jsonl](predictions/part-0006.jsonl) (3980-4277)

### obstacles.jsonl — 37 lines, 0.1 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-37)

Not written by this run: experiments.jsonl.

## Decisions

Reasoning finished: samples whose reasoning concluded within the budget, of those drawn.

| # | time (UTC) | selection mode | chosen operation | reasoning finished | record |
|---|---|---|---|---|---|
| 1 | 2026-12-04 02:04:37 | experiment | `discord.get_member_events` | 2/4 | [part 0001](decisions/part-0001.jsonl) |
| 2 | 2026-12-04 02:08:31 | ordinary | `web.fetch` | 1/4 | [part 0001](decisions/part-0001.jsonl) |
| 3 | 2026-12-04 02:11:54 | ordinary | `browser.navigate` | 1/4 | [part 0001](decisions/part-0001.jsonl) |
| 4 | 2026-12-04 02:15:29 | ordinary | `web.fetch` | 1/4 | [part 0001](decisions/part-0001.jsonl) |
| 5 | 2026-12-04 02:19:08 | ordinary | `discord.get_permissions` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 6 | 2026-12-04 02:22:51 | ordinary | `publish.status` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 7 | 2026-12-04 02:26:12 | probe | `internal.inspect` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 8 | 2026-12-04 02:29:33 | ordinary | `browser.navigate` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 9 | 2026-12-04 02:32:57 | experiment | `discord.list_channels` | 2/4 | [part 0003](decisions/part-0003.jsonl) |
| 10 | 2026-12-04 02:36:29 | experiment | `browser.open_tab` | 2/4 | [part 0003](decisions/part-0003.jsonl) |
| 11 | 2026-12-04 02:40:27 | probe | `discord.get_guild_stats` | 0/4 | [part 0003](decisions/part-0003.jsonl) |
| 12 | 2026-12-04 02:44:04 | experiment | `discord.listen_events` | 0/4 | [part 0003](decisions/part-0003.jsonl) |
| 13 | 2026-12-04 02:47:44 | experiment | `account.list` | 1/4 | [part 0004](decisions/part-0004.jsonl) |
| 14 | 2026-12-04 02:51:57 | ordinary | `discord.get_member_events` | 1/4 | [part 0004](decisions/part-0004.jsonl) |
| 15 | 2026-12-04 02:55:54 | ordinary | `discord.list_channels` | 1/4 | [part 0004](decisions/part-0004.jsonl) |
| 16 | 2026-12-04 02:59:57 | ordinary | `web.fetch` | 0/4 | [part 0004](decisions/part-0004.jsonl) |
| 17 | 2026-12-04 03:04:28 | experiment | `discord.list_invites` | 1/4 | [part 0005](decisions/part-0005.jsonl) |
| 18 | 2026-12-04 03:08:43 | probe | `web.search` | 2/4 | [part 0005](decisions/part-0005.jsonl) |
| 19 | 2026-12-04 03:12:41 | ordinary | `web.search` | 0/4 | [part 0005](decisions/part-0005.jsonl) |
| 20 | 2026-12-04 03:17:20 | experiment | `web.search` | 0/4 | [part 0005](decisions/part-0005.jsonl) |
| 21 | 2026-12-04 03:21:38 | ordinary | `discord.get_guild_settings` | 1/4 | [part 0006](decisions/part-0006.jsonl) |
| 22 | 2026-12-04 03:25:42 | ordinary | `browser.select_tab` | 2/4 | [part 0006](decisions/part-0006.jsonl) |
| 23 | 2026-12-04 03:30:03 | experiment | `internal.inspect` | 4/4 | [part 0006](decisions/part-0006.jsonl) |
| 24 | 2026-12-04 03:34:05 | ordinary | `discord.get_member_events` | 2/4 | [part 0006](decisions/part-0006.jsonl) |
| 25 | 2026-12-04 03:38:19 | probe | `sandbox.list_files` | 3/4 | [part 0007](decisions/part-0007.jsonl) |
| 26 | 2026-12-04 03:42:50 | probe | `web.search` | 0/4 | [part 0007](decisions/part-0007.jsonl) |
| 27 | 2026-12-04 03:46:54 | experiment | `browser.read` | 0/4 | [part 0007](decisions/part-0007.jsonl) |
| 28 | 2026-12-04 03:51:19 | experiment | `browser.scroll` | 0/4 | [part 0007](decisions/part-0007.jsonl) |
| 29 | 2026-12-04 03:56:05 | ordinary | `discord.get_guild_stats` | 2/4 | [part 0008](decisions/part-0008.jsonl) |
| 30 | 2026-12-04 04:00:24 | experiment | `discord.list_events` | 0/4 | [part 0008](decisions/part-0008.jsonl) |
| 31 | 2026-12-04 04:04:42 | experiment | `web.search` | 2/4 | [part 0008](decisions/part-0008.jsonl) |
| 32 | 2026-12-04 04:09:23 | ordinary | `wait` | 1/4 | [part 0008](decisions/part-0008.jsonl) |
| 33 | 2026-12-04 04:17:32 | experiment | `web.search` | 4/4 | [part 0009](decisions/part-0009.jsonl) |
| 34 | 2026-12-04 04:21:54 | experiment | `browser.download` | 1/4 | [part 0009](decisions/part-0009.jsonl) |
| 35 | 2026-12-04 04:26:12 | experiment | `web.fetch` | 4/4 | [part 0009](decisions/part-0009.jsonl) |
| 36 | 2026-12-04 04:30:19 | probe | `browser.navigate` | 2/4 | [part 0009](decisions/part-0009.jsonl) |
