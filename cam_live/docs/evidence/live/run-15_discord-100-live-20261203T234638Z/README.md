# CAM Live run 15: `discord-100-live-20261203T234638Z`

CAM's own recorded logs of live run 15 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 36 lines, 7.9 MB, 9 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-4), [part-0002.jsonl](decisions/part-0002.jsonl) (5-8), [part-0003.jsonl](decisions/part-0003.jsonl) (9-12), [part-0004.jsonl](decisions/part-0004.jsonl) (13-16), [part-0005.jsonl](decisions/part-0005.jsonl) (17-20), [part-0006.jsonl](decisions/part-0006.jsonl) (21-24), [part-0007.jsonl](decisions/part-0007.jsonl) (25-28), [part-0008.jsonl](decisions/part-0008.jsonl) (29-32), [part-0009.jsonl](decisions/part-0009.jsonl) (33-36)

### events.jsonl — 738 lines, 1.0 MB, 2 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-646), [part-0002.jsonl](events/part-0002.jsonl) (647-738)

### learning_updates.jsonl — 170 lines, 0.4 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-170)

### meta_updates.jsonl — 37 lines, 0.0 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-37)

### predictions.jsonl — 4284 lines, 4.8 MB, 6 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-795), [part-0002.jsonl](predictions/part-0002.jsonl) (796-1593), [part-0003.jsonl](predictions/part-0003.jsonl) (1594-2387), [part-0004.jsonl](predictions/part-0004.jsonl) (2388-3186), [part-0005.jsonl](predictions/part-0005.jsonl) (3187-3984), [part-0006.jsonl](predictions/part-0006.jsonl) (3985-4284)

### obstacles.jsonl — 30 lines, 0.0 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-30)

Not written by this run: experiments.jsonl.

## Decisions

Reasoning finished: samples whose reasoning concluded within the budget, of those drawn.

| # | time (UTC) | selection mode | chosen operation | reasoning finished | record |
|---|---|---|---|---|---|
| 1 | 2026-12-03 23:52:14 | experiment | `account.list` | 3/4 | [part 0001](decisions/part-0001.jsonl) |
| 2 | 2026-12-03 23:56:15 | ordinary | `web.fetch` | 1/4 | [part 0001](decisions/part-0001.jsonl) |
| 3 | 2026-12-04 00:00:11 | ordinary | `web.fetch` | 0/4 | [part 0001](decisions/part-0001.jsonl) |
| 4 | 2026-12-04 00:04:00 | ordinary | `discord.get_member_events` | 3/4 | [part 0001](decisions/part-0001.jsonl) |
| 5 | 2026-12-04 00:10:47 | ordinary | `discord.list_invites` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 6 | 2026-12-04 00:14:22 | ordinary | `discord.get_guild_settings` | 3/4 | [part 0002](decisions/part-0002.jsonl) |
| 7 | 2026-12-04 00:17:21 | probe | `discord.list_channels` | 3/4 | [part 0002](decisions/part-0002.jsonl) |
| 8 | 2026-12-04 00:20:11 | ordinary | `discord.get_guild_stats` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 9 | 2026-12-04 00:23:24 | experiment | `browser.open_tab` | 1/4 | [part 0003](decisions/part-0003.jsonl) |
| 10 | 2026-12-04 00:26:52 | experiment | `browser.screenshot` | 0/4 | [part 0003](decisions/part-0003.jsonl) |
| 11 | 2026-12-04 00:30:15 | probe | `browser.screenshot` | 1/4 | [part 0003](decisions/part-0003.jsonl) |
| 12 | 2026-12-04 00:33:20 | experiment | `browser.navigate` | 0/4 | [part 0003](decisions/part-0003.jsonl) |
| 13 | 2026-12-04 00:36:27 | experiment | `browser.download` | 1/4 | [part 0004](decisions/part-0004.jsonl) |
| 14 | 2026-12-04 00:39:49 | ordinary | `account.list` | 2/4 | [part 0004](decisions/part-0004.jsonl) |
| 15 | 2026-12-04 00:42:40 | ordinary | `web.fetch` | 3/4 | [part 0004](decisions/part-0004.jsonl) |
| 16 | 2026-12-04 00:45:33 | ordinary | `sandbox.list_files` | 1/4 | [part 0004](decisions/part-0004.jsonl) |
| 17 | 2026-12-04 00:51:54 | experiment | `discord.get_member_events` | 3/4 | [part 0005](decisions/part-0005.jsonl) |
| 18 | 2026-12-04 00:55:26 | probe | `internal.inspect` | 0/4 | [part 0005](decisions/part-0005.jsonl) |
| 19 | 2026-12-04 00:58:34 | ordinary | `discord.get_guild_settings` | 1/4 | [part 0005](decisions/part-0005.jsonl) |
| 20 | 2026-12-04 01:01:52 | experiment | `wait` | 2/4 | [part 0005](decisions/part-0005.jsonl) |
| 21 | 2026-12-04 01:04:55 | ordinary | `internal.inspect` | 1/4 | [part 0006](decisions/part-0006.jsonl) |
| 22 | 2026-12-04 01:08:12 | ordinary | `browser.navigate` | 0/4 | [part 0006](decisions/part-0006.jsonl) |
| 23 | 2026-12-04 01:11:19 | experiment | `browser.download` | 1/4 | [part 0006](decisions/part-0006.jsonl) |
| 24 | 2026-12-04 01:14:38 | ordinary | `discord.get_permissions` | 1/4 | [part 0006](decisions/part-0006.jsonl) |
| 25 | 2026-12-04 01:17:55 | probe | `internal.inspect` | 2/4 | [part 0007](decisions/part-0007.jsonl) |
| 26 | 2026-12-04 01:21:33 | probe | `browser.navigate` | 1/4 | [part 0007](decisions/part-0007.jsonl) |
| 27 | 2026-12-04 01:24:45 | experiment | `discord.get_member_events` | 1/4 | [part 0007](decisions/part-0007.jsonl) |
| 28 | 2026-12-04 01:28:02 | experiment | `browser.open_tab` | 2/4 | [part 0007](decisions/part-0007.jsonl) |
| 29 | 2026-12-04 01:32:44 | ordinary | `discord.get_member_events` | 4/4 | [part 0008](decisions/part-0008.jsonl) |
| 30 | 2026-12-04 01:35:46 | experiment | `browser.wait_for` | 4/4 | [part 0008](decisions/part-0008.jsonl) |
| 31 | 2026-12-04 01:39:04 | experiment | `discord.list_invites` | 3/4 | [part 0008](decisions/part-0008.jsonl) |
| 32 | 2026-12-04 01:42:52 | ordinary | `account.list` | 3/4 | [part 0008](decisions/part-0008.jsonl) |
| 33 | 2026-12-04 01:46:08 | recovery | `publish.status` | 3/4 | [part 0009](decisions/part-0009.jsonl) |
| 34 | 2026-12-04 01:50:09 | experiment | `discord.get_permissions` | 1/4 | [part 0009](decisions/part-0009.jsonl) |
| 35 | 2026-12-04 01:54:24 | probe | `web.search` | 2/4 | [part 0009](decisions/part-0009.jsonl) |
| 36 | 2026-12-04 01:57:41 | experiment | `browser.navigate` | 1/4 | [part 0009](decisions/part-0009.jsonl) |
