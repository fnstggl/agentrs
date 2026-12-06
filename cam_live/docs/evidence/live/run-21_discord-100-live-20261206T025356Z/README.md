# CAM Live run 21: `discord-100-live-20261206T025356Z`

CAM's own recorded logs of live run 21 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 26 lines, 4.4 MB, 6 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-6), [part-0002.jsonl](decisions/part-0002.jsonl) (7-10), [part-0003.jsonl](decisions/part-0003.jsonl) (11-15), [part-0004.jsonl](decisions/part-0004.jsonl) (16-20), [part-0005.jsonl](decisions/part-0005.jsonl) (21-25), [part-0006.jsonl](decisions/part-0006.jsonl) (26-26)

### events.jsonl — 548 lines, 1.0 MB, 2 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-456), [part-0002.jsonl](events/part-0002.jsonl) (457-548)

### learning_updates.jsonl — 117 lines, 0.3 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-117)

### meta_updates.jsonl — 26 lines, 0.0 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-26)

### predictions.jsonl — 2457 lines, 2.8 MB, 4 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-806), [part-0002.jsonl](predictions/part-0002.jsonl) (807-1606), [part-0003.jsonl](predictions/part-0003.jsonl) (1607-2410), [part-0004.jsonl](predictions/part-0004.jsonl) (2411-2457)

### obstacles.jsonl — 12 lines, 0.0 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-12)

Not written by this run: experiments.jsonl.

## Decisions

Reasoning finished: samples whose reasoning concluded within the budget, of those drawn.

| # | time (UTC) | selection mode | chosen operation | reasoning finished | record |
|---|---|---|---|---|---|
| 1 | 2026-12-06 02:59:31 | experiment | `discord.get_member_events` | 3/4 | [part 0001](decisions/part-0001.jsonl) |
| 2 | 2026-12-06 03:00:50 | ordinary | `discord.get_guild_stats` | 0/0 | [part 0001](decisions/part-0001.jsonl) |
| 3 | 2026-12-06 03:01:22 | ordinary | `discord.list_channels` | 0/0 | [part 0001](decisions/part-0001.jsonl) |
| 4 | 2026-12-06 03:02:02 | ordinary | `discord.list_invites` | 0/0 | [part 0001](decisions/part-0001.jsonl) |
| 5 | 2026-12-06 03:10:25 | ordinary | `discord.list_channels` | 2/4 | [part 0001](decisions/part-0001.jsonl) |
| 6 | 2026-12-06 03:15:00 | ordinary | `browser.navigate` | 4/4 | [part 0001](decisions/part-0001.jsonl) |
| 7 | 2026-12-06 03:21:29 | probe | `internal.inspect` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 8 | 2026-12-06 03:26:27 | ordinary | `internal.inspect` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 9 | 2026-12-06 03:34:02 | experiment | `web.fetch` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 10 | 2026-12-06 03:40:08 | experiment | `browser.select_tab` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 11 | 2026-12-06 03:47:59 | probe | `browser.open_tab` | 4/4 | [part 0003](decisions/part-0003.jsonl) |
| 12 | 2026-12-06 03:51:07 | experiment | `browser.inspect` | 4/4 | [part 0003](decisions/part-0003.jsonl) |
| 13 | 2026-12-06 03:55:52 | experiment | `discord.list_events` | 3/4 | [part 0003](decisions/part-0003.jsonl) |
| 14 | 2026-12-06 04:00:38 | ordinary | `browser.inspect` | 4/4 | [part 0003](decisions/part-0003.jsonl) |
| 15 | 2026-12-06 04:01:13 | ordinary | `discord.get_guild_stats` | 0/0 | [part 0003](decisions/part-0003.jsonl) |
| 16 | 2026-12-06 04:13:00 | ordinary | `browser.navigate` | 2/4 | [part 0004](decisions/part-0004.jsonl) |
| 17 | 2026-12-06 04:13:48 | experiment | `wait` | 0/0 | [part 0004](decisions/part-0004.jsonl) |
| 18 | 2026-12-06 04:23:47 | probe | `internal.request_operator` | 4/4 | [part 0004](decisions/part-0004.jsonl) |
| 19 | 2026-12-06 04:35:02 | ordinary | `internal.inspect` | 4/4 | [part 0004](decisions/part-0004.jsonl) |
| 20 | 2026-12-06 04:48:08 | experiment | `internal.inspect` | 4/4 | [part 0004](decisions/part-0004.jsonl) |
| 21 | 2026-12-06 04:59:44 | ordinary | `internal.inspect` | 4/4 | [part 0005](decisions/part-0005.jsonl) |
| 22 | 2026-12-06 05:05:58 | ordinary | `web.fetch` | 3/4 | [part 0005](decisions/part-0005.jsonl) |
| 23 | 2026-12-06 05:07:50 | experiment | `discord.get_permissions` | 4/4 | [part 0005](decisions/part-0005.jsonl) |
| 24 | 2026-12-06 05:21:33 | ordinary | `discord.list_channels` | 4/4 | [part 0005](decisions/part-0005.jsonl) |
| 25 | 2026-12-06 05:22:49 | probe | `discord.list_invites` | 0/0 | [part 0005](decisions/part-0005.jsonl) |
| 26 | 2026-12-06 05:37:49 | probe | `browser.navigate` | 4/4 | [part 0006](decisions/part-0006.jsonl) |
