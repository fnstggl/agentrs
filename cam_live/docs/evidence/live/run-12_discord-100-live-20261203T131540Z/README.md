# CAM Live run 12: `discord-100-live-20261203T131540Z`

CAM's own recorded logs of live run 12 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 20 lines, 4.3 MB, 5 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-4), [part-0002.jsonl](decisions/part-0002.jsonl) (5-8), [part-0003.jsonl](decisions/part-0003.jsonl) (9-12), [part-0004.jsonl](decisions/part-0004.jsonl) (13-16), [part-0005.jsonl](decisions/part-0005.jsonl) (17-20)

### events.jsonl — 408 lines, 0.6 MB, 1 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-408)

### learning_updates.jsonl — 90 lines, 0.2 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-90)

### meta_updates.jsonl — 20 lines, 0.0 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-20)

### predictions.jsonl — 2380 lines, 2.7 MB, 3 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-795), [part-0002.jsonl](predictions/part-0002.jsonl) (796-1593), [part-0003.jsonl](predictions/part-0003.jsonl) (1594-2380)

### obstacles.jsonl — 25 lines, 0.0 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-25)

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
