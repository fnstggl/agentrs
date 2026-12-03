# CAM Live run 11: `discord-100-live-20261203T080614Z`

CAM's own recorded logs of live run 11 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 20 lines, 4.3 MB, 5 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-4), [part-0002.jsonl](decisions/part-0002.jsonl) (5-8), [part-0003.jsonl](decisions/part-0003.jsonl) (9-12), [part-0004.jsonl](decisions/part-0004.jsonl) (13-16), [part-0005.jsonl](decisions/part-0005.jsonl) (17-20)

### events.jsonl — 360 lines, 0.5 MB, 1 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-360)

### learning_updates.jsonl — 92 lines, 0.2 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-92)

### meta_updates.jsonl — 20 lines, 0.0 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-20)

### predictions.jsonl — 2380 lines, 2.7 MB, 3 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-795), [part-0002.jsonl](predictions/part-0002.jsonl) (796-1593), [part-0003.jsonl](predictions/part-0003.jsonl) (1594-2380)

### obstacles.jsonl — 21 lines, 0.0 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-21)

Not written by this run: experiments.jsonl.

## Decisions

Reasoning finished: samples whose reasoning concluded within the budget, of those drawn.

| # | time (UTC) | selection mode | chosen operation | reasoning finished | record |
|---|---|---|---|---|---|
| 1 | 2026-12-03 08:10:20 | ordinary | `discord.get_member_events` | 4/4 | [part 0001](decisions/part-0001.jsonl) |
| 2 | 2026-12-03 08:14:17 | ordinary | `discord.get_member_events` | 4/4 | [part 0001](decisions/part-0001.jsonl) |
| 3 | 2026-12-03 08:22:28 | ordinary | `web.fetch` | 3/4 | [part 0001](decisions/part-0001.jsonl) |
| 4 | 2026-12-03 08:33:07 | ordinary | `web.search` | 1/4 | [part 0001](decisions/part-0001.jsonl) |
| 5 | 2026-12-03 08:43:44 | ordinary | `web.fetch` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 6 | 2026-12-03 08:48:07 | ordinary | `account.list` | 3/4 | [part 0002](decisions/part-0002.jsonl) |
| 7 | 2026-12-03 08:52:20 | ordinary | `discord.get_guild_settings` | 1/4 | [part 0002](decisions/part-0002.jsonl) |
| 8 | 2026-12-03 08:59:36 | ordinary | `discord.get_guild_stats` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 9 | 2026-12-03 09:03:43 | ordinary | `discord.get_guild_stats` | 2/4 | [part 0003](decisions/part-0003.jsonl) |
| 10 | 2026-12-03 09:07:29 | probe | `discord.get_guild_stats` | 3/4 | [part 0003](decisions/part-0003.jsonl) |
| 11 | 2026-12-03 09:11:35 | ordinary | `discord.get_member_events` | 4/4 | [part 0003](decisions/part-0003.jsonl) |
| 12 | 2026-12-03 09:15:19 | ordinary | `discord.get_member_events` | 3/4 | [part 0003](decisions/part-0003.jsonl) |
| 13 | 2026-12-03 09:18:44 | ordinary | `account.list` | 1/4 | [part 0004](decisions/part-0004.jsonl) |
| 14 | 2026-12-03 09:22:36 | recovery | `browser.wait_for` | 2/4 | [part 0004](decisions/part-0004.jsonl) |
| 15 | 2026-12-03 09:26:46 | recovery | `discord.list_invites` | 4/4 | [part 0004](decisions/part-0004.jsonl) |
| 16 | 2026-12-03 09:32:03 | recovery | `web.fetch` | 3/4 | [part 0004](decisions/part-0004.jsonl) |
| 17 | 2026-12-03 09:36:54 | recovery | `discord.list_channels` | 1/4 | [part 0005](decisions/part-0005.jsonl) |
| 18 | 2026-12-03 09:40:47 | ordinary | `internal.inspect` | 2/4 | [part 0005](decisions/part-0005.jsonl) |
| 19 | 2026-12-03 09:44:48 | ordinary | `internal.request_operator` | 0/4 | [part 0005](decisions/part-0005.jsonl) |
| 20 | 2026-12-03 09:51:47 | experiment | `internal.inspect` | 3/4 | [part 0005](decisions/part-0005.jsonl) |
