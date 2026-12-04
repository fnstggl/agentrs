# CAM Live run 18: `discord-100-live-20261204T071323Z`

CAM's own recorded logs of live run 18 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 36 lines, 7.9 MB, 9 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-4), [part-0002.jsonl](decisions/part-0002.jsonl) (5-8), [part-0003.jsonl](decisions/part-0003.jsonl) (9-12), [part-0004.jsonl](decisions/part-0004.jsonl) (13-16), [part-0005.jsonl](decisions/part-0005.jsonl) (17-20), [part-0006.jsonl](decisions/part-0006.jsonl) (21-24), [part-0007.jsonl](decisions/part-0007.jsonl) (25-28), [part-0008.jsonl](decisions/part-0008.jsonl) (29-32), [part-0009.jsonl](decisions/part-0009.jsonl) (33-36)

### events.jsonl — 761 lines, 1.2 MB, 2 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-538), [part-0002.jsonl](events/part-0002.jsonl) (539-761)

### learning_updates.jsonl — 171 lines, 0.4 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-171)

### meta_updates.jsonl — 37 lines, 0.0 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-37)

### predictions.jsonl — 4284 lines, 4.8 MB, 6 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-795), [part-0002.jsonl](predictions/part-0002.jsonl) (796-1593), [part-0003.jsonl](predictions/part-0003.jsonl) (1594-2391), [part-0004.jsonl](predictions/part-0004.jsonl) (2392-3186), [part-0005.jsonl](predictions/part-0005.jsonl) (3187-3984), [part-0006.jsonl](predictions/part-0006.jsonl) (3985-4284)

### obstacles.jsonl — 43 lines, 0.1 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-43)

Not written by this run: experiments.jsonl.

## Decisions

Reasoning finished: samples whose reasoning concluded within the budget, of those drawn.

| # | time (UTC) | selection mode | chosen operation | reasoning finished | record |
|---|---|---|---|---|---|
| 1 | 2026-12-04 07:19:22 | experiment | `discord.get_member_events` | 3/4 | [part 0001](decisions/part-0001.jsonl) |
| 2 | 2026-12-04 07:23:49 | ordinary | `internal.inspect` | 3/4 | [part 0001](decisions/part-0001.jsonl) |
| 3 | 2026-12-04 07:27:42 | ordinary | `discord.get_guild_stats` | 2/4 | [part 0001](decisions/part-0001.jsonl) |
| 4 | 2026-12-04 07:31:06 | ordinary | `sandbox.shell` | 2/4 | [part 0001](decisions/part-0001.jsonl) |
| 5 | 2026-12-04 07:38:03 | ordinary | `web.fetch` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 6 | 2026-12-04 07:41:26 | ordinary | `web.fetch` | 3/4 | [part 0002](decisions/part-0002.jsonl) |
| 7 | 2026-12-04 07:44:45 | probe | `discord.list_channels` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 8 | 2026-12-04 07:48:12 | ordinary | `sandbox.list_files` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 9 | 2026-12-04 07:51:57 | experiment | `web.fetch` | 3/4 | [part 0003](decisions/part-0003.jsonl) |
| 10 | 2026-12-04 07:55:46 | experiment | `web.fetch` | 1/4 | [part 0003](decisions/part-0003.jsonl) |
| 11 | 2026-12-04 07:59:31 | probe | `discord.get_guild_stats` | 1/4 | [part 0003](decisions/part-0003.jsonl) |
| 12 | 2026-12-04 08:03:47 | experiment | `browser.wait_for` | 0/4 | [part 0003](decisions/part-0003.jsonl) |
| 13 | 2026-12-04 08:07:30 | experiment | `internal.inspect` | 1/4 | [part 0004](decisions/part-0004.jsonl) |
| 14 | 2026-12-04 08:12:27 | ordinary | `browser.navigate` | 2/4 | [part 0004](decisions/part-0004.jsonl) |
| 15 | 2026-12-04 08:16:30 | ordinary | `account.list` | 3/4 | [part 0004](decisions/part-0004.jsonl) |
| 16 | 2026-12-04 08:20:37 | ordinary | `web.fetch` | 1/4 | [part 0004](decisions/part-0004.jsonl) |
| 17 | 2026-12-04 08:28:26 | experiment | `browser.scroll` | 0/4 | [part 0005](decisions/part-0005.jsonl) |
| 18 | 2026-12-04 08:32:42 | probe | `web.search` | 0/4 | [part 0005](decisions/part-0005.jsonl) |
| 19 | 2026-12-04 08:36:57 | ordinary | `discord.get_member_events` | 1/4 | [part 0005](decisions/part-0005.jsonl) |
| 20 | 2026-12-04 08:41:12 | experiment | `browser.navigate` | 3/4 | [part 0005](decisions/part-0005.jsonl) |
| 21 | 2026-12-04 08:45:17 | ordinary | `discord.list_channels` | 1/4 | [part 0006](decisions/part-0006.jsonl) |
| 22 | 2026-12-04 08:48:46 | ordinary | `browser.navigate` | 3/4 | [part 0006](decisions/part-0006.jsonl) |
| 23 | 2026-12-04 08:53:41 | experiment | `browser.wait_for` | 2/4 | [part 0006](decisions/part-0006.jsonl) |
| 24 | 2026-12-04 08:57:43 | ordinary | `browser.navigate` | 2/4 | [part 0006](decisions/part-0006.jsonl) |
| 25 | 2026-12-04 09:01:51 | probe | `browser.navigate` | 0/4 | [part 0007](decisions/part-0007.jsonl) |
| 26 | 2026-12-04 09:06:46 | probe | `account.list` | 3/4 | [part 0007](decisions/part-0007.jsonl) |
| 27 | 2026-12-04 09:10:59 | experiment | `discord.list_invites` | 0/4 | [part 0007](decisions/part-0007.jsonl) |
| 28 | 2026-12-04 09:15:11 | experiment | `web.search` | 1/4 | [part 0007](decisions/part-0007.jsonl) |
| 29 | 2026-12-04 09:22:18 | ordinary | `browser.navigate` | 0/4 | [part 0008](decisions/part-0008.jsonl) |
| 30 | 2026-12-04 09:26:48 | experiment | `browser.inspect` | 1/4 | [part 0008](decisions/part-0008.jsonl) |
| 31 | 2026-12-04 09:31:26 | experiment | `browser.navigate` | 1/4 | [part 0008](decisions/part-0008.jsonl) |
| 32 | 2026-12-04 09:35:56 | ordinary | `browser.navigate` | 0/4 | [part 0008](decisions/part-0008.jsonl) |
| 33 | 2026-12-04 09:40:12 | experiment | `browser.download` | 0/4 | [part 0009](decisions/part-0009.jsonl) |
| 34 | 2026-12-04 09:44:27 | experiment | `discord.get_member_events` | 3/4 | [part 0009](decisions/part-0009.jsonl) |
| 35 | 2026-12-04 09:48:38 | experiment | `discord.get_guild_stats` | 1/4 | [part 0009](decisions/part-0009.jsonl) |
| 36 | 2026-12-04 09:53:06 | experiment | `discord.list_channels` | 0/4 | [part 0009](decisions/part-0009.jsonl) |
