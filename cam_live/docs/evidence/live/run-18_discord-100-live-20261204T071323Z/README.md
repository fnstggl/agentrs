# CAM Live run 18: `discord-100-live-20261204T071323Z`

CAM's own recorded logs of live run 18 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 19 lines, 4.1 MB, 5 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-4), [part-0002.jsonl](decisions/part-0002.jsonl) (5-8), [part-0003.jsonl](decisions/part-0003.jsonl) (9-12), [part-0004.jsonl](decisions/part-0004.jsonl) (13-16), [part-0005.jsonl](decisions/part-0005.jsonl) (17-19)

### events.jsonl — 391 lines, 0.5 MB, 1 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-391)

### learning_updates.jsonl — 87 lines, 0.2 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-87)

### meta_updates.jsonl — 19 lines, 0.0 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-19)

### predictions.jsonl — 2261 lines, 2.6 MB, 3 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-795), [part-0002.jsonl](predictions/part-0002.jsonl) (796-1593), [part-0003.jsonl](predictions/part-0003.jsonl) (1594-2261)

### obstacles.jsonl — 30 lines, 0.0 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-30)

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
