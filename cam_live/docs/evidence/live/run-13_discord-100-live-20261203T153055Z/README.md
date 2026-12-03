# CAM Live run 13: `discord-100-live-20261203T153055Z`

CAM's own recorded logs of live run 13 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 16 lines, 3.5 MB, 4 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-4), [part-0002.jsonl](decisions/part-0002.jsonl) (5-8), [part-0003.jsonl](decisions/part-0003.jsonl) (9-12), [part-0004.jsonl](decisions/part-0004.jsonl) (13-16)

### events.jsonl — 327 lines, 0.4 MB, 1 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-327)

### learning_updates.jsonl — 72 lines, 0.2 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-72)

### meta_updates.jsonl — 16 lines, 0.0 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-16)

### predictions.jsonl — 1904 lines, 2.1 MB, 3 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-795), [part-0002.jsonl](predictions/part-0002.jsonl) (796-1593), [part-0003.jsonl](predictions/part-0003.jsonl) (1594-1904)

### obstacles.jsonl — 18 lines, 0.0 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-18)

Not written by this run: experiments.jsonl.

## Decisions

Reasoning finished: samples whose reasoning concluded within the budget, of those drawn.

| # | time (UTC) | selection mode | chosen operation | reasoning finished | record |
|---|---|---|---|---|---|
| 1 | 2026-12-03 15:34:20 | ordinary | `discord.list_channels` | 4/4 | [part 0001](decisions/part-0001.jsonl) |
| 2 | 2026-12-03 15:38:28 | ordinary | `sandbox.list_files` | 2/4 | [part 0001](decisions/part-0001.jsonl) |
| 3 | 2026-12-03 15:42:07 | ordinary | `web.fetch` | 0/4 | [part 0001](decisions/part-0001.jsonl) |
| 4 | 2026-12-03 15:45:45 | ordinary | `discord.get_guild_stats` | 2/4 | [part 0001](decisions/part-0001.jsonl) |
| 5 | 2026-12-03 15:49:33 | ordinary | `discord.get_guild_settings` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 6 | 2026-12-03 15:53:09 | ordinary | `web.search` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 7 | 2026-12-03 15:57:06 | ordinary | `browser.navigate` | 1/4 | [part 0002](decisions/part-0002.jsonl) |
| 8 | 2026-12-03 16:00:25 | ordinary | `browser.navigate` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 9 | 2026-12-03 16:04:17 | ordinary | `discord.create_invite` | 0/4 | [part 0003](decisions/part-0003.jsonl) |
| 10 | 2026-12-03 16:08:22 | experiment | `web.fetch` | 2/4 | [part 0003](decisions/part-0003.jsonl) |
| 11 | 2026-12-03 16:12:08 | experiment | `account.list` | 2/4 | [part 0003](decisions/part-0003.jsonl) |
| 12 | 2026-12-03 16:15:41 | experiment | `account.list` | 2/4 | [part 0003](decisions/part-0003.jsonl) |
| 13 | 2026-12-03 16:18:29 | probe | `account.list` | 4/4 | [part 0004](decisions/part-0004.jsonl) |
| 14 | 2026-12-03 16:22:10 | ordinary | `discord.get_guild_stats` | 3/4 | [part 0004](decisions/part-0004.jsonl) |
| 15 | 2026-12-03 16:25:42 | ordinary | `sandbox.list_files` | 1/4 | [part 0004](decisions/part-0004.jsonl) |
| 16 | 2026-12-03 16:29:04 | experiment | `browser.inspect` | 2/4 | [part 0004](decisions/part-0004.jsonl) |
