# CAM Live run 18: `discord-100-live-20261204T071323Z`

CAM's own recorded logs of live run 18 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 13 lines, 2.8 MB, 4 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-4), [part-0002.jsonl](decisions/part-0002.jsonl) (5-8), [part-0003.jsonl](decisions/part-0003.jsonl) (9-12), [part-0004.jsonl](decisions/part-0004.jsonl) (13-13)

### events.jsonl — 261 lines, 0.4 MB, 1 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-261)

### learning_updates.jsonl — 59 lines, 0.1 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-59)

### meta_updates.jsonl — 13 lines, 0.0 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-13)

### predictions.jsonl — 1547 lines, 1.7 MB, 2 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-795), [part-0002.jsonl](predictions/part-0002.jsonl) (796-1547)

### obstacles.jsonl — 21 lines, 0.0 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-21)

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
