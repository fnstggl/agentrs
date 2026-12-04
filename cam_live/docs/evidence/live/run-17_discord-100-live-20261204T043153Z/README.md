# CAM Live run 17: `discord-100-live-20261204T043153Z`

CAM's own recorded logs of live run 17 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 14 lines, 3.1 MB, 4 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-4), [part-0002.jsonl](decisions/part-0002.jsonl) (5-8), [part-0003.jsonl](decisions/part-0003.jsonl) (9-12), [part-0004.jsonl](decisions/part-0004.jsonl) (13-14)

### events.jsonl — 290 lines, 0.4 MB, 1 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-290)

### learning_updates.jsonl — 63 lines, 0.1 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-63)

### meta_updates.jsonl — 14 lines, 0.0 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-14)

### predictions.jsonl — 1666 lines, 1.9 MB, 3 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-794), [part-0002.jsonl](predictions/part-0002.jsonl) (795-1591), [part-0003.jsonl](predictions/part-0003.jsonl) (1592-1666)

### obstacles.jsonl — 5 lines, 0.0 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-5)

Not written by this run: experiments.jsonl.

## Decisions

Reasoning finished: samples whose reasoning concluded within the budget, of those drawn.

| # | time (UTC) | selection mode | chosen operation | reasoning finished | record |
|---|---|---|---|---|---|
| 1 | 2026-12-04 04:37:59 | experiment | `web.search` | 0/4 | [part 0001](decisions/part-0001.jsonl) |
| 2 | 2026-12-04 04:42:23 | ordinary | `discord.get_member_events` | 0/4 | [part 0001](decisions/part-0001.jsonl) |
| 3 | 2026-12-04 04:46:23 | ordinary | `discord.list_channels` | 1/4 | [part 0001](decisions/part-0001.jsonl) |
| 4 | 2026-12-04 04:49:35 | ordinary | `browser.navigate` | 4/4 | [part 0001](decisions/part-0001.jsonl) |
| 5 | 2026-12-04 04:53:15 | ordinary | `account.list` | 3/4 | [part 0002](decisions/part-0002.jsonl) |
| 6 | 2026-12-04 04:57:25 | ordinary | `account.list` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 7 | 2026-12-04 05:01:35 | probe | `discord.get_guild_stats` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 8 | 2026-12-04 05:08:47 | ordinary | `web.fetch` | 3/4 | [part 0002](decisions/part-0002.jsonl) |
| 9 | 2026-12-04 05:12:56 | experiment | `internal.inspect` | 0/4 | [part 0003](decisions/part-0003.jsonl) |
| 10 | 2026-12-04 05:16:54 | experiment | `browser.open_tab` | 1/4 | [part 0003](decisions/part-0003.jsonl) |
| 11 | 2026-12-04 05:21:14 | probe | `internal.inspect` | 0/4 | [part 0003](decisions/part-0003.jsonl) |
| 12 | 2026-12-04 05:25:28 | experiment | `internal.inspect` | 0/4 | [part 0003](decisions/part-0003.jsonl) |
| 13 | 2026-12-04 05:29:04 | experiment | `discord.list_invites` | 2/4 | [part 0004](decisions/part-0004.jsonl) |
| 14 | 2026-12-04 05:33:44 | ordinary | `discord.get_member_events` | 1/4 | [part 0004](decisions/part-0004.jsonl) |
