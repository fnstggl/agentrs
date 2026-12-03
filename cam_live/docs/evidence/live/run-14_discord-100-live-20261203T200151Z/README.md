# CAM Live run 14: `discord-100-live-20261203T200151Z`

CAM's own recorded logs of live run 14 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 18 lines, 3.9 MB, 5 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-4), [part-0002.jsonl](decisions/part-0002.jsonl) (5-8), [part-0003.jsonl](decisions/part-0003.jsonl) (9-12), [part-0004.jsonl](decisions/part-0004.jsonl) (13-16), [part-0005.jsonl](decisions/part-0005.jsonl) (17-18)

### events.jsonl — 352 lines, 0.5 MB, 1 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-352)

### learning_updates.jsonl — 80 lines, 0.2 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-80)

### meta_updates.jsonl — 18 lines, 0.0 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-18)

### predictions.jsonl — 2135 lines, 2.4 MB, 3 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-795), [part-0002.jsonl](predictions/part-0002.jsonl) (796-1592), [part-0003.jsonl](predictions/part-0003.jsonl) (1593-2135)

### obstacles.jsonl — 21 lines, 0.0 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-21)

Not written by this run: experiments.jsonl.

## Decisions

Reasoning finished: samples whose reasoning concluded within the budget, of those drawn.

| # | time (UTC) | selection mode | chosen operation | reasoning finished | record |
|---|---|---|---|---|---|
| 1 | 2026-12-03 20:07:05 | experiment | `discord.get_guild_stats` | 0/4 | [part 0001](decisions/part-0001.jsonl) |
| 2 | 2026-12-03 20:11:39 | ordinary | `discord.list_channels` | 2/4 | [part 0001](decisions/part-0001.jsonl) |
| 3 | 2026-12-03 20:15:13 | ordinary | `web.fetch` | 1/4 | [part 0001](decisions/part-0001.jsonl) |
| 4 | 2026-12-03 20:18:32 | ordinary | `web.fetch` | 0/4 | [part 0001](decisions/part-0001.jsonl) |
| 5 | 2026-12-03 20:21:51 | ordinary | `web.fetch` | 1/4 | [part 0002](decisions/part-0002.jsonl) |
| 6 | 2026-12-03 20:24:52 | ordinary | `web.search` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 7 | 2026-12-03 20:28:06 | probe | `account.list` | 0/4 | [part 0002](decisions/part-0002.jsonl) |
| 8 | 2026-12-03 20:31:25 | ordinary | `account.list` | 1/4 | [part 0002](decisions/part-0002.jsonl) |
| 9 | 2026-12-03 20:34:33 | experiment | `browser.navigate` | 3/4 | [part 0003](decisions/part-0003.jsonl) |
| 10 | 2026-12-03 20:37:33 | experiment | `browser.wait_for` | 2/4 | [part 0003](decisions/part-0003.jsonl) |
| 11 | 2026-12-03 20:40:53 | probe | `internal.inspect` | 1/4 | [part 0003](decisions/part-0003.jsonl) |
| 12 | 2026-12-03 20:44:26 | experiment | `discord.get_identity` | 2/4 | [part 0003](decisions/part-0003.jsonl) |
| 13 | 2026-12-03 20:47:27 | experiment | `email.list` | 3/4 | [part 0004](decisions/part-0004.jsonl) |
| 14 | 2026-12-03 20:50:57 | ordinary | `browser.open_tab` | 3/4 | [part 0004](decisions/part-0004.jsonl) |
| 15 | 2026-12-03 20:54:28 | ordinary | `browser.read` | 2/4 | [part 0004](decisions/part-0004.jsonl) |
| 16 | 2026-12-03 20:57:42 | ordinary | `discord.list_invites` | 4/4 | [part 0004](decisions/part-0004.jsonl) |
| 17 | 2026-12-03 21:00:18 | experiment | `web.fetch` | 4/4 | [part 0005](decisions/part-0005.jsonl) |
| 18 | 2026-12-03 21:03:35 | probe | `sandbox.list_files` | 4/4 | [part 0005](decisions/part-0005.jsonl) |
