# CAM Live run 22: `discord-100-live-20261206T054034Z`

CAM's own recorded logs of live run 22 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 16 lines, 2.4 MB, 3 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-7), [part-0002.jsonl](decisions/part-0002.jsonl) (8-11), [part-0003.jsonl](decisions/part-0003.jsonl) (12-16)

### events.jsonl — 328 lines, 0.4 MB, 1 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-328)

### learning_updates.jsonl — 64 lines, 0.1 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-64)

### meta_updates.jsonl — 15 lines, 0.0 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-15)

### predictions.jsonl — 1267 lines, 1.4 MB, 2 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-813), [part-0002.jsonl](predictions/part-0002.jsonl) (814-1267)

### obstacles.jsonl — 13 lines, 0.0 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-13)

Not written by this run: experiments.jsonl.

## Decisions

Reasoning finished: samples whose reasoning concluded within the budget, of those drawn.

| # | time (UTC) | selection mode | chosen operation | reasoning finished | record |
|---|---|---|---|---|---|
| 1 | 2026-12-06 05:49:07 | experiment | `web.fetch` | 2/4 | [part 0001](decisions/part-0001.jsonl) |
| 2 | 2026-12-06 05:55:36 | ordinary | `discord.get_guild_stats` | 1/4 | [part 0001](decisions/part-0001.jsonl) |
| 3 | 2026-12-06 05:56:18 | ordinary | `discord.list_channels` | 0/0 | [part 0001](decisions/part-0001.jsonl) |
| 4 | 2026-12-06 05:57:04 | ordinary | `discord.list_invites` | 0/0 | [part 0001](decisions/part-0001.jsonl) |
| 5 | 2026-12-06 05:57:47 | ordinary | `web.search` | 0/0 | [part 0001](decisions/part-0001.jsonl) |
| 6 | 2026-12-06 06:07:08 | ordinary | `internal.request_operator` | 1/4 | [part 0001](decisions/part-0001.jsonl) |
| 7 | 2026-12-06 06:07:50 | probe | `sandbox.write_file` | 0/0 | [part 0001](decisions/part-0001.jsonl) |
| 8 | 2026-12-06 06:17:23 | ordinary | `sandbox.write_file` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 9 | 2026-12-06 06:18:48 | experiment | `discord.create_invite` | 0/0 | [part 0002](decisions/part-0002.jsonl) |
| 10 | 2026-12-06 06:25:01 | experiment | `sandbox.python` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 11 | 2026-12-06 06:33:00 | probe | `internal.inspect` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 12 | 2026-12-06 06:41:12 | experiment | `browser.download` | 4/4 | [part 0003](decisions/part-0003.jsonl) |
| 13 | 2026-12-06 06:49:32 | experiment | `browser.navigate` | 4/4 | [part 0003](decisions/part-0003.jsonl) |
| 14 | 2026-12-06 06:53:44 | ordinary | `sandbox.read_file` | 4/4 | [part 0003](decisions/part-0003.jsonl) |
| 15 | 2026-12-06 06:54:18 | ordinary | `account.list` | 0/0 | [part 0003](decisions/part-0003.jsonl) |
| 16 | 2026-12-06 06:58:14 | ordinary | `sandbox.list_files` | 4/4 | [part 0003](decisions/part-0003.jsonl) |
