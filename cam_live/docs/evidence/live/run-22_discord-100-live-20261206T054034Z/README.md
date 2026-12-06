# CAM Live run 22: `discord-100-live-20261206T054034Z`

CAM's own recorded logs of live run 22 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 10 lines, 1.3 MB, 2 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-7), [part-0002.jsonl](decisions/part-0002.jsonl) (8-10)

### events.jsonl — 208 lines, 0.3 MB, 1 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-208)

### learning_updates.jsonl — 42 lines, 0.1 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-42)

### meta_updates.jsonl — 10 lines, 0.0 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-10)

### predictions.jsonl — 665 lines, 0.7 MB, 1 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-665)

### obstacles.jsonl — 4 lines, 0.0 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-4)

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
