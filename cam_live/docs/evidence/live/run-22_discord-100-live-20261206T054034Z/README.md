# CAM Live run 22: `discord-100-live-20261206T054034Z`

CAM's own recorded logs of live run 22 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 5 lines, 0.5 MB, 1 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-5)

### events.jsonl — 111 lines, 0.2 MB, 1 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-111)

### learning_updates.jsonl — 20 lines, 0.0 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-20)

### meta_updates.jsonl — 5 lines, 0.0 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-5)

### predictions.jsonl — 280 lines, 0.3 MB, 1 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-280)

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
