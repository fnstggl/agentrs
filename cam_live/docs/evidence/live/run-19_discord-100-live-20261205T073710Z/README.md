# CAM Live run 19: `discord-100-live-20261205T073710Z`

CAM's own recorded logs of live run 19 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 4 lines, 0.3 MB, 1 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-4)

### events.jsonl — 84 lines, 0.1 MB, 1 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-84)

### learning_updates.jsonl — 16 lines, 0.0 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-16)

### meta_updates.jsonl — 4 lines, 0.0 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-4)

### predictions.jsonl — 161 lines, 0.2 MB, 1 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-161)

### obstacles.jsonl — 2 lines, 0.0 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-2)

Not written by this run: experiments.jsonl.

## Decisions

Reasoning finished: samples whose reasoning concluded within the budget, of those drawn.

| # | time (UTC) | selection mode | chosen operation | reasoning finished | record |
|---|---|---|---|---|---|
| 1 | 2026-12-05 07:42:56 | experiment | `discord.get_member_events` | 3/4 | [part 0001](decisions/part-0001.jsonl) |
| 2 | 2026-12-05 07:44:22 | ordinary | `discord.get_guild_stats` | 0/0 | [part 0001](decisions/part-0001.jsonl) |
| 3 | 2026-12-05 07:45:02 | ordinary | `discord.list_channels` | 0/0 | [part 0001](decisions/part-0001.jsonl) |
| 4 | 2026-12-05 07:45:39 | ordinary | `web.fetch` | 0/0 | [part 0001](decisions/part-0001.jsonl) |
