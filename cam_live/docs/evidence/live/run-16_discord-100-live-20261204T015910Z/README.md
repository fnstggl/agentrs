# CAM Live run 16: `discord-100-live-20261204T015910Z`

CAM's own recorded logs of live run 16 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 9 lines, 2.0 MB, 3 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-4), [part-0002.jsonl](decisions/part-0002.jsonl) (5-8), [part-0003.jsonl](decisions/part-0003.jsonl) (9-9)

### events.jsonl — 189 lines, 0.3 MB, 1 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-189)

### learning_updates.jsonl — 39 lines, 0.1 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-39)

### meta_updates.jsonl — 9 lines, 0.0 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-9)

### predictions.jsonl — 1071 lines, 1.2 MB, 2 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-795), [part-0002.jsonl](predictions/part-0002.jsonl) (796-1071)

### obstacles.jsonl — 18 lines, 0.0 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-18)

Not written by this run: experiments.jsonl.

## Decisions

Reasoning finished: samples whose reasoning concluded within the budget, of those drawn.

| # | time (UTC) | selection mode | chosen operation | reasoning finished | record |
|---|---|---|---|---|---|
| 1 | 2026-12-04 02:04:37 | experiment | `discord.get_member_events` | 2/4 | [part 0001](decisions/part-0001.jsonl) |
| 2 | 2026-12-04 02:08:31 | ordinary | `web.fetch` | 1/4 | [part 0001](decisions/part-0001.jsonl) |
| 3 | 2026-12-04 02:11:54 | ordinary | `browser.navigate` | 1/4 | [part 0001](decisions/part-0001.jsonl) |
| 4 | 2026-12-04 02:15:29 | ordinary | `web.fetch` | 1/4 | [part 0001](decisions/part-0001.jsonl) |
| 5 | 2026-12-04 02:19:08 | ordinary | `discord.get_permissions` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 6 | 2026-12-04 02:22:51 | ordinary | `publish.status` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 7 | 2026-12-04 02:26:12 | probe | `internal.inspect` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 8 | 2026-12-04 02:29:33 | ordinary | `browser.navigate` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 9 | 2026-12-04 02:32:57 | experiment | `discord.list_channels` | 2/4 | [part 0003](decisions/part-0003.jsonl) |
