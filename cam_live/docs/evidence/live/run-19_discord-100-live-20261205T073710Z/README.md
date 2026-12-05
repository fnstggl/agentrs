# CAM Live run 19: `discord-100-live-20261205T073710Z`

CAM's own recorded logs of live run 19 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 18 lines, 2.3 MB, 4 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-6), [part-0002.jsonl](decisions/part-0002.jsonl) (7-11), [part-0003.jsonl](decisions/part-0003.jsonl) (12-17), [part-0004.jsonl](decisions/part-0004.jsonl) (18-18)

### events.jsonl — 335 lines, 0.4 MB, 1 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-335)

### learning_updates.jsonl — 74 lines, 0.2 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-74)

### meta_updates.jsonl — 16 lines, 0.0 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-16)

### predictions.jsonl — 1295 lines, 1.4 MB, 2 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-809), [part-0002.jsonl](predictions/part-0002.jsonl) (810-1295)

### obstacles.jsonl — 12 lines, 0.0 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-12)

Not written by this run: experiments.jsonl.

## Decisions

Reasoning finished: samples whose reasoning concluded within the budget, of those drawn.

| # | time (UTC) | selection mode | chosen operation | reasoning finished | record |
|---|---|---|---|---|---|
| 1 | 2026-12-05 07:42:56 | experiment | `discord.get_member_events` | 3/4 | [part 0001](decisions/part-0001.jsonl) |
| 2 | 2026-12-05 07:44:22 | ordinary | `discord.get_guild_stats` | 0/0 | [part 0001](decisions/part-0001.jsonl) |
| 3 | 2026-12-05 07:45:02 | ordinary | `discord.list_channels` | 0/0 | [part 0001](decisions/part-0001.jsonl) |
| 4 | 2026-12-05 07:45:39 | ordinary | `web.fetch` | 0/0 | [part 0001](decisions/part-0001.jsonl) |
| 5 | 2026-12-05 07:49:14 | ordinary | `web.fetch` | 4/4 | [part 0001](decisions/part-0001.jsonl) |
| 6 | 2026-12-05 07:50:58 | ordinary | `discord.create_invite` | 4/4 | [part 0001](decisions/part-0001.jsonl) |
| 7 | 2026-12-05 07:54:51 | probe | `internal.inspect` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 8 | 2026-12-05 07:59:07 | ordinary | `discord.get_member_events` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 9 | 2026-12-05 07:59:55 | experiment | `discord.get_guild_stats` | 0/0 | [part 0002](decisions/part-0002.jsonl) |
| 10 | 2026-12-05 08:00:34 | experiment | `discord.list_invites` | 0/0 | [part 0002](decisions/part-0002.jsonl) |
| 11 | 2026-12-05 08:03:10 | probe | `wait` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 12 | 2026-12-05 08:06:39 | experiment | `browser.scroll` | 1/4 | [part 0003](decisions/part-0003.jsonl) |
| 13 | 2026-12-05 08:10:31 | experiment | `web.search` | 1/4 | [part 0003](decisions/part-0003.jsonl) |
| 14 | 2026-12-05 08:11:21 | ordinary | `web.search` | 0/0 | [part 0003](decisions/part-0003.jsonl) |
| 15 | 2026-12-05 08:14:17 | ordinary | `sandbox.list_files` | 4/4 | [part 0003](decisions/part-0003.jsonl) |
| 16 | 2026-12-05 08:15:22 | ordinary | `publish.status` | 0/0 | [part 0003](decisions/part-0003.jsonl) |
| 17 | 2026-12-05 08:15:59 | experiment | `web.fetch` | 0/0 | [part 0003](decisions/part-0003.jsonl) |
| 18 | 2026-12-05 08:19:00 | probe | `discord.get_member_events` | 4/4 | [part 0004](decisions/part-0004.jsonl) |
