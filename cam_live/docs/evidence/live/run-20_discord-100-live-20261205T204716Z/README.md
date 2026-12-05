# CAM Live run 20: `discord-100-live-20261205T204716Z`

CAM's own recorded logs of live run 20 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 14 lines, 2.3 MB, 3 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-7), [part-0002.jsonl](decisions/part-0002.jsonl) (8-11), [part-0003.jsonl](decisions/part-0003.jsonl) (12-14)

### events.jsonl — 290 lines, 0.4 MB, 1 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-290)

### learning_updates.jsonl — 62 lines, 0.1 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-62)

### meta_updates.jsonl — 14 lines, 0.0 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-14)

### predictions.jsonl — 1247 lines, 1.4 MB, 2 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-809), [part-0002.jsonl](predictions/part-0002.jsonl) (810-1247)

Not written by this run: experiments.jsonl, obstacles.jsonl.

## Decisions

Reasoning finished: samples whose reasoning concluded within the budget, of those drawn.

| # | time (UTC) | selection mode | chosen operation | reasoning finished | record |
|---|---|---|---|---|---|
| 1 | 2026-12-05 20:52:57 | experiment | `discord.get_guild_settings` | 3/4 | [part 0001](decisions/part-0001.jsonl) |
| 2 | 2026-12-05 20:54:01 | ordinary | `discord.get_member_events` | 0/0 | [part 0001](decisions/part-0001.jsonl) |
| 3 | 2026-12-05 20:54:38 | ordinary | `discord.list_channels` | 0/0 | [part 0001](decisions/part-0001.jsonl) |
| 4 | 2026-12-05 20:55:11 | ordinary | `discord.get_guild_stats` | 0/0 | [part 0001](decisions/part-0001.jsonl) |
| 5 | 2026-12-05 21:03:26 | ordinary | `discord.create_invite` | 1/4 | [part 0001](decisions/part-0001.jsonl) |
| 6 | 2026-12-05 21:04:03 | ordinary | `sandbox.write_file` | 0/0 | [part 0001](decisions/part-0001.jsonl) |
| 7 | 2026-12-05 21:10:37 | probe | `sandbox.python` | 4/4 | [part 0001](decisions/part-0001.jsonl) |
| 8 | 2026-12-05 21:15:04 | ordinary | `discord.get_audit_summary` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 9 | 2026-12-05 21:19:37 | experiment | `sandbox.read_file` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 10 | 2026-12-05 21:24:01 | experiment | `internal.inspect` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 11 | 2026-12-05 21:29:00 | probe | `sandbox.python` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 12 | 2026-12-05 21:38:22 | experiment | `browser.open_tab` | 4/4 | [part 0003](decisions/part-0003.jsonl) |
| 13 | 2026-12-05 21:42:45 | experiment | `internal.inspect` | 1/4 | [part 0003](decisions/part-0003.jsonl) |
| 14 | 2026-12-05 21:51:21 | ordinary | `internal.inspect` | 1/4 | [part 0003](decisions/part-0003.jsonl) |
