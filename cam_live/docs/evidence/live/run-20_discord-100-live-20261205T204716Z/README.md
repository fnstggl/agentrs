# CAM Live run 20: `discord-100-live-20261205T204716Z`

CAM's own recorded logs of live run 20 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 36 lines, 6.0 MB, 8 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-7), [part-0002.jsonl](decisions/part-0002.jsonl) (8-11), [part-0003.jsonl](decisions/part-0003.jsonl) (12-14), [part-0004.jsonl](decisions/part-0004.jsonl) (15-19), [part-0005.jsonl](decisions/part-0005.jsonl) (20-24), [part-0006.jsonl](decisions/part-0006.jsonl) (25-29), [part-0007.jsonl](decisions/part-0007.jsonl) (30-34), [part-0008.jsonl](decisions/part-0008.jsonl) (35-36)

### events.jsonl — 741 lines, 1.1 MB, 2 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-577), [part-0002.jsonl](events/part-0002.jsonl) (578-741)

### learning_updates.jsonl — 161 lines, 0.3 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-161)

### meta_updates.jsonl — 36 lines, 0.0 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-36)

### predictions.jsonl — 3340 lines, 3.7 MB, 5 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-809), [part-0002.jsonl](predictions/part-0002.jsonl) (810-1607), [part-0003.jsonl](predictions/part-0003.jsonl) (1608-2409), [part-0004.jsonl](predictions/part-0004.jsonl) (2410-3214), [part-0005.jsonl](predictions/part-0005.jsonl) (3215-3340)

### obstacles.jsonl — 18 lines, 0.0 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-18)

Not written by this run: experiments.jsonl.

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
| 15 | 2026-12-05 21:59:15 | ordinary | `discord.list_channels` | 3/4 | [part 0004](decisions/part-0004.jsonl) |
| 16 | 2026-12-05 22:00:09 | ordinary | `sandbox.write_file` | 0/0 | [part 0004](decisions/part-0004.jsonl) |
| 17 | 2026-12-05 22:04:11 | experiment | `browser.open_tab` | 3/4 | [part 0004](decisions/part-0004.jsonl) |
| 18 | 2026-12-05 22:05:18 | probe | `browser.inspect` | 4/4 | [part 0004](decisions/part-0004.jsonl) |
| 19 | 2026-12-05 22:09:39 | ordinary | `browser.inspect` | 4/4 | [part 0004](decisions/part-0004.jsonl) |
| 20 | 2026-12-05 22:13:35 | experiment | `web.fetch` | 4/4 | [part 0005](decisions/part-0005.jsonl) |
| 21 | 2026-12-05 22:17:18 | ordinary | `browser.navigate` | 4/4 | [part 0005](decisions/part-0005.jsonl) |
| 22 | 2026-12-05 22:19:31 | ordinary | `browser.open_tab` | 4/4 | [part 0005](decisions/part-0005.jsonl) |
| 23 | 2026-12-05 22:21:48 | experiment | `browser.open_tab` | 4/4 | [part 0005](decisions/part-0005.jsonl) |
| 24 | 2026-12-05 22:22:27 | ordinary | `web.fetch` | 0/0 | [part 0005](decisions/part-0005.jsonl) |
| 25 | 2026-12-05 22:26:31 | probe | `web.fetch` | 0/4 | [part 0006](decisions/part-0006.jsonl) |
| 26 | 2026-12-05 22:31:28 | probe | `internal.inspect` | 1/4 | [part 0006](decisions/part-0006.jsonl) |
| 27 | 2026-12-05 22:32:00 | experiment | `discord.get_member_events` | 0/0 | [part 0006](decisions/part-0006.jsonl) |
| 28 | 2026-12-05 22:35:48 | experiment | `internal.inspect` | 2/4 | [part 0006](decisions/part-0006.jsonl) |
| 29 | 2026-12-05 22:37:24 | ordinary | `internal.inspect` | 4/4 | [part 0006](decisions/part-0006.jsonl) |
| 30 | 2026-12-05 22:38:47 | experiment | `discord.get_permissions` | 4/4 | [part 0007](decisions/part-0007.jsonl) |
| 31 | 2026-12-05 22:40:14 | experiment | `discord.list_channels` | 4/4 | [part 0007](decisions/part-0007.jsonl) |
| 32 | 2026-12-05 22:44:43 | ordinary | `sandbox.list_files` | 3/4 | [part 0007](decisions/part-0007.jsonl) |
| 33 | 2026-12-05 22:46:02 | experiment | `discord.create_channel` | 0/0 | [part 0007](decisions/part-0007.jsonl) |
| 34 | 2026-12-05 22:48:38 | experiment | `web.fetch` | 4/4 | [part 0007](decisions/part-0007.jsonl) |
| 35 | 2026-12-05 22:52:31 | experiment | `sandbox.read_file` | 2/4 | [part 0008](decisions/part-0008.jsonl) |
| 36 | 2026-12-05 22:53:29 | probe | `discord.list_invites` | 0/0 | [part 0008](decisions/part-0008.jsonl) |
