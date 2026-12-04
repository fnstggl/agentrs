# CAM Live run 14: `discord-100-live-20261203T200151Z`

CAM's own recorded logs of live run 14 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 60 lines, 13.3 MB, 16 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-4), [part-0002.jsonl](decisions/part-0002.jsonl) (5-8), [part-0003.jsonl](decisions/part-0003.jsonl) (9-12), [part-0004.jsonl](decisions/part-0004.jsonl) (13-16), [part-0005.jsonl](decisions/part-0005.jsonl) (17-20), [part-0006.jsonl](decisions/part-0006.jsonl) (21-24), [part-0007.jsonl](decisions/part-0007.jsonl) (25-28), [part-0008.jsonl](decisions/part-0008.jsonl) (29-32), [part-0009.jsonl](decisions/part-0009.jsonl) (33-36), [part-0010.jsonl](decisions/part-0010.jsonl) (37-40), [part-0011.jsonl](decisions/part-0011.jsonl) (41-43), [part-0012.jsonl](decisions/part-0012.jsonl) (44-47), [part-0013.jsonl](decisions/part-0013.jsonl) (48-50), [part-0014.jsonl](decisions/part-0014.jsonl) (51-53), [part-0015.jsonl](decisions/part-0015.jsonl) (54-57), [part-0016.jsonl](decisions/part-0016.jsonl) (58-60)

### events.jsonl — 1225 lines, 1.9 MB, 3 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-548), [part-0002.jsonl](events/part-0002.jsonl) (549-1149), [part-0003.jsonl](events/part-0003.jsonl) (1150-1225)

### learning_updates.jsonl — 280 lines, 0.6 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-280)

### meta_updates.jsonl — 61 lines, 0.1 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-61)

### predictions.jsonl — 7133 lines, 8.1 MB, 9 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-795), [part-0002.jsonl](predictions/part-0002.jsonl) (796-1592), [part-0003.jsonl](predictions/part-0003.jsonl) (1593-2390), [part-0004.jsonl](predictions/part-0004.jsonl) (2391-3181), [part-0005.jsonl](predictions/part-0005.jsonl) (3182-3979), [part-0006.jsonl](predictions/part-0006.jsonl) (3980-4776), [part-0007.jsonl](predictions/part-0007.jsonl) (4777-5570), [part-0008.jsonl](predictions/part-0008.jsonl) (5571-6369), [part-0009.jsonl](predictions/part-0009.jsonl) (6370-7133)

### obstacles.jsonl — 62 lines, 0.1 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-62)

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
| 19 | 2026-12-03 21:06:02 | ordinary | `browser.navigate` | 4/4 | [part 0005](decisions/part-0005.jsonl) |
| 20 | 2026-12-03 21:09:50 | experiment | `browser.navigate` | 0/4 | [part 0005](decisions/part-0005.jsonl) |
| 21 | 2026-12-03 21:13:09 | ordinary | `internal.inspect` | 4/4 | [part 0006](decisions/part-0006.jsonl) |
| 22 | 2026-12-03 21:16:04 | ordinary | `internal.inspect` | 1/4 | [part 0006](decisions/part-0006.jsonl) |
| 23 | 2026-12-03 21:20:00 | experiment | `browser.open_tab` | 2/4 | [part 0006](decisions/part-0006.jsonl) |
| 24 | 2026-12-03 21:24:16 | ordinary | `web.fetch` | 2/4 | [part 0006](decisions/part-0006.jsonl) |
| 25 | 2026-12-03 21:28:06 | probe | `discord.list_channels` | 3/4 | [part 0007](decisions/part-0007.jsonl) |
| 26 | 2026-12-03 21:32:11 | probe | `sandbox.shell` | 2/4 | [part 0007](decisions/part-0007.jsonl) |
| 27 | 2026-12-03 21:36:09 | experiment | `browser.inspect` | 2/4 | [part 0007](decisions/part-0007.jsonl) |
| 28 | 2026-12-03 21:39:40 | experiment | `discord.get_audit_summary` | 2/4 | [part 0007](decisions/part-0007.jsonl) |
| 29 | 2026-12-03 21:43:36 | ordinary | `discord.get_guild_stats` | 1/4 | [part 0008](decisions/part-0008.jsonl) |
| 30 | 2026-12-03 21:48:07 | experiment | `internal.request_operator` | 1/4 | [part 0008](decisions/part-0008.jsonl) |
| 31 | 2026-12-03 21:52:07 | experiment | `web.search` | 4/4 | [part 0008](decisions/part-0008.jsonl) |
| 32 | 2026-12-03 21:56:21 | ordinary | `discord.get_member_events` | 2/4 | [part 0008](decisions/part-0008.jsonl) |
| 33 | 2026-12-03 22:00:41 | experiment | `browser.open_tab` | 3/4 | [part 0009](decisions/part-0009.jsonl) |
| 34 | 2026-12-03 22:04:28 | experiment | `browser.navigate` | 3/4 | [part 0009](decisions/part-0009.jsonl) |
| 35 | 2026-12-03 22:08:10 | experiment | `account.list` | 4/4 | [part 0009](decisions/part-0009.jsonl) |
| 36 | 2026-12-03 22:10:46 | probe | `web.fetch` | 4/4 | [part 0009](decisions/part-0009.jsonl) |
| 37 | 2026-12-03 22:17:15 | ordinary | `discord.get_guild_stats` | 3/4 | [part 0010](decisions/part-0010.jsonl) |
| 38 | 2026-12-03 22:20:57 | probe | `internal.inspect` | 0/4 | [part 0010](decisions/part-0010.jsonl) |
| 39 | 2026-12-03 22:24:15 | ordinary | `discord.get_member_events` | 2/4 | [part 0010](decisions/part-0010.jsonl) |
| 40 | 2026-12-03 22:27:36 | ordinary | `sandbox.list_files` | 1/4 | [part 0010](decisions/part-0010.jsonl) |
| 41 | 2026-12-03 22:30:52 | experiment | `discord.get_member_events` | 0/4 | [part 0011](decisions/part-0011.jsonl) |
| 42 | 2026-12-03 22:34:09 | experiment | `account.list` | 0/4 | [part 0011](decisions/part-0011.jsonl) |
| 43 | 2026-12-03 22:37:49 | experiment | `browser.navigate` | 0/4 | [part 0011](decisions/part-0011.jsonl) |
| 44 | 2026-12-03 22:41:14 | ordinary | `web.search` | 1/4 | [part 0012](decisions/part-0012.jsonl) |
| 45 | 2026-12-03 22:44:56 | ordinary | `discord.get_guild_stats` | 3/4 | [part 0012](decisions/part-0012.jsonl) |
| 46 | 2026-12-03 22:49:10 | ordinary | `discord.list_channels` | 2/4 | [part 0012](decisions/part-0012.jsonl) |
| 47 | 2026-12-03 22:52:44 | probe | `web.fetch` | 1/4 | [part 0012](decisions/part-0012.jsonl) |
| 48 | 2026-12-03 22:55:48 | ordinary | `discord.get_member_events` | 3/4 | [part 0013](decisions/part-0013.jsonl) |
| 49 | 2026-12-03 23:01:46 | recovery | `internal.inspect` | 1/4 | [part 0013](decisions/part-0013.jsonl) |
| 50 | 2026-12-03 23:05:35 | ordinary | `account.create_credential` | 0/4 | [part 0013](decisions/part-0013.jsonl) |
| 51 | 2026-12-03 23:09:21 | ordinary | `internal.request_operator` | 1/4 | [part 0014](decisions/part-0014.jsonl) |
| 52 | 2026-12-03 23:13:26 | experiment | `browser.inspect` | 1/4 | [part 0014](decisions/part-0014.jsonl) |
| 53 | 2026-12-03 23:17:13 | experiment | `browser.navigate` | 3/4 | [part 0014](decisions/part-0014.jsonl) |
| 54 | 2026-12-03 23:20:04 | ordinary | `browser.inspect` | 4/4 | [part 0015](decisions/part-0015.jsonl) |
| 55 | 2026-12-03 23:23:26 | experiment | `browser.wait_for` | 3/4 | [part 0015](decisions/part-0015.jsonl) |
| 56 | 2026-12-03 23:27:22 | ordinary | `browser.navigate` | 2/4 | [part 0015](decisions/part-0015.jsonl) |
| 57 | 2026-12-03 23:31:48 | ordinary | `discord.get_member_events` | 3/4 | [part 0015](decisions/part-0015.jsonl) |
| 58 | 2026-12-03 23:35:42 | ordinary | `web.search` | 1/4 | [part 0016](decisions/part-0016.jsonl) |
| 59 | 2026-12-03 23:40:15 | ordinary | `browser.navigate` | 1/4 | [part 0016](decisions/part-0016.jsonl) |
| 60 | 2026-12-03 23:44:48 | probe | `internal.inspect` | 3/4 | [part 0016](decisions/part-0016.jsonl) |
