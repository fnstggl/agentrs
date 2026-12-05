# CAM Live run 19: `discord-100-live-20261205T073710Z`

CAM's own recorded logs of live run 19 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 72 lines, 11.6 MB, 15 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-6), [part-0002.jsonl](decisions/part-0002.jsonl) (7-11), [part-0003.jsonl](decisions/part-0003.jsonl) (12-17), [part-0004.jsonl](decisions/part-0004.jsonl) (18-22), [part-0005.jsonl](decisions/part-0005.jsonl) (23-27), [part-0006.jsonl](decisions/part-0006.jsonl) (28-31), [part-0007.jsonl](decisions/part-0007.jsonl) (32-37), [part-0008.jsonl](decisions/part-0008.jsonl) (38-41), [part-0009.jsonl](decisions/part-0009.jsonl) (42-45), [part-0010.jsonl](decisions/part-0010.jsonl) (46-49), [part-0011.jsonl](decisions/part-0011.jsonl) (50-54), [part-0012.jsonl](decisions/part-0012.jsonl) (55-59), [part-0013.jsonl](decisions/part-0013.jsonl) (60-64), [part-0014.jsonl](decisions/part-0014.jsonl) (65-69), [part-0015.jsonl](decisions/part-0015.jsonl) (70-72)

### events.jsonl — 1409 lines, 2.2 MB, 3 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-655), [part-0002.jsonl](events/part-0002.jsonl) (656-1265), [part-0003.jsonl](events/part-0003.jsonl) (1266-1409)

### learning_updates.jsonl — 325 lines, 0.7 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-325)

### meta_updates.jsonl — 72 lines, 0.1 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-72)

### predictions.jsonl — 6346 lines, 7.1 MB, 8 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-809), [part-0002.jsonl](predictions/part-0002.jsonl) (810-1625), [part-0003.jsonl](predictions/part-0003.jsonl) (1626-2424), [part-0004.jsonl](predictions/part-0004.jsonl) (2425-3229), [part-0005.jsonl](predictions/part-0005.jsonl) (3230-4030), [part-0006.jsonl](predictions/part-0006.jsonl) (4031-4831), [part-0007.jsonl](predictions/part-0007.jsonl) (4832-5641), [part-0008.jsonl](predictions/part-0008.jsonl) (5642-6346)

### obstacles.jsonl — 62 lines, 0.1 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-62)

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
| 19 | 2026-12-05 08:19:55 | ordinary | `discord.get_guild_stats` | 0/0 | [part 0004](decisions/part-0004.jsonl) |
| 20 | 2026-12-05 08:23:47 | experiment | `wait` | 4/4 | [part 0004](decisions/part-0004.jsonl) |
| 21 | 2026-12-05 08:27:09 | ordinary | `discord.list_channels` | 1/4 | [part 0004](decisions/part-0004.jsonl) |
| 22 | 2026-12-05 08:28:17 | ordinary | `discord.get_member_events` | 0/0 | [part 0004](decisions/part-0004.jsonl) |
| 23 | 2026-12-05 08:32:28 | experiment | `discord.listen_events` | 3/4 | [part 0005](decisions/part-0005.jsonl) |
| 24 | 2026-12-05 08:36:13 | ordinary | `internal.inspect` | 1/4 | [part 0005](decisions/part-0005.jsonl) |
| 25 | 2026-12-05 08:37:02 | probe | `web.fetch` | 0/0 | [part 0005](decisions/part-0005.jsonl) |
| 26 | 2026-12-05 08:39:29 | probe | `internal.inspect` | 4/4 | [part 0005](decisions/part-0005.jsonl) |
| 27 | 2026-12-05 08:43:50 | experiment | `discord.list_events` | 1/4 | [part 0005](decisions/part-0005.jsonl) |
| 28 | 2026-12-05 08:47:25 | experiment | `account.list` | 0/4 | [part 0006](decisions/part-0006.jsonl) |
| 29 | 2026-12-05 08:50:23 | ordinary | `sandbox.list_files` | 4/4 | [part 0006](decisions/part-0006.jsonl) |
| 30 | 2026-12-05 08:54:47 | experiment | `browser.open_tab` | 4/4 | [part 0006](decisions/part-0006.jsonl) |
| 31 | 2026-12-05 08:58:57 | experiment | `browser.close_tab` | 1/4 | [part 0006](decisions/part-0006.jsonl) |
| 32 | 2026-12-05 09:01:44 | ordinary | `publish.draft` | 4/4 | [part 0007](decisions/part-0007.jsonl) |
| 33 | 2026-12-05 09:02:42 | experiment | `browser.wait_for` | 4/4 | [part 0007](decisions/part-0007.jsonl) |
| 34 | 2026-12-05 09:06:47 | experiment | `discord.get_guild_stats` | 0/4 | [part 0007](decisions/part-0007.jsonl) |
| 35 | 2026-12-05 09:07:59 | experiment | `discord.list_channels` | 0/0 | [part 0007](decisions/part-0007.jsonl) |
| 36 | 2026-12-05 09:08:38 | probe | `discord.get_member_events` | 0/0 | [part 0007](decisions/part-0007.jsonl) |
| 37 | 2026-12-05 09:09:17 | ordinary | `discord.get_guild_settings` | 0/0 | [part 0007](decisions/part-0007.jsonl) |
| 38 | 2026-12-05 09:13:33 | probe | `internal.inspect` | 1/4 | [part 0008](decisions/part-0008.jsonl) |
| 39 | 2026-12-05 09:17:22 | ordinary | `discord.get_member_events` | 0/4 | [part 0008](decisions/part-0008.jsonl) |
| 40 | 2026-12-05 09:18:08 | ordinary | `discord.list_channels` | 0/0 | [part 0008](decisions/part-0008.jsonl) |
| 41 | 2026-12-05 09:22:23 | experiment | `internal.inspect` | 2/4 | [part 0008](decisions/part-0008.jsonl) |
| 42 | 2026-12-05 09:26:37 | experiment | `discord.get_member_events` | 2/4 | [part 0009](decisions/part-0009.jsonl) |
| 43 | 2026-12-05 09:28:51 | experiment | `internal.inspect` | 4/4 | [part 0009](decisions/part-0009.jsonl) |
| 44 | 2026-12-05 09:32:52 | ordinary | `discord.list_invites` | 3/4 | [part 0009](decisions/part-0009.jsonl) |
| 45 | 2026-12-05 09:34:14 | ordinary | `web.fetch` | 0/0 | [part 0009](decisions/part-0009.jsonl) |
| 46 | 2026-12-05 09:37:22 | ordinary | `discord.get_member_events` | 4/4 | [part 0010](decisions/part-0010.jsonl) |
| 47 | 2026-12-05 09:39:03 | probe | `browser.navigate` | 4/4 | [part 0010](decisions/part-0010.jsonl) |
| 48 | 2026-12-05 09:41:34 | ordinary | `internal.inspect` | 4/4 | [part 0010](decisions/part-0010.jsonl) |
| 49 | 2026-12-05 09:45:47 | experiment | `browser.wait_for` | 1/4 | [part 0010](decisions/part-0010.jsonl) |
| 50 | 2026-12-05 09:50:23 | ordinary | `browser.navigate` | 1/4 | [part 0011](decisions/part-0011.jsonl) |
| 51 | 2026-12-05 09:54:37 | ordinary | `web.fetch` | 4/4 | [part 0011](decisions/part-0011.jsonl) |
| 52 | 2026-12-05 09:55:56 | ordinary | `web.fetch` | 0/0 | [part 0011](decisions/part-0011.jsonl) |
| 53 | 2026-12-05 09:59:11 | experiment | `web.fetch` | 4/4 | [part 0011](decisions/part-0011.jsonl) |
| 54 | 2026-12-05 10:00:38 | ordinary | `web.fetch` | 0/0 | [part 0011](decisions/part-0011.jsonl) |
| 55 | 2026-12-05 10:04:53 | experiment | `internal.inspect` | 3/4 | [part 0012](decisions/part-0012.jsonl) |
| 56 | 2026-12-05 10:09:02 | ordinary | `browser.navigate` | 2/4 | [part 0012](decisions/part-0012.jsonl) |
| 57 | 2026-12-05 10:11:04 | ordinary | `browser.fill` | 4/4 | [part 0012](decisions/part-0012.jsonl) |
| 58 | 2026-12-05 10:12:19 | ordinary | `browser.fill` | 0/0 | [part 0012](decisions/part-0012.jsonl) |
| 59 | 2026-12-05 10:13:42 | ordinary | `browser.click` | 4/4 | [part 0012](decisions/part-0012.jsonl) |
| 60 | 2026-12-05 10:17:44 | probe | `internal.inspect` | 3/4 | [part 0013](decisions/part-0013.jsonl) |
| 61 | 2026-12-05 10:21:51 | ordinary | `web.fetch` | 2/4 | [part 0013](decisions/part-0013.jsonl) |
| 62 | 2026-12-05 10:23:38 | experiment | `discord.get_permissions` | 4/4 | [part 0013](decisions/part-0013.jsonl) |
| 63 | 2026-12-05 10:27:51 | experiment | `discord.get_guild_stats` | 3/4 | [part 0013](decisions/part-0013.jsonl) |
| 64 | 2026-12-05 10:29:11 | experiment | `discord.list_channels` | 0/0 | [part 0013](decisions/part-0013.jsonl) |
| 65 | 2026-12-05 10:30:20 | ordinary | `discord.list_invites` | 0/0 | [part 0014](decisions/part-0014.jsonl) |
| 66 | 2026-12-05 10:33:11 | probe | `browser.open_tab` | 4/4 | [part 0014](decisions/part-0014.jsonl) |
| 67 | 2026-12-05 10:37:07 | probe | `browser.open_tab` | 3/4 | [part 0014](decisions/part-0014.jsonl) |
| 68 | 2026-12-05 10:39:52 | experiment | `browser.open_tab` | 4/4 | [part 0014](decisions/part-0014.jsonl) |
| 69 | 2026-12-05 10:44:11 | experiment | `internal.inspect` | 3/4 | [part 0014](decisions/part-0014.jsonl) |
| 70 | 2026-12-05 10:48:23 | experiment | `discord.listen_events` | 4/4 | [part 0015](decisions/part-0015.jsonl) |
| 71 | 2026-12-05 10:52:35 | ordinary | `web.fetch` | 2/4 | [part 0015](decisions/part-0015.jsonl) |
| 72 | 2026-12-05 10:55:46 | ordinary | `discord.get_member_events` | 4/4 | [part 0015](decisions/part-0015.jsonl) |
