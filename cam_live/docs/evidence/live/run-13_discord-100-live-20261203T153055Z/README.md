# CAM Live run 13: `discord-100-live-20261203T153055Z`

CAM's own recorded logs of live run 13 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 72 lines, 16.0 MB, 20 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-4), [part-0002.jsonl](decisions/part-0002.jsonl) (5-8), [part-0003.jsonl](decisions/part-0003.jsonl) (9-12), [part-0004.jsonl](decisions/part-0004.jsonl) (13-16), [part-0005.jsonl](decisions/part-0005.jsonl) (17-20), [part-0006.jsonl](decisions/part-0006.jsonl) (21-24), [part-0007.jsonl](decisions/part-0007.jsonl) (25-28), [part-0008.jsonl](decisions/part-0008.jsonl) (29-32), [part-0009.jsonl](decisions/part-0009.jsonl) (33-36), [part-0010.jsonl](decisions/part-0010.jsonl) (37-40), [part-0011.jsonl](decisions/part-0011.jsonl) (41-43), [part-0012.jsonl](decisions/part-0012.jsonl) (44-47), [part-0013.jsonl](decisions/part-0013.jsonl) (48-51), [part-0014.jsonl](decisions/part-0014.jsonl) (52-54), [part-0015.jsonl](decisions/part-0015.jsonl) (55-57), [part-0016.jsonl](decisions/part-0016.jsonl) (58-61), [part-0017.jsonl](decisions/part-0017.jsonl) (62-65), [part-0018.jsonl](decisions/part-0018.jsonl) (66-68), [part-0019.jsonl](decisions/part-0019.jsonl) (69-71), [part-0020.jsonl](decisions/part-0020.jsonl) (72-72)

### events.jsonl — 1489 lines, 2.0 MB, 3 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-702), [part-0002.jsonl](events/part-0002.jsonl) (703-1339), [part-0003.jsonl](events/part-0003.jsonl) (1340-1489)

### learning_updates.jsonl — 332 lines, 0.7 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-332)

### meta_updates.jsonl — 73 lines, 0.1 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-73)

### predictions.jsonl — 8568 lines, 9.7 MB, 11 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-795), [part-0002.jsonl](predictions/part-0002.jsonl) (796-1593), [part-0003.jsonl](predictions/part-0003.jsonl) (1594-2391), [part-0004.jsonl](predictions/part-0004.jsonl) (2392-3186), [part-0005.jsonl](predictions/part-0005.jsonl) (3187-3984), [part-0006.jsonl](predictions/part-0006.jsonl) (3985-4782), [part-0007.jsonl](predictions/part-0007.jsonl) (4783-5576), [part-0008.jsonl](predictions/part-0008.jsonl) (5577-6374), [part-0009.jsonl](predictions/part-0009.jsonl) (6375-7172), [part-0010.jsonl](predictions/part-0010.jsonl) (7173-7969), [part-0011.jsonl](predictions/part-0011.jsonl) (7970-8568)

### obstacles.jsonl — 87 lines, 0.1 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-87)

Not written by this run: experiments.jsonl.

## Decisions

Reasoning finished: samples whose reasoning concluded within the budget, of those drawn.

| # | time (UTC) | selection mode | chosen operation | reasoning finished | record |
|---|---|---|---|---|---|
| 1 | 2026-12-03 15:34:20 | ordinary | `discord.list_channels` | 4/4 | [part 0001](decisions/part-0001.jsonl) |
| 2 | 2026-12-03 15:38:28 | ordinary | `sandbox.list_files` | 2/4 | [part 0001](decisions/part-0001.jsonl) |
| 3 | 2026-12-03 15:42:07 | ordinary | `web.fetch` | 0/4 | [part 0001](decisions/part-0001.jsonl) |
| 4 | 2026-12-03 15:45:45 | ordinary | `discord.get_guild_stats` | 2/4 | [part 0001](decisions/part-0001.jsonl) |
| 5 | 2026-12-03 15:49:33 | ordinary | `discord.get_guild_settings` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 6 | 2026-12-03 15:53:09 | ordinary | `web.search` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 7 | 2026-12-03 15:57:06 | ordinary | `browser.navigate` | 1/4 | [part 0002](decisions/part-0002.jsonl) |
| 8 | 2026-12-03 16:00:25 | ordinary | `browser.navigate` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 9 | 2026-12-03 16:04:17 | ordinary | `discord.create_invite` | 0/4 | [part 0003](decisions/part-0003.jsonl) |
| 10 | 2026-12-03 16:08:22 | experiment | `web.fetch` | 2/4 | [part 0003](decisions/part-0003.jsonl) |
| 11 | 2026-12-03 16:12:08 | experiment | `account.list` | 2/4 | [part 0003](decisions/part-0003.jsonl) |
| 12 | 2026-12-03 16:15:41 | experiment | `account.list` | 2/4 | [part 0003](decisions/part-0003.jsonl) |
| 13 | 2026-12-03 16:18:29 | probe | `account.list` | 4/4 | [part 0004](decisions/part-0004.jsonl) |
| 14 | 2026-12-03 16:22:10 | ordinary | `discord.get_guild_stats` | 3/4 | [part 0004](decisions/part-0004.jsonl) |
| 15 | 2026-12-03 16:25:42 | ordinary | `sandbox.list_files` | 1/4 | [part 0004](decisions/part-0004.jsonl) |
| 16 | 2026-12-03 16:29:04 | experiment | `browser.inspect` | 2/4 | [part 0004](decisions/part-0004.jsonl) |
| 17 | 2026-12-03 16:33:23 | ordinary | `discord.list_invites` | 3/4 | [part 0005](decisions/part-0005.jsonl) |
| 18 | 2026-12-03 16:37:44 | ordinary | `discord.list_channels` | 3/4 | [part 0005](decisions/part-0005.jsonl) |
| 19 | 2026-12-03 16:41:21 | ordinary | `browser.navigate` | 3/4 | [part 0005](decisions/part-0005.jsonl) |
| 20 | 2026-12-03 16:45:13 | experiment | `browser.scroll` | 2/4 | [part 0005](decisions/part-0005.jsonl) |
| 21 | 2026-12-03 16:48:42 | probe | `browser.navigate` | 2/4 | [part 0006](decisions/part-0006.jsonl) |
| 22 | 2026-12-03 16:51:55 | ordinary | `web.fetch` | 1/4 | [part 0006](decisions/part-0006.jsonl) |
| 23 | 2026-12-03 16:55:20 | ordinary | `web.fetch` | 2/4 | [part 0006](decisions/part-0006.jsonl) |
| 24 | 2026-12-03 16:59:08 | ordinary | `web.fetch` | 3/4 | [part 0006](decisions/part-0006.jsonl) |
| 25 | 2026-12-03 17:02:46 | experiment | `browser.navigate` | 0/4 | [part 0007](decisions/part-0007.jsonl) |
| 26 | 2026-12-03 17:06:27 | ordinary | `sandbox.list_files` | 2/4 | [part 0007](decisions/part-0007.jsonl) |
| 27 | 2026-12-03 17:10:16 | ordinary | `sandbox.list_files` | 2/4 | [part 0007](decisions/part-0007.jsonl) |
| 28 | 2026-12-03 17:14:01 | probe | `discord.get_guild_stats` | 2/4 | [part 0007](decisions/part-0007.jsonl) |
| 29 | 2026-12-03 17:18:03 | recovery | `web.search` | 2/4 | [part 0008](decisions/part-0008.jsonl) |
| 30 | 2026-12-03 17:22:14 | experiment | `browser.download` | 2/4 | [part 0008](decisions/part-0008.jsonl) |
| 31 | 2026-12-03 17:25:58 | ordinary | `discord.get_guild_settings` | 1/4 | [part 0008](decisions/part-0008.jsonl) |
| 32 | 2026-12-03 17:30:06 | ordinary | `discord.get_member_events` | 1/4 | [part 0008](decisions/part-0008.jsonl) |
| 33 | 2026-12-03 17:33:56 | experiment | `browser.screenshot` | 3/4 | [part 0009](decisions/part-0009.jsonl) |
| 34 | 2026-12-03 17:36:28 | ordinary | `account.list` | 4/4 | [part 0009](decisions/part-0009.jsonl) |
| 35 | 2026-12-03 17:40:00 | ordinary | `web.search` | 1/4 | [part 0009](decisions/part-0009.jsonl) |
| 36 | 2026-12-03 17:43:41 | experiment | `browser.download` | 2/4 | [part 0009](decisions/part-0009.jsonl) |
| 37 | 2026-12-03 17:47:44 | experiment | `browser.select_tab` | 2/4 | [part 0010](decisions/part-0010.jsonl) |
| 38 | 2026-12-03 17:51:04 | experiment | `discord.list_channels` | 1/4 | [part 0010](decisions/part-0010.jsonl) |
| 39 | 2026-12-03 17:54:55 | probe | `web.search` | 1/4 | [part 0010](decisions/part-0010.jsonl) |
| 40 | 2026-12-03 17:59:14 | ordinary | `web.search` | 1/4 | [part 0010](decisions/part-0010.jsonl) |
| 41 | 2026-12-03 18:03:25 | ordinary | `discord.get_member_events` | 1/4 | [part 0011](decisions/part-0011.jsonl) |
| 42 | 2026-12-03 18:07:19 | ordinary | `discord.get_guild_stats` | 2/4 | [part 0011](decisions/part-0011.jsonl) |
| 43 | 2026-12-03 18:11:13 | ordinary | `discord.get_guild_settings` | 1/4 | [part 0011](decisions/part-0011.jsonl) |
| 44 | 2026-12-03 18:15:22 | probe | `web.fetch` | 0/4 | [part 0012](decisions/part-0012.jsonl) |
| 45 | 2026-12-03 18:19:17 | ordinary | `sandbox.list_files` | 0/4 | [part 0012](decisions/part-0012.jsonl) |
| 46 | 2026-12-03 18:23:31 | experiment | `account.list` | 1/4 | [part 0012](decisions/part-0012.jsonl) |
| 47 | 2026-12-03 18:27:27 | recovery | `web.search` | 1/4 | [part 0012](decisions/part-0012.jsonl) |
| 48 | 2026-12-03 18:31:13 | probe | `web.search` | 1/4 | [part 0013](decisions/part-0013.jsonl) |
| 49 | 2026-12-03 18:35:09 | ordinary | `discord.list_channels` | 2/4 | [part 0013](decisions/part-0013.jsonl) |
| 50 | 2026-12-03 18:39:02 | ordinary | `discord.list_invites` | 2/4 | [part 0013](decisions/part-0013.jsonl) |
| 51 | 2026-12-03 18:42:40 | ordinary | `browser.navigate` | 3/4 | [part 0013](decisions/part-0013.jsonl) |
| 52 | 2026-12-03 18:46:36 | experiment | `publish.status` | 1/4 | [part 0014](decisions/part-0014.jsonl) |
| 53 | 2026-12-03 18:50:23 | ordinary | `publish.status` | 3/4 | [part 0014](decisions/part-0014.jsonl) |
| 54 | 2026-12-03 18:53:48 | experiment | `discord.get_identity` | 1/4 | [part 0014](decisions/part-0014.jsonl) |
| 55 | 2026-12-03 18:57:30 | ordinary | `web.fetch` | 2/4 | [part 0015](decisions/part-0015.jsonl) |
| 56 | 2026-12-03 19:01:17 | ordinary | `discord.get_guild_stats` | 2/4 | [part 0015](decisions/part-0015.jsonl) |
| 57 | 2026-12-03 19:04:41 | ordinary | `discord.get_member_events` | 0/4 | [part 0015](decisions/part-0015.jsonl) |
| 58 | 2026-12-03 19:08:25 | experiment | `web.search` | 1/4 | [part 0016](decisions/part-0016.jsonl) |
| 59 | 2026-12-03 19:12:24 | ordinary | `account.list` | 1/4 | [part 0016](decisions/part-0016.jsonl) |
| 60 | 2026-12-03 19:15:53 | experiment | `browser.download` | 2/4 | [part 0016](decisions/part-0016.jsonl) |
| 61 | 2026-12-03 19:19:36 | ordinary | `web.fetch` | 2/4 | [part 0016](decisions/part-0016.jsonl) |
| 62 | 2026-12-03 19:23:14 | ordinary | `discord.list_channels` | 4/4 | [part 0017](decisions/part-0017.jsonl) |
| 63 | 2026-12-03 19:27:03 | ordinary | `discord.list_invites` | 3/4 | [part 0017](decisions/part-0017.jsonl) |
| 64 | 2026-12-03 19:30:46 | ordinary | `browser.open_tab` | 1/4 | [part 0017](decisions/part-0017.jsonl) |
| 65 | 2026-12-03 19:34:55 | probe | `browser.navigate` | 4/4 | [part 0017](decisions/part-0017.jsonl) |
| 66 | 2026-12-03 19:38:17 | ordinary | `internal.inspect` | 1/4 | [part 0018](decisions/part-0018.jsonl) |
| 67 | 2026-12-03 19:41:57 | experiment | `browser.wait_for` | 1/4 | [part 0018](decisions/part-0018.jsonl) |
| 68 | 2026-12-03 19:45:53 | experiment | `browser.navigate` | 2/4 | [part 0018](decisions/part-0018.jsonl) |
| 69 | 2026-12-03 19:49:11 | experiment | `browser.navigate` | 0/4 | [part 0019](decisions/part-0019.jsonl) |
| 70 | 2026-12-03 19:52:24 | ordinary | `account.list` | 1/4 | [part 0019](decisions/part-0019.jsonl) |
| 71 | 2026-12-03 19:55:58 | ordinary | `internal.inspect` | 3/4 | [part 0019](decisions/part-0019.jsonl) |
| 72 | 2026-12-03 19:59:49 | probe | `discord.get_guild_stats` | 1/4 | [part 0020](decisions/part-0020.jsonl) |
