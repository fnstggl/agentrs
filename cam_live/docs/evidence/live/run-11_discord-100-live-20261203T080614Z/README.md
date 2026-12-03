# CAM Live run 11: `discord-100-live-20261203T080614Z`

CAM's own recorded logs of live run 11 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 60 lines, 13.1 MB, 15 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-4), [part-0002.jsonl](decisions/part-0002.jsonl) (5-8), [part-0003.jsonl](decisions/part-0003.jsonl) (9-12), [part-0004.jsonl](decisions/part-0004.jsonl) (13-16), [part-0005.jsonl](decisions/part-0005.jsonl) (17-20), [part-0006.jsonl](decisions/part-0006.jsonl) (21-24), [part-0007.jsonl](decisions/part-0007.jsonl) (25-28), [part-0008.jsonl](decisions/part-0008.jsonl) (29-32), [part-0009.jsonl](decisions/part-0009.jsonl) (33-36), [part-0010.jsonl](decisions/part-0010.jsonl) (37-40), [part-0011.jsonl](decisions/part-0011.jsonl) (41-44), [part-0012.jsonl](decisions/part-0012.jsonl) (45-48), [part-0013.jsonl](decisions/part-0013.jsonl) (49-52), [part-0014.jsonl](decisions/part-0014.jsonl) (53-56), [part-0015.jsonl](decisions/part-0015.jsonl) (57-60)

### events.jsonl — 1104 lines, 1.6 MB, 2 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-637), [part-0002.jsonl](events/part-0002.jsonl) (638-1104)

### learning_updates.jsonl — 281 lines, 0.6 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-281)

### meta_updates.jsonl — 61 lines, 0.1 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-61)

### predictions.jsonl — 7133 lines, 8.1 MB, 9 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-795), [part-0002.jsonl](predictions/part-0002.jsonl) (796-1593), [part-0003.jsonl](predictions/part-0003.jsonl) (1594-2391), [part-0004.jsonl](predictions/part-0004.jsonl) (2392-3185), [part-0005.jsonl](predictions/part-0005.jsonl) (3186-3983), [part-0006.jsonl](predictions/part-0006.jsonl) (3984-4781), [part-0007.jsonl](predictions/part-0007.jsonl) (4782-5576), [part-0008.jsonl](predictions/part-0008.jsonl) (5577-6372), [part-0009.jsonl](predictions/part-0009.jsonl) (6373-7133)

### obstacles.jsonl — 38 lines, 0.1 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-38)

Not written by this run: experiments.jsonl.

## Decisions

Reasoning finished: samples whose reasoning concluded within the budget, of those drawn.

| # | time (UTC) | selection mode | chosen operation | reasoning finished | record |
|---|---|---|---|---|---|
| 1 | 2026-12-03 08:10:20 | ordinary | `discord.get_member_events` | 4/4 | [part 0001](decisions/part-0001.jsonl) |
| 2 | 2026-12-03 08:14:17 | ordinary | `discord.get_member_events` | 4/4 | [part 0001](decisions/part-0001.jsonl) |
| 3 | 2026-12-03 08:22:28 | ordinary | `web.fetch` | 3/4 | [part 0001](decisions/part-0001.jsonl) |
| 4 | 2026-12-03 08:33:07 | ordinary | `web.search` | 1/4 | [part 0001](decisions/part-0001.jsonl) |
| 5 | 2026-12-03 08:43:44 | ordinary | `web.fetch` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 6 | 2026-12-03 08:48:07 | ordinary | `account.list` | 3/4 | [part 0002](decisions/part-0002.jsonl) |
| 7 | 2026-12-03 08:52:20 | ordinary | `discord.get_guild_settings` | 1/4 | [part 0002](decisions/part-0002.jsonl) |
| 8 | 2026-12-03 08:59:36 | ordinary | `discord.get_guild_stats` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 9 | 2026-12-03 09:03:43 | ordinary | `discord.get_guild_stats` | 2/4 | [part 0003](decisions/part-0003.jsonl) |
| 10 | 2026-12-03 09:07:29 | probe | `discord.get_guild_stats` | 3/4 | [part 0003](decisions/part-0003.jsonl) |
| 11 | 2026-12-03 09:11:35 | ordinary | `discord.get_member_events` | 4/4 | [part 0003](decisions/part-0003.jsonl) |
| 12 | 2026-12-03 09:15:19 | ordinary | `discord.get_member_events` | 3/4 | [part 0003](decisions/part-0003.jsonl) |
| 13 | 2026-12-03 09:18:44 | ordinary | `account.list` | 1/4 | [part 0004](decisions/part-0004.jsonl) |
| 14 | 2026-12-03 09:22:36 | recovery | `browser.wait_for` | 2/4 | [part 0004](decisions/part-0004.jsonl) |
| 15 | 2026-12-03 09:26:46 | recovery | `discord.list_invites` | 4/4 | [part 0004](decisions/part-0004.jsonl) |
| 16 | 2026-12-03 09:32:03 | recovery | `web.fetch` | 3/4 | [part 0004](decisions/part-0004.jsonl) |
| 17 | 2026-12-03 09:36:54 | recovery | `discord.list_channels` | 1/4 | [part 0005](decisions/part-0005.jsonl) |
| 18 | 2026-12-03 09:40:47 | ordinary | `internal.inspect` | 2/4 | [part 0005](decisions/part-0005.jsonl) |
| 19 | 2026-12-03 09:44:48 | ordinary | `internal.request_operator` | 0/4 | [part 0005](decisions/part-0005.jsonl) |
| 20 | 2026-12-03 09:51:47 | experiment | `internal.inspect` | 3/4 | [part 0005](decisions/part-0005.jsonl) |
| 21 | 2026-12-03 09:56:03 | ordinary | `account.list` | 2/4 | [part 0006](decisions/part-0006.jsonl) |
| 22 | 2026-12-03 10:00:39 | ordinary | `account.list` | 3/4 | [part 0006](decisions/part-0006.jsonl) |
| 23 | 2026-12-03 10:04:15 | ordinary | `sandbox.list_files` | 4/4 | [part 0006](decisions/part-0006.jsonl) |
| 24 | 2026-12-03 10:08:40 | experiment | `discord.list_events` | 2/4 | [part 0006](decisions/part-0006.jsonl) |
| 25 | 2026-12-03 10:15:26 | probe | `discord.get_member_events` | 2/4 | [part 0007](decisions/part-0007.jsonl) |
| 26 | 2026-12-03 10:23:32 | ordinary | `discord.get_member_events` | 2/4 | [part 0007](decisions/part-0007.jsonl) |
| 27 | 2026-12-03 10:31:36 | experiment | `discord.get_member_events` | 4/4 | [part 0007](decisions/part-0007.jsonl) |
| 28 | 2026-12-03 10:39:20 | probe | `discord.list_channels` | 3/4 | [part 0007](decisions/part-0007.jsonl) |
| 29 | 2026-12-03 10:45:53 | experiment | `browser.navigate` | 3/4 | [part 0008](decisions/part-0008.jsonl) |
| 30 | 2026-12-03 10:52:53 | recovery | `browser.open_tab` | 3/4 | [part 0008](decisions/part-0008.jsonl) |
| 31 | 2026-12-03 10:58:55 | ordinary | `internal.request_operator` | 0/4 | [part 0008](decisions/part-0008.jsonl) |
| 32 | 2026-12-03 11:08:03 | ordinary | `web.search` | 1/4 | [part 0008](decisions/part-0008.jsonl) |
| 33 | 2026-12-03 11:13:12 | ordinary | `account.create_credential` | 4/4 | [part 0009](decisions/part-0009.jsonl) |
| 34 | 2026-12-03 11:19:31 | ordinary | `sandbox.list_files` | 3/4 | [part 0009](decisions/part-0009.jsonl) |
| 35 | 2026-12-03 11:25:21 | ordinary | `account.list` | 2/4 | [part 0009](decisions/part-0009.jsonl) |
| 36 | 2026-12-03 11:30:26 | ordinary | `account.list` | 4/4 | [part 0009](decisions/part-0009.jsonl) |
| 37 | 2026-12-03 11:33:29 | ordinary | `discord.get_guild_stats` | 4/4 | [part 0010](decisions/part-0010.jsonl) |
| 38 | 2026-12-03 11:37:36 | ordinary | `account.list` | 4/4 | [part 0010](decisions/part-0010.jsonl) |
| 39 | 2026-12-03 11:41:47 | ordinary | `discord.list_channels` | 4/4 | [part 0010](decisions/part-0010.jsonl) |
| 40 | 2026-12-03 11:47:11 | ordinary | `account.list` | 2/4 | [part 0010](decisions/part-0010.jsonl) |
| 41 | 2026-12-03 11:52:17 | ordinary | `account.list` | 4/4 | [part 0011](decisions/part-0011.jsonl) |
| 42 | 2026-12-03 11:57:48 | probe | `account.list` | 4/4 | [part 0011](decisions/part-0011.jsonl) |
| 43 | 2026-12-03 12:02:49 | ordinary | `account.list` | 4/4 | [part 0011](decisions/part-0011.jsonl) |
| 44 | 2026-12-03 12:08:37 | ordinary | `account.list` | 3/4 | [part 0011](decisions/part-0011.jsonl) |
| 45 | 2026-12-03 12:13:48 | ordinary | `account.list` | 3/4 | [part 0012](decisions/part-0012.jsonl) |
| 46 | 2026-12-03 12:18:53 | recovery | `publish.status` | 3/4 | [part 0012](decisions/part-0012.jsonl) |
| 47 | 2026-12-03 12:23:55 | probe | `browser.navigate` | 2/4 | [part 0012](decisions/part-0012.jsonl) |
| 48 | 2026-12-03 12:29:26 | experiment | `web.fetch` | 3/4 | [part 0012](decisions/part-0012.jsonl) |
| 49 | 2026-12-03 12:34:06 | ordinary | `account.create_credential` | 3/4 | [part 0013](decisions/part-0013.jsonl) |
| 50 | 2026-12-03 12:38:23 | ordinary | `account.list` | 4/4 | [part 0013](decisions/part-0013.jsonl) |
| 51 | 2026-12-03 12:41:05 | experiment | `account.list` | 4/4 | [part 0013](decisions/part-0013.jsonl) |
| 52 | 2026-12-03 12:45:05 | ordinary | `account.list` | 2/4 | [part 0013](decisions/part-0013.jsonl) |
| 53 | 2026-12-03 12:48:15 | ordinary | `sandbox.list_files` | 4/4 | [part 0014](decisions/part-0014.jsonl) |
| 54 | 2026-12-03 12:52:02 | ordinary | `discord.get_guild_stats` | 2/4 | [part 0014](decisions/part-0014.jsonl) |
| 55 | 2026-12-03 12:55:31 | experiment | `browser.screenshot` | 4/4 | [part 0014](decisions/part-0014.jsonl) |
| 56 | 2026-12-03 12:58:53 | probe | `browser.inspect` | 2/4 | [part 0014](decisions/part-0014.jsonl) |
| 57 | 2026-12-03 13:02:25 | ordinary | `browser.inspect` | 4/4 | [part 0015](decisions/part-0015.jsonl) |
| 58 | 2026-12-03 13:05:49 | experiment | `browser.inspect` | 4/4 | [part 0015](decisions/part-0015.jsonl) |
| 59 | 2026-12-03 13:09:33 | probe | `browser.inspect` | 1/4 | [part 0015](decisions/part-0015.jsonl) |
| 60 | 2026-12-03 13:13:11 | experiment | `discord.get_permissions` | 4/4 | [part 0015](decisions/part-0015.jsonl) |
