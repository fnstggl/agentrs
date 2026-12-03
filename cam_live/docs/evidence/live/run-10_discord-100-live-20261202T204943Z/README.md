# CAM Live run 10: `discord-100-live-20261202T204943Z`

CAM's own recorded logs of live run 10 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 80 lines, 17.7 MB, 21 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-4), [part-0002.jsonl](decisions/part-0002.jsonl) (5-8), [part-0003.jsonl](decisions/part-0003.jsonl) (9-12), [part-0004.jsonl](decisions/part-0004.jsonl) (13-16), [part-0005.jsonl](decisions/part-0005.jsonl) (17-20), [part-0006.jsonl](decisions/part-0006.jsonl) (21-24), [part-0007.jsonl](decisions/part-0007.jsonl) (25-28), [part-0008.jsonl](decisions/part-0008.jsonl) (29-32), [part-0009.jsonl](decisions/part-0009.jsonl) (33-36), [part-0010.jsonl](decisions/part-0010.jsonl) (37-40), [part-0011.jsonl](decisions/part-0011.jsonl) (41-44), [part-0012.jsonl](decisions/part-0012.jsonl) (45-48), [part-0013.jsonl](decisions/part-0013.jsonl) (49-51), [part-0014.jsonl](decisions/part-0014.jsonl) (52-55), [part-0015.jsonl](decisions/part-0015.jsonl) (56-59), [part-0016.jsonl](decisions/part-0016.jsonl) (60-63), [part-0017.jsonl](decisions/part-0017.jsonl) (64-67), [part-0018.jsonl](decisions/part-0018.jsonl) (68-71), [part-0019.jsonl](decisions/part-0019.jsonl) (72-74), [part-0020.jsonl](decisions/part-0020.jsonl) (75-77), [part-0021.jsonl](decisions/part-0021.jsonl) (78-80)

### events.jsonl — 1412 lines, 2.1 MB, 3 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-609), [part-0002.jsonl](events/part-0002.jsonl) (610-1238), [part-0003.jsonl](events/part-0003.jsonl) (1239-1412)

### learning_updates.jsonl — 370 lines, 0.9 MB, 1 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-370)

### meta_updates.jsonl — 80 lines, 0.1 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-80)

### predictions.jsonl — 9506 lines, 10.7 MB, 12 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-795), [part-0002.jsonl](predictions/part-0002.jsonl) (796-1593), [part-0003.jsonl](predictions/part-0003.jsonl) (1594-2391), [part-0004.jsonl](predictions/part-0004.jsonl) (2392-3185), [part-0005.jsonl](predictions/part-0005.jsonl) (3186-3983), [part-0006.jsonl](predictions/part-0006.jsonl) (3984-4781), [part-0007.jsonl](predictions/part-0007.jsonl) (4782-5575), [part-0008.jsonl](predictions/part-0008.jsonl) (5576-6373), [part-0009.jsonl](predictions/part-0009.jsonl) (6374-7171), [part-0010.jsonl](predictions/part-0010.jsonl) (7172-7965), [part-0011.jsonl](predictions/part-0011.jsonl) (7966-8763), [part-0012.jsonl](predictions/part-0012.jsonl) (8764-9506)

### obstacles.jsonl — 50 lines, 0.1 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-50)

Not written by this run: experiments.jsonl.

## Decisions

Reasoning finished: samples whose reasoning concluded within the budget, of those drawn.

| # | time (UTC) | selection mode | chosen operation | reasoning finished | record |
|---|---|---|---|---|---|
| 1 | 2026-12-02 20:56:07 | ordinary | `discord.get_guild_stats` | 0/4 | [part 0001](decisions/part-0001.jsonl) |
| 2 | 2026-12-02 20:59:50 | ordinary | `discord.get_guild_stats` | 4/4 | [part 0001](decisions/part-0001.jsonl) |
| 3 | 2026-12-02 21:03:39 | ordinary | `discord.get_member_events` | 3/4 | [part 0001](decisions/part-0001.jsonl) |
| 4 | 2026-12-02 21:07:13 | ordinary | `web.fetch` | 2/4 | [part 0001](decisions/part-0001.jsonl) |
| 5 | 2026-12-02 21:10:59 | ordinary | `web.search` | 3/4 | [part 0002](decisions/part-0002.jsonl) |
| 6 | 2026-12-02 21:14:56 | ordinary | `web.search` | 2/4 | [part 0002](decisions/part-0002.jsonl) |
| 7 | 2026-12-02 21:18:10 | ordinary | `discord.get_guild_settings` | 3/4 | [part 0002](decisions/part-0002.jsonl) |
| 8 | 2026-12-02 21:21:32 | ordinary | `discord.get_guild_settings` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 9 | 2026-12-02 21:25:07 | ordinary | `discord.list_channels` | 4/4 | [part 0003](decisions/part-0003.jsonl) |
| 10 | 2026-12-02 21:28:35 | probe | `discord.get_permissions` | 1/4 | [part 0003](decisions/part-0003.jsonl) |
| 11 | 2026-12-02 21:36:46 | ordinary | `discord.list_invites` | 1/4 | [part 0003](decisions/part-0003.jsonl) |
| 12 | 2026-12-02 21:40:26 | ordinary | `discord.get_guild_stats` | 2/4 | [part 0003](decisions/part-0003.jsonl) |
| 13 | 2026-12-02 21:44:15 | ordinary | `discord.get_member_events` | 1/4 | [part 0004](decisions/part-0004.jsonl) |
| 14 | 2026-12-02 21:48:07 | experiment | `browser.scroll` | 1/4 | [part 0004](decisions/part-0004.jsonl) |
| 15 | 2026-12-02 21:51:51 | probe | `web.fetch` | 4/4 | [part 0004](decisions/part-0004.jsonl) |
| 16 | 2026-12-02 21:55:32 | experiment | `discord.list_events` | 1/4 | [part 0004](decisions/part-0004.jsonl) |
| 17 | 2026-12-02 21:59:44 | ordinary | `browser.navigate` | 4/4 | [part 0005](decisions/part-0005.jsonl) |
| 18 | 2026-12-02 22:03:45 | experiment | `internal.inspect` | 2/4 | [part 0005](decisions/part-0005.jsonl) |
| 19 | 2026-12-02 22:07:35 | ordinary | `sandbox.list_files` | 0/4 | [part 0005](decisions/part-0005.jsonl) |
| 20 | 2026-12-02 22:11:34 | ordinary | `account.list` | 0/4 | [part 0005](decisions/part-0005.jsonl) |
| 21 | 2026-12-02 22:15:22 | ordinary | `web.search` | 2/4 | [part 0006](decisions/part-0006.jsonl) |
| 22 | 2026-12-02 22:19:20 | ordinary | `web.search` | 1/4 | [part 0006](decisions/part-0006.jsonl) |
| 23 | 2026-12-02 22:25:34 | ordinary | `discord.get_guild_settings` | 0/4 | [part 0006](decisions/part-0006.jsonl) |
| 24 | 2026-12-02 22:29:10 | ordinary | `web.search` | 0/4 | [part 0006](decisions/part-0006.jsonl) |
| 25 | 2026-12-02 22:32:44 | probe | `internal.inspect` | 4/4 | [part 0007](decisions/part-0007.jsonl) |
| 26 | 2026-12-02 22:37:27 | ordinary | `discord.get_member_events` | 2/4 | [part 0007](decisions/part-0007.jsonl) |
| 27 | 2026-12-02 22:41:04 | experiment | `discord.list_channels` | 1/4 | [part 0007](decisions/part-0007.jsonl) |
| 28 | 2026-12-02 22:45:03 | ordinary | `discord.get_member_events` | 0/4 | [part 0007](decisions/part-0007.jsonl) |
| 29 | 2026-12-02 22:50:04 | probe | `web.fetch` | 2/4 | [part 0008](decisions/part-0008.jsonl) |
| 30 | 2026-12-02 22:54:10 | recovery | `browser.navigate` | 0/4 | [part 0008](decisions/part-0008.jsonl) |
| 31 | 2026-12-02 22:58:29 | ordinary | `discord.get_member_events` | 2/4 | [part 0008](decisions/part-0008.jsonl) |
| 32 | 2026-12-02 23:02:38 | ordinary | `sandbox.list_files` | 4/4 | [part 0008](decisions/part-0008.jsonl) |
| 33 | 2026-12-02 23:06:25 | ordinary | `sandbox.list_files` | 2/4 | [part 0009](decisions/part-0009.jsonl) |
| 34 | 2026-12-02 23:10:45 | ordinary | `discord.list_invites` | 0/4 | [part 0009](decisions/part-0009.jsonl) |
| 35 | 2026-12-02 23:19:34 | probe | `sandbox.list_files` | 1/4 | [part 0009](decisions/part-0009.jsonl) |
| 36 | 2026-12-02 23:23:32 | experiment | `web.search` | 2/4 | [part 0009](decisions/part-0009.jsonl) |
| 37 | 2026-12-02 23:28:18 | experiment | `browser.scroll` | 0/4 | [part 0010](decisions/part-0010.jsonl) |
| 38 | 2026-12-02 23:32:19 | ordinary | `sandbox.list_files` | 1/4 | [part 0010](decisions/part-0010.jsonl) |
| 39 | 2026-12-02 23:36:16 | ordinary | `sandbox.list_files` | 2/4 | [part 0010](decisions/part-0010.jsonl) |
| 40 | 2026-12-02 23:40:27 | experiment | `browser.navigate` | 3/4 | [part 0010](decisions/part-0010.jsonl) |
| 41 | 2026-12-02 23:44:37 | experiment | `browser.read` | 3/4 | [part 0011](decisions/part-0011.jsonl) |
| 42 | 2026-12-02 23:48:46 | ordinary | `discord.get_member_events` | 2/4 | [part 0011](decisions/part-0011.jsonl) |
| 43 | 2026-12-02 23:53:39 | experiment | `browser.scroll` | 0/4 | [part 0011](decisions/part-0011.jsonl) |
| 44 | 2026-12-02 23:58:24 | experiment | `discord.get_identity` | 2/4 | [part 0011](decisions/part-0011.jsonl) |
| 45 | 2026-12-03 00:03:16 | probe | `discord.list_channels` | 0/4 | [part 0012](decisions/part-0012.jsonl) |
| 46 | 2026-12-03 00:07:19 | experiment | `discord.list_channels` | 2/4 | [part 0012](decisions/part-0012.jsonl) |
| 47 | 2026-12-03 00:11:52 | probe | `internal.inspect` | 0/4 | [part 0012](decisions/part-0012.jsonl) |
| 48 | 2026-12-03 00:16:10 | ordinary | `web.fetch` | 1/4 | [part 0012](decisions/part-0012.jsonl) |
| 49 | 2026-12-03 00:20:22 | ordinary | `web.search` | 2/4 | [part 0013](decisions/part-0013.jsonl) |
| 50 | 2026-12-03 00:24:39 | probe | `account.create_credential` | 1/4 | [part 0013](decisions/part-0013.jsonl) |
| 51 | 2026-12-03 00:29:10 | ordinary | `discord.get_guild_stats` | 1/4 | [part 0013](decisions/part-0013.jsonl) |
| 52 | 2026-12-03 00:32:59 | ordinary | `account.list` | 2/4 | [part 0014](decisions/part-0014.jsonl) |
| 53 | 2026-12-03 00:36:54 | probe | `internal.inspect` | 2/4 | [part 0014](decisions/part-0014.jsonl) |
| 54 | 2026-12-03 00:40:57 | ordinary | `discord.get_member_events` | 2/4 | [part 0014](decisions/part-0014.jsonl) |
| 55 | 2026-12-03 00:44:59 | experiment | `account.create_credential` | 1/4 | [part 0014](decisions/part-0014.jsonl) |
| 56 | 2026-12-03 00:49:32 | experiment | `browser.open_tab` | 0/4 | [part 0015](decisions/part-0015.jsonl) |
| 57 | 2026-12-03 00:53:29 | ordinary | `email.list` | 2/4 | [part 0015](decisions/part-0015.jsonl) |
| 58 | 2026-12-03 00:57:10 | experiment | `email.list` | 4/4 | [part 0015](decisions/part-0015.jsonl) |
| 59 | 2026-12-03 01:04:25 | ordinary | `email.list` | 4/4 | [part 0015](decisions/part-0015.jsonl) |
| 60 | 2026-12-03 01:08:09 | ordinary | `browser.close_tab` | 2/4 | [part 0016](decisions/part-0016.jsonl) |
| 61 | 2026-12-03 01:12:00 | experiment | `email.list` | 3/4 | [part 0016](decisions/part-0016.jsonl) |
| 62 | 2026-12-03 01:15:04 | ordinary | `web.fetch` | 4/4 | [part 0016](decisions/part-0016.jsonl) |
| 63 | 2026-12-03 01:18:22 | ordinary | `email.list` | 4/4 | [part 0016](decisions/part-0016.jsonl) |
| 64 | 2026-12-03 01:22:23 | ordinary | `discord.list_invites` | 3/4 | [part 0017](decisions/part-0017.jsonl) |
| 65 | 2026-12-03 01:28:23 | experiment | `email.list` | 2/4 | [part 0017](decisions/part-0017.jsonl) |
| 66 | 2026-12-03 01:32:52 | experiment | `account.list` | 2/4 | [part 0017](decisions/part-0017.jsonl) |
| 67 | 2026-12-03 01:36:23 | experiment | `browser.download` | 4/4 | [part 0017](decisions/part-0017.jsonl) |
| 68 | 2026-12-03 01:40:53 | ordinary | `discord.get_member_events` | 2/4 | [part 0018](decisions/part-0018.jsonl) |
| 69 | 2026-12-03 01:44:50 | experiment | `discord.get_identity` | 1/4 | [part 0018](decisions/part-0018.jsonl) |
| 70 | 2026-12-03 01:49:01 | ordinary | `discord.get_member_events` | 3/4 | [part 0018](decisions/part-0018.jsonl) |
| 71 | 2026-12-03 01:53:46 | experiment | `discord.list_channels` | 2/4 | [part 0018](decisions/part-0018.jsonl) |
| 72 | 2026-12-03 01:57:58 | ordinary | `internal.inspect` | 1/4 | [part 0019](decisions/part-0019.jsonl) |
| 73 | 2026-12-03 02:02:33 | probe | `internal.inspect` | 0/4 | [part 0019](decisions/part-0019.jsonl) |
| 74 | 2026-12-03 02:07:50 | ordinary | `web.search` | 1/4 | [part 0019](decisions/part-0019.jsonl) |
| 75 | 2026-12-03 02:12:46 | ordinary | `web.fetch` | 1/4 | [part 0020](decisions/part-0020.jsonl) |
| 76 | 2026-12-03 02:16:59 | experiment | `account.list` | 1/4 | [part 0020](decisions/part-0020.jsonl) |
| 77 | 2026-12-03 02:21:02 | experiment | `discord.listen_events` | 2/4 | [part 0020](decisions/part-0020.jsonl) |
| 78 | 2026-12-03 02:24:15 | experiment | `sandbox.list_files` | 4/4 | [part 0021](decisions/part-0021.jsonl) |
| 79 | 2026-12-03 02:28:31 | ordinary | `discord.get_member_events` | 3/4 | [part 0021](decisions/part-0021.jsonl) |
| 80 | 2026-12-03 02:33:03 | experiment | `browser.download` | 3/4 | [part 0021](decisions/part-0021.jsonl) |
