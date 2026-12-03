# CAM Live run 9: `discord-100-live-20261201T231705Z`

CAM's own recorded logs of live run 9 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 108 lines, 19.6 MB, 24 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-4), [part-0002.jsonl](decisions/part-0002.jsonl) (5-8), [part-0003.jsonl](decisions/part-0003.jsonl) (9-12), [part-0004.jsonl](decisions/part-0004.jsonl) (13-16), [part-0005.jsonl](decisions/part-0005.jsonl) (17-20), [part-0006.jsonl](decisions/part-0006.jsonl) (21-24), [part-0007.jsonl](decisions/part-0007.jsonl) (25-28), [part-0008.jsonl](decisions/part-0008.jsonl) (29-32), [part-0009.jsonl](decisions/part-0009.jsonl) (33-36), [part-0010.jsonl](decisions/part-0010.jsonl) (37-40), [part-0011.jsonl](decisions/part-0011.jsonl) (41-44), [part-0012.jsonl](decisions/part-0012.jsonl) (45-48), [part-0013.jsonl](decisions/part-0013.jsonl) (49-52), [part-0014.jsonl](decisions/part-0014.jsonl) (53-56), [part-0015.jsonl](decisions/part-0015.jsonl) (57-60), [part-0016.jsonl](decisions/part-0016.jsonl) (61-64), [part-0017.jsonl](decisions/part-0017.jsonl) (65-68), [part-0018.jsonl](decisions/part-0018.jsonl) (69-72), [part-0019.jsonl](decisions/part-0019.jsonl) (73-76), [part-0020.jsonl](decisions/part-0020.jsonl) (77-80), [part-0021.jsonl](decisions/part-0021.jsonl) (81-88), [part-0022.jsonl](decisions/part-0022.jsonl) (89-96), [part-0023.jsonl](decisions/part-0023.jsonl) (97-104), [part-0024.jsonl](decisions/part-0024.jsonl) (105-108)

### events.jsonl — 1852 lines, 2.9 MB, 4 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-563), [part-0002.jsonl](events/part-0002.jsonl) (564-1152), [part-0003.jsonl](events/part-0003.jsonl) (1153-1743), [part-0004.jsonl](events/part-0004.jsonl) (1744-1852)

### learning_updates.jsonl — 505 lines, 1.2 MB, 2 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-390), [part-0002.jsonl](learning_updates/part-0002.jsonl) (391-505)

### meta_updates.jsonl — 108 lines, 0.1 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-108)

### predictions.jsonl — 11053 lines, 12.4 MB, 14 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-796), [part-0002.jsonl](predictions/part-0002.jsonl) (797-1591), [part-0003.jsonl](predictions/part-0003.jsonl) (1592-2393), [part-0004.jsonl](predictions/part-0004.jsonl) (2394-3188), [part-0005.jsonl](predictions/part-0005.jsonl) (3189-3987), [part-0006.jsonl](predictions/part-0006.jsonl) (3988-4786), [part-0007.jsonl](predictions/part-0007.jsonl) (4787-5581), [part-0008.jsonl](predictions/part-0008.jsonl) (5582-6377), [part-0009.jsonl](predictions/part-0009.jsonl) (6378-7174), [part-0010.jsonl](predictions/part-0010.jsonl) (7175-7976), [part-0011.jsonl](predictions/part-0011.jsonl) (7977-8768), [part-0012.jsonl](predictions/part-0012.jsonl) (8769-9569), [part-0013.jsonl](predictions/part-0013.jsonl) (9570-10397), [part-0014.jsonl](predictions/part-0014.jsonl) (10398-11053)

### obstacles.jsonl — 49 lines, 0.1 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-49)

Not written by this run: experiments.jsonl.

## Decisions

Reasoning finished: samples whose reasoning concluded within the budget, of those drawn.

| # | time (UTC) | selection mode | chosen operation | reasoning finished | record |
|---|---|---|---|---|---|
| 1 | 2026-12-01 23:20:56 | ordinary | `discord.get_guild_stats` | 0/4 | [part 0001](decisions/part-0001.jsonl) |
| 2 | 2026-12-01 23:23:14 | ordinary | `discord.list_channels` | 0/4 | [part 0001](decisions/part-0001.jsonl) |
| 3 | 2026-12-01 23:25:00 | ordinary | `discord.get_guild_stats` | 1/4 | [part 0001](decisions/part-0001.jsonl) |
| 4 | 2026-12-01 23:26:39 | ordinary | `web.search` | 0/4 | [part 0001](decisions/part-0001.jsonl) |
| 5 | 2026-12-01 23:28:24 | ordinary | `internal.inspect` | 0/4 | [part 0002](decisions/part-0002.jsonl) |
| 6 | 2026-12-01 23:29:55 | ordinary | `account.list` | 0/4 | [part 0002](decisions/part-0002.jsonl) |
| 7 | 2026-12-01 23:31:39 | ordinary | `discord.list_channels` | 0/4 | [part 0002](decisions/part-0002.jsonl) |
| 8 | 2026-12-01 23:36:29 | ordinary | `discord.get_permissions` | 0/4 | [part 0002](decisions/part-0002.jsonl) |
| 9 | 2026-12-01 23:38:39 | ordinary | `wait` | 0/4 | [part 0003](decisions/part-0003.jsonl) |
| 10 | 2026-12-01 23:39:52 | probe | `internal.inspect` | 0/4 | [part 0003](decisions/part-0003.jsonl) |
| 11 | 2026-12-01 23:41:48 | ordinary | `discord.get_member_events` | 0/4 | [part 0003](decisions/part-0003.jsonl) |
| 12 | 2026-12-01 23:43:44 | ordinary | `web.search` | 0/4 | [part 0003](decisions/part-0003.jsonl) |
| 13 | 2026-12-01 23:45:19 | ordinary | `wait` | 0/4 | [part 0004](decisions/part-0004.jsonl) |
| 14 | 2026-12-01 23:46:32 | experiment | `wait` | 0/4 | [part 0004](decisions/part-0004.jsonl) |
| 15 | 2026-12-01 23:48:10 | probe | `discord.get_guild_settings` | 0/4 | [part 0004](decisions/part-0004.jsonl) |
| 16 | 2026-12-01 23:50:03 | experiment | `browser.close_tab` | 0/4 | [part 0004](decisions/part-0004.jsonl) |
| 17 | 2026-12-01 23:51:48 | ordinary | `web.search` | 0/4 | [part 0005](decisions/part-0005.jsonl) |
| 18 | 2026-12-01 23:53:34 | experiment | `browser.read` | 0/4 | [part 0005](decisions/part-0005.jsonl) |
| 19 | 2026-12-01 23:55:34 | ordinary | `wait` | 0/4 | [part 0005](decisions/part-0005.jsonl) |
| 20 | 2026-12-01 23:57:33 | ordinary | `discord.list_channels` | 0/4 | [part 0005](decisions/part-0005.jsonl) |
| 21 | 2026-12-02 00:00:58 | ordinary | `internal.inspect` | 0/4 | [part 0006](decisions/part-0006.jsonl) |
| 22 | 2026-12-02 00:04:30 | ordinary | `discord.list_invites` | 0/4 | [part 0006](decisions/part-0006.jsonl) |
| 23 | 2026-12-02 00:10:29 | ordinary | `internal.inspect` | 0/4 | [part 0006](decisions/part-0006.jsonl) |
| 24 | 2026-12-02 00:12:40 | ordinary | `web.fetch` | 0/4 | [part 0006](decisions/part-0006.jsonl) |
| 25 | 2026-12-02 00:15:22 | probe | `sandbox.list_files` | 0/4 | [part 0007](decisions/part-0007.jsonl) |
| 26 | 2026-12-02 00:17:49 | ordinary | `internal.inspect` | 0/4 | [part 0007](decisions/part-0007.jsonl) |
| 27 | 2026-12-02 00:20:05 | experiment | `internal.inspect` | 0/4 | [part 0007](decisions/part-0007.jsonl) |
| 28 | 2026-12-02 00:22:27 | ordinary | `internal.inspect` | 0/4 | [part 0007](decisions/part-0007.jsonl) |
| 29 | 2026-12-02 00:24:37 | ordinary | `internal.inspect` | 0/4 | [part 0008](decisions/part-0008.jsonl) |
| 30 | 2026-12-02 00:26:35 | recovery | `web.search` | 0/4 | [part 0008](decisions/part-0008.jsonl) |
| 31 | 2026-12-02 00:28:49 | ordinary | `web.search` | 0/4 | [part 0008](decisions/part-0008.jsonl) |
| 32 | 2026-12-02 00:31:11 | ordinary | `internal.inspect` | 0/4 | [part 0008](decisions/part-0008.jsonl) |
| 33 | 2026-12-02 00:33:16 | ordinary | `discord.get_guild_stats` | 0/4 | [part 0009](decisions/part-0009.jsonl) |
| 34 | 2026-12-02 00:37:23 | ordinary | `internal.inspect` | 0/4 | [part 0009](decisions/part-0009.jsonl) |
| 35 | 2026-12-02 00:41:32 | probe | `discord.list_channels` | 0/4 | [part 0009](decisions/part-0009.jsonl) |
| 36 | 2026-12-02 00:45:09 | experiment | `wait` | 0/4 | [part 0009](decisions/part-0009.jsonl) |
| 37 | 2026-12-02 00:48:01 | experiment | `web.fetch` | 0/4 | [part 0010](decisions/part-0010.jsonl) |
| 38 | 2026-12-02 00:51:11 | ordinary | `web.fetch` | 0/4 | [part 0010](decisions/part-0010.jsonl) |
| 39 | 2026-12-02 00:53:33 | ordinary | `internal.inspect` | 0/4 | [part 0010](decisions/part-0010.jsonl) |
| 40 | 2026-12-02 00:55:49 | experiment | `browser.close_tab` | 0/4 | [part 0010](decisions/part-0010.jsonl) |
| 41 | 2026-12-02 00:57:56 | experiment | `internal.inspect` | 0/4 | [part 0011](decisions/part-0011.jsonl) |
| 42 | 2026-12-02 01:02:00 | ordinary | `internal.inspect` | 0/4 | [part 0011](decisions/part-0011.jsonl) |
| 43 | 2026-12-02 01:06:33 | experiment | `discord.get_member_events` | 0/4 | [part 0011](decisions/part-0011.jsonl) |
| 44 | 2026-12-02 01:11:25 | experiment | `discord.get_identity` | 0/4 | [part 0011](decisions/part-0011.jsonl) |
| 45 | 2026-12-02 01:14:48 | probe | `internal.inspect` | 0/4 | [part 0012](decisions/part-0012.jsonl) |
| 46 | 2026-12-02 01:23:09 | experiment | `internal.inspect` | 0/4 | [part 0012](decisions/part-0012.jsonl) |
| 47 | 2026-12-02 01:25:25 | probe | `internal.inspect` | 0/4 | [part 0012](decisions/part-0012.jsonl) |
| 48 | 2026-12-02 01:27:55 | ordinary | `discord.list_channels` | 0/4 | [part 0012](decisions/part-0012.jsonl) |
| 49 | 2026-12-02 01:30:43 | ordinary | `web.search` | 0/4 | [part 0013](decisions/part-0013.jsonl) |
| 50 | 2026-12-02 01:34:29 | probe | `wait` | 0/4 | [part 0013](decisions/part-0013.jsonl) |
| 51 | 2026-12-02 01:39:56 | ordinary | `wait` | 0/4 | [part 0013](decisions/part-0013.jsonl) |
| 52 | 2026-12-02 01:46:40 | ordinary | `wait` | 0/4 | [part 0013](decisions/part-0013.jsonl) |
| 53 | 2026-12-02 01:53:02 | probe | `internal.inspect` | 0/4 | [part 0014](decisions/part-0014.jsonl) |
| 54 | 2026-12-02 01:59:02 | ordinary | `discord.get_member_events` | 0/4 | [part 0014](decisions/part-0014.jsonl) |
| 55 | 2026-12-02 02:04:44 | experiment | `internal.inspect` | 0/4 | [part 0014](decisions/part-0014.jsonl) |
| 56 | 2026-12-02 02:12:14 | experiment | `discord.list_events` | 0/4 | [part 0014](decisions/part-0014.jsonl) |
| 57 | 2026-12-02 02:20:21 | ordinary | `account.list` | 0/4 | [part 0015](decisions/part-0015.jsonl) |
| 58 | 2026-12-02 02:26:02 | experiment | `internal.inspect` | 0/4 | [part 0015](decisions/part-0015.jsonl) |
| 59 | 2026-12-02 02:32:09 | ordinary | `internal.inspect` | 0/4 | [part 0015](decisions/part-0015.jsonl) |
| 60 | 2026-12-02 02:37:22 | ordinary | `wait` | 0/4 | [part 0015](decisions/part-0015.jsonl) |
| 61 | 2026-12-02 02:41:17 | experiment | `wait` | 0/4 | [part 0016](decisions/part-0016.jsonl) |
| 62 | 2026-12-02 02:45:18 | ordinary | `wait` | 0/4 | [part 0016](decisions/part-0016.jsonl) |
| 63 | 2026-12-02 02:55:23 | ordinary | `wait` | 0/4 | [part 0016](decisions/part-0016.jsonl) |
| 64 | 2026-12-02 02:57:52 | ordinary | `internal.inspect` | 0/4 | [part 0016](decisions/part-0016.jsonl) |
| 65 | 2026-12-02 03:00:46 | ordinary | `account.list` | 0/4 | [part 0017](decisions/part-0017.jsonl) |
| 66 | 2026-12-02 03:03:24 | ordinary | `account.list` | 0/4 | [part 0017](decisions/part-0017.jsonl) |
| 67 | 2026-12-02 03:05:56 | ordinary | `account.list` | 0/4 | [part 0017](decisions/part-0017.jsonl) |
| 68 | 2026-12-02 03:08:36 | ordinary | `internal.inspect` | 0/4 | [part 0017](decisions/part-0017.jsonl) |
| 69 | 2026-12-02 03:10:45 | ordinary | `wait` | 0/4 | [part 0018](decisions/part-0018.jsonl) |
| 70 | 2026-12-02 03:12:59 | experiment | `browser.download` | 0/4 | [part 0018](decisions/part-0018.jsonl) |
| 71 | 2026-12-02 03:15:18 | ordinary | `wait` | 0/4 | [part 0018](decisions/part-0018.jsonl) |
| 72 | 2026-12-02 03:17:49 | probe | `wait` | 0/4 | [part 0018](decisions/part-0018.jsonl) |
| 73 | 2026-12-02 03:19:49 | ordinary | `wait` | 0/4 | [part 0019](decisions/part-0019.jsonl) |
| 74 | 2026-12-02 03:22:44 | ordinary | `internal.inspect` | 0/4 | [part 0019](decisions/part-0019.jsonl) |
| 75 | 2026-12-02 03:25:14 | probe | `web.search` | 0/4 | [part 0019](decisions/part-0019.jsonl) |
| 76 | 2026-12-02 03:28:14 | ordinary | `wait` | 0/4 | [part 0019](decisions/part-0019.jsonl) |
| 77 | 2026-12-02 03:30:03 | ordinary | `wait` | 0/4 | [part 0020](decisions/part-0020.jsonl) |
| 78 | 2026-12-02 03:32:14 | experiment | `internal.inspect` | 0/4 | [part 0020](decisions/part-0020.jsonl) |
| 79 | 2026-12-02 03:35:19 | experiment | `browser.navigate` | 0/4 | [part 0020](decisions/part-0020.jsonl) |
| 80 | 2026-12-02 03:37:33 | experiment | `wait` | 0/4 | [part 0020](decisions/part-0020.jsonl) |
| 81 | 2026-12-02 19:13:09 | ordinary | `wait` | 0/4 | [part 0021](decisions/part-0021.jsonl) |
| 82 | 2026-12-02 19:22:12 | experiment | `wait` | 0/4 | [part 0021](decisions/part-0021.jsonl) |
| 83 | 2026-12-02 19:24:44 | probe | `internal.request_operator` | 0/4 | [part 0021](decisions/part-0021.jsonl) |
| 84 | 2026-12-02 19:27:23 | probe | `internal.request_operator` | 0/4 | [part 0021](decisions/part-0021.jsonl) |
| 85 | 2026-12-02 19:30:28 | probe | `internal.inspect` | 0/4 | [part 0021](decisions/part-0021.jsonl) |
| 86 | 2026-12-02 19:33:10 | experiment | `internal.request_operator` | 0/4 | [part 0021](decisions/part-0021.jsonl) |
| 87 | 2026-12-02 19:35:17 | ordinary | `internal.request_operator` | 0/4 | [part 0021](decisions/part-0021.jsonl) |
| 88 | 2026-12-02 19:38:19 | ordinary | `internal.request_operator` | 0/4 | [part 0021](decisions/part-0021.jsonl) |
| 89 | 2026-12-02 19:40:39 | ordinary | `internal.request_operator` | 0/4 | [part 0022](decisions/part-0022.jsonl) |
| 90 | 2026-12-02 19:43:15 | experiment | `wait` | 0/4 | [part 0022](decisions/part-0022.jsonl) |
| 91 | 2026-12-02 19:45:18 | ordinary | `internal.inspect` | 0/4 | [part 0022](decisions/part-0022.jsonl) |
| 92 | 2026-12-02 19:48:22 | experiment | `internal.request_operator` | 0/4 | [part 0022](decisions/part-0022.jsonl) |
| 93 | 2026-12-02 19:50:40 | probe | `wait` | 0/4 | [part 0022](decisions/part-0022.jsonl) |
| 94 | 2026-12-02 19:53:00 | probe | `internal.inspect` | 0/4 | [part 0022](decisions/part-0022.jsonl) |
| 95 | 2026-12-02 19:55:44 | ordinary | `internal.inspect` | 0/4 | [part 0022](decisions/part-0022.jsonl) |
| 96 | 2026-12-02 19:58:01 | ordinary | `internal.inspect` | 0/4 | [part 0022](decisions/part-0022.jsonl) |
| 97 | 2026-12-02 20:00:45 | experiment | `internal.inspect` | 0/4 | [part 0023](decisions/part-0023.jsonl) |
| 98 | 2026-12-02 20:03:15 | ordinary | `wait` | 1/4 | [part 0023](decisions/part-0023.jsonl) |
| 99 | 2026-12-02 20:05:17 | ordinary | `internal.request_operator` | 0/4 | [part 0023](decisions/part-0023.jsonl) |
| 100 | 2026-12-02 20:08:33 | ordinary | `internal.request_operator` | 0/4 | [part 0023](decisions/part-0023.jsonl) |
| 101 | 2026-12-02 20:11:05 | ordinary | `internal.inspect` | 0/4 | [part 0023](decisions/part-0023.jsonl) |
| 102 | 2026-12-02 20:14:57 | ordinary | `internal.request_operator` | 0/4 | [part 0023](decisions/part-0023.jsonl) |
| 103 | 2026-12-02 20:18:04 | experiment | `wait` | 0/4 | [part 0023](decisions/part-0023.jsonl) |
| 104 | 2026-12-02 20:20:11 | ordinary | `internal.inspect` | 0/4 | [part 0023](decisions/part-0023.jsonl) |
| 105 | 2026-12-02 20:22:36 | experiment | `internal.inspect` | 0/4 | [part 0024](decisions/part-0024.jsonl) |
| 106 | 2026-12-02 20:26:07 | experiment | `internal.request_operator` | 0/4 | [part 0024](decisions/part-0024.jsonl) |
| 107 | 2026-12-02 20:28:31 | ordinary | `internal.request_operator` | 0/4 | [part 0024](decisions/part-0024.jsonl) |
| 108 | 2026-12-02 20:31:01 | ordinary | `internal.request_operator` | 0/4 | [part 0024](decisions/part-0024.jsonl) |
