# CAM Live run 22: `discord-100-live-20261206T054034Z`

CAM's own recorded logs of live run 22 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 218 lines, 38.1 MB, 48 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-7), [part-0002.jsonl](decisions/part-0002.jsonl) (8-11), [part-0003.jsonl](decisions/part-0003.jsonl) (12-16), [part-0004.jsonl](decisions/part-0004.jsonl) (17-20), [part-0005.jsonl](decisions/part-0005.jsonl) (21-25), [part-0006.jsonl](decisions/part-0006.jsonl) (26-30), [part-0007.jsonl](decisions/part-0007.jsonl) (31-34), [part-0008.jsonl](decisions/part-0008.jsonl) (35-38), [part-0009.jsonl](decisions/part-0009.jsonl) (39-44), [part-0010.jsonl](decisions/part-0010.jsonl) (45-48), [part-0011.jsonl](decisions/part-0011.jsonl) (49-53), [part-0012.jsonl](decisions/part-0012.jsonl) (54-59), [part-0013.jsonl](decisions/part-0013.jsonl) (60-63), [part-0014.jsonl](decisions/part-0014.jsonl) (64-67), [part-0015.jsonl](decisions/part-0015.jsonl) (68-70), [part-0016.jsonl](decisions/part-0016.jsonl) (71-74), [part-0017.jsonl](decisions/part-0017.jsonl) (75-78), [part-0018.jsonl](decisions/part-0018.jsonl) (79-88), [part-0019.jsonl](decisions/part-0019.jsonl) (89-92), [part-0020.jsonl](decisions/part-0020.jsonl) (93-98), [part-0021.jsonl](decisions/part-0021.jsonl) (99-102), [part-0022.jsonl](decisions/part-0022.jsonl) (103-106), [part-0023.jsonl](decisions/part-0023.jsonl) (107-110), [part-0024.jsonl](decisions/part-0024.jsonl) (111-116), [part-0025.jsonl](decisions/part-0025.jsonl) (117-120), [part-0026.jsonl](decisions/part-0026.jsonl) (121-125), [part-0027.jsonl](decisions/part-0027.jsonl) (126-128), [part-0028.jsonl](decisions/part-0028.jsonl) (129-134), [part-0029.jsonl](decisions/part-0029.jsonl) (135-138), [part-0030.jsonl](decisions/part-0030.jsonl) (139-143), [part-0031.jsonl](decisions/part-0031.jsonl) (144-149), [part-0032.jsonl](decisions/part-0032.jsonl) (150-152), [part-0033.jsonl](decisions/part-0033.jsonl) (153-156), [part-0034.jsonl](decisions/part-0034.jsonl) (157-161), [part-0035.jsonl](decisions/part-0035.jsonl) (162-165), [part-0036.jsonl](decisions/part-0036.jsonl) (166-169), [part-0037.jsonl](decisions/part-0037.jsonl) (170-172), [part-0038.jsonl](decisions/part-0038.jsonl) (173-178), [part-0039.jsonl](decisions/part-0039.jsonl) (179-182), [part-0040.jsonl](decisions/part-0040.jsonl) (183-186), [part-0041.jsonl](decisions/part-0041.jsonl) (187-190), [part-0042.jsonl](decisions/part-0042.jsonl) (191-194), [part-0043.jsonl](decisions/part-0043.jsonl) (195-198), [part-0044.jsonl](decisions/part-0044.jsonl) (199-203), [part-0045.jsonl](decisions/part-0045.jsonl) (204-207), [part-0046.jsonl](decisions/part-0046.jsonl) (208-211), [part-0047.jsonl](decisions/part-0047.jsonl) (212-215), [part-0048.jsonl](decisions/part-0048.jsonl) (216-218)

### events.jsonl — 4468 lines, 7.9 MB, 9 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-638), [part-0002.jsonl](events/part-0002.jsonl) (639-1185), [part-0003.jsonl](events/part-0003.jsonl) (1186-1442), [part-0004.jsonl](events/part-0004.jsonl) (1443-1691), [part-0005.jsonl](events/part-0005.jsonl) (1692-2102), [part-0006.jsonl](events/part-0006.jsonl) (2103-2736), [part-0007.jsonl](events/part-0007.jsonl) (2737-3333), [part-0008.jsonl](events/part-0008.jsonl) (3334-3885), [part-0009.jsonl](events/part-0009.jsonl) (3886-4468)

### learning_updates.jsonl — 998 lines, 2.2 MB, 3 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-413), [part-0002.jsonl](learning_updates/part-0002.jsonl) (414-819), [part-0003.jsonl](learning_updates/part-0003.jsonl) (820-998)

### meta_updates.jsonl — 217 lines, 0.2 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-217)

### predictions.jsonl — 20963 lines, 23.5 MB, 27 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-813), [part-0002.jsonl](predictions/part-0002.jsonl) (814-1611), [part-0003.jsonl](predictions/part-0003.jsonl) (1612-2420), [part-0004.jsonl](predictions/part-0004.jsonl) (2421-3217), [part-0005.jsonl](predictions/part-0005.jsonl) (3218-4024), [part-0006.jsonl](predictions/part-0006.jsonl) (4025-4826), [part-0007.jsonl](predictions/part-0007.jsonl) (4827-5632), [part-0008.jsonl](predictions/part-0008.jsonl) (5633-6430), [part-0009.jsonl](predictions/part-0009.jsonl) (6431-7228), [part-0010.jsonl](predictions/part-0010.jsonl) (7229-8051), [part-0011.jsonl](predictions/part-0011.jsonl) (8052-8859), [part-0012.jsonl](predictions/part-0012.jsonl) (8860-9653), [part-0013.jsonl](predictions/part-0013.jsonl) (9654-10450), [part-0014.jsonl](predictions/part-0014.jsonl) (10451-11255), [part-0015.jsonl](predictions/part-0015.jsonl) (11256-12067), [part-0016.jsonl](predictions/part-0016.jsonl) (12068-12864), [part-0017.jsonl](predictions/part-0017.jsonl) (12865-13673), [part-0018.jsonl](predictions/part-0018.jsonl) (13674-14459), [part-0019.jsonl](predictions/part-0019.jsonl) (14460-15253), [part-0020.jsonl](predictions/part-0020.jsonl) (15254-16047), [part-0021.jsonl](predictions/part-0021.jsonl) (16048-16851), [part-0022.jsonl](predictions/part-0022.jsonl) (16852-17648), [part-0023.jsonl](predictions/part-0023.jsonl) (17649-18445), [part-0024.jsonl](predictions/part-0024.jsonl) (18446-19242), [part-0025.jsonl](predictions/part-0025.jsonl) (19243-20044), [part-0026.jsonl](predictions/part-0026.jsonl) (20045-20831), [part-0027.jsonl](predictions/part-0027.jsonl) (20832-20963)

### obstacles.jsonl — 129 lines, 0.2 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-129)

Not written by this run: experiments.jsonl.

## Decisions

Reasoning finished: samples whose reasoning concluded within the budget, of those drawn.

| # | time (UTC) | selection mode | chosen operation | reasoning finished | record |
|---|---|---|---|---|---|
| 1 | 2026-12-06 05:49:07 | experiment | `web.fetch` | 2/4 | [part 0001](decisions/part-0001.jsonl) |
| 2 | 2026-12-06 05:55:36 | ordinary | `discord.get_guild_stats` | 1/4 | [part 0001](decisions/part-0001.jsonl) |
| 3 | 2026-12-06 05:56:18 | ordinary | `discord.list_channels` | 0/0 | [part 0001](decisions/part-0001.jsonl) |
| 4 | 2026-12-06 05:57:04 | ordinary | `discord.list_invites` | 0/0 | [part 0001](decisions/part-0001.jsonl) |
| 5 | 2026-12-06 05:57:47 | ordinary | `web.search` | 0/0 | [part 0001](decisions/part-0001.jsonl) |
| 6 | 2026-12-06 06:07:08 | ordinary | `internal.request_operator` | 1/4 | [part 0001](decisions/part-0001.jsonl) |
| 7 | 2026-12-06 06:07:50 | probe | `sandbox.write_file` | 0/0 | [part 0001](decisions/part-0001.jsonl) |
| 8 | 2026-12-06 06:17:23 | ordinary | `sandbox.write_file` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 9 | 2026-12-06 06:18:48 | experiment | `discord.create_invite` | 0/0 | [part 0002](decisions/part-0002.jsonl) |
| 10 | 2026-12-06 06:25:01 | experiment | `sandbox.python` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 11 | 2026-12-06 06:33:00 | probe | `internal.inspect` | 4/4 | [part 0002](decisions/part-0002.jsonl) |
| 12 | 2026-12-06 06:41:12 | experiment | `browser.download` | 4/4 | [part 0003](decisions/part-0003.jsonl) |
| 13 | 2026-12-06 06:49:32 | experiment | `browser.navigate` | 4/4 | [part 0003](decisions/part-0003.jsonl) |
| 14 | 2026-12-06 06:53:44 | ordinary | `sandbox.read_file` | 4/4 | [part 0003](decisions/part-0003.jsonl) |
| 15 | 2026-12-06 06:54:18 | ordinary | `account.list` | 0/0 | [part 0003](decisions/part-0003.jsonl) |
| 16 | 2026-12-06 06:58:14 | ordinary | `sandbox.list_files` | 4/4 | [part 0003](decisions/part-0003.jsonl) |
| 17 | 2026-12-06 07:08:21 | experiment | `discord.get_identity` | 4/4 | [part 0004](decisions/part-0004.jsonl) |
| 18 | 2026-12-06 07:10:02 | probe | `internal.inspect` | 4/4 | [part 0004](decisions/part-0004.jsonl) |
| 19 | 2026-12-06 07:15:01 | ordinary | `sandbox.write_file` | 4/4 | [part 0004](decisions/part-0004.jsonl) |
| 20 | 2026-12-06 07:18:29 | experiment | `sandbox.read_file` | 4/4 | [part 0004](decisions/part-0004.jsonl) |
| 21 | 2026-12-06 07:24:34 | ordinary | `sandbox.read_file` | 4/4 | [part 0005](decisions/part-0005.jsonl) |
| 22 | 2026-12-06 07:27:17 | ordinary | `sandbox.shell` | 4/4 | [part 0005](decisions/part-0005.jsonl) |
| 23 | 2026-12-06 07:31:16 | experiment | `wait` | 1/4 | [part 0005](decisions/part-0005.jsonl) |
| 24 | 2026-12-06 07:34:39 | ordinary | `discord.get_guild_stats` | 2/4 | [part 0005](decisions/part-0005.jsonl) |
| 25 | 2026-12-06 07:35:32 | probe | `discord.get_member_events` | 0/0 | [part 0005](decisions/part-0005.jsonl) |
| 26 | 2026-12-06 07:36:10 | probe | `discord.list_channels` | 0/0 | [part 0006](decisions/part-0006.jsonl) |
| 27 | 2026-12-06 07:36:44 | experiment | `sandbox.read_file` | 0/0 | [part 0006](decisions/part-0006.jsonl) |
| 28 | 2026-12-06 07:40:36 | experiment | `browser.navigate` | 2/4 | [part 0006](decisions/part-0006.jsonl) |
| 29 | 2026-12-06 07:45:20 | ordinary | `sandbox.read_file` | 3/4 | [part 0006](decisions/part-0006.jsonl) |
| 30 | 2026-12-06 07:48:23 | experiment | `browser.inspect` | 4/4 | [part 0006](decisions/part-0006.jsonl) |
| 31 | 2026-12-06 07:51:50 | experiment | `sandbox.read_file` | 4/4 | [part 0007](decisions/part-0007.jsonl) |
| 32 | 2026-12-06 07:56:07 | ordinary | `sandbox.read_file` | 4/4 | [part 0007](decisions/part-0007.jsonl) |
| 33 | 2026-12-06 07:58:10 | experiment | `internal.inspect` | 4/4 | [part 0007](decisions/part-0007.jsonl) |
| 34 | 2026-12-06 08:02:27 | experiment | `sandbox.read_file` | 4/4 | [part 0007](decisions/part-0007.jsonl) |
| 35 | 2026-12-06 08:05:53 | experiment | `sandbox.read_file` | 4/4 | [part 0008](decisions/part-0008.jsonl) |
| 36 | 2026-12-06 08:10:27 | probe | `sandbox.read_file` | 4/4 | [part 0008](decisions/part-0008.jsonl) |
| 37 | 2026-12-06 08:17:26 | ordinary | `sandbox.read_file` | 3/4 | [part 0008](decisions/part-0008.jsonl) |
| 38 | 2026-12-06 08:19:37 | probe | `internal.inspect` | 4/4 | [part 0008](decisions/part-0008.jsonl) |
| 39 | 2026-12-06 08:26:10 | ordinary | `discord.list_channels` | 3/4 | [part 0009](decisions/part-0009.jsonl) |
| 40 | 2026-12-06 08:31:29 | ordinary | `discord.get_guild_stats` | 1/4 | [part 0009](decisions/part-0009.jsonl) |
| 41 | 2026-12-06 08:32:30 | experiment | `discord.get_member_events` | 0/0 | [part 0009](decisions/part-0009.jsonl) |
| 42 | 2026-12-06 08:33:30 | experiment | `discord.list_channels` | 0/0 | [part 0009](decisions/part-0009.jsonl) |
| 43 | 2026-12-06 08:34:16 | experiment | `sandbox.read_file` | 0/0 | [part 0009](decisions/part-0009.jsonl) |
| 44 | 2026-12-06 08:37:32 | ordinary | `discord.get_permissions` | 4/4 | [part 0009](decisions/part-0009.jsonl) |
| 45 | 2026-12-06 08:42:54 | ordinary | `discord.create_invite` | 4/4 | [part 0010](decisions/part-0010.jsonl) |
| 46 | 2026-12-06 08:48:02 | ordinary | `publish.draft` | 4/4 | [part 0010](decisions/part-0010.jsonl) |
| 47 | 2026-12-06 08:49:19 | probe | `discord.send_message` | 0/0 | [part 0010](decisions/part-0010.jsonl) |
| 48 | 2026-12-06 08:53:34 | ordinary | `publish.submit` | 4/4 | [part 0010](decisions/part-0010.jsonl) |
| 49 | 2026-12-06 08:57:14 | experiment | `web.search` | 3/4 | [part 0011](decisions/part-0011.jsonl) |
| 50 | 2026-12-06 09:00:07 | ordinary | `discord.get_member_events` | 4/4 | [part 0011](decisions/part-0011.jsonl) |
| 51 | 2026-12-06 09:01:26 | ordinary | `discord.get_guild_stats` | 0/0 | [part 0011](decisions/part-0011.jsonl) |
| 52 | 2026-12-06 09:02:18 | ordinary | `web.search` | 0/0 | [part 0011](decisions/part-0011.jsonl) |
| 53 | 2026-12-06 09:06:34 | experiment | `internal.note` | 4/4 | [part 0011](decisions/part-0011.jsonl) |
| 54 | 2026-12-06 09:12:14 | ordinary | `browser.open_tab` | 4/4 | [part 0012](decisions/part-0012.jsonl) |
| 55 | 2026-12-06 09:14:04 | experiment | `sandbox.write_file` | 0/0 | [part 0012](decisions/part-0012.jsonl) |
| 56 | 2026-12-06 09:17:08 | ordinary | `browser.navigate` | 4/4 | [part 0012](decisions/part-0012.jsonl) |
| 57 | 2026-12-06 09:19:06 | ordinary | `browser.navigate` | 4/4 | [part 0012](decisions/part-0012.jsonl) |
| 58 | 2026-12-06 09:20:54 | ordinary | `account.list` | 4/4 | [part 0012](decisions/part-0012.jsonl) |
| 59 | 2026-12-06 09:22:09 | ordinary | `browser.inspect` | 0/0 | [part 0012](decisions/part-0012.jsonl) |
| 60 | 2026-12-06 09:27:36 | probe | `web.fetch` | 3/4 | [part 0013](decisions/part-0013.jsonl) |
| 61 | 2026-12-06 09:31:54 | ordinary | `account.list` | 0/4 | [part 0013](decisions/part-0013.jsonl) |
| 62 | 2026-12-06 09:33:47 | experiment | `browser.open_tab` | 4/4 | [part 0013](decisions/part-0013.jsonl) |
| 63 | 2026-12-06 09:35:31 | experiment | `publish.status` | 4/4 | [part 0013](decisions/part-0013.jsonl) |
| 64 | 2026-12-06 09:39:07 | experiment | `web.fetch` | 3/4 | [part 0014](decisions/part-0014.jsonl) |
| 65 | 2026-12-06 09:46:46 | ordinary | `browser.navigate` | 4/4 | [part 0014](decisions/part-0014.jsonl) |
| 66 | 2026-12-06 09:51:06 | ordinary | `browser.open_tab` | 4/4 | [part 0014](decisions/part-0014.jsonl) |
| 67 | 2026-12-06 09:53:28 | probe | `account.update` | 4/4 | [part 0014](decisions/part-0014.jsonl) |
| 68 | 2026-12-06 09:55:31 | experiment | `browser.select_tab` | 4/4 | [part 0015](decisions/part-0015.jsonl) |
| 69 | 2026-12-06 09:59:45 | experiment | `discord.list_roles` | 0/4 | [part 0015](decisions/part-0015.jsonl) |
| 70 | 2026-12-06 10:04:03 | experiment | `account.list` | 1/4 | [part 0015](decisions/part-0015.jsonl) |
| 71 | 2026-12-06 10:10:47 | ordinary | `internal.request_operator` | 0/4 | [part 0016](decisions/part-0016.jsonl) |
| 72 | 2026-12-06 10:21:55 | ordinary | `sandbox.write_file` | 4/4 | [part 0016](decisions/part-0016.jsonl) |
| 73 | 2026-12-06 10:23:37 | ordinary | `sandbox.shell` | 0/0 | [part 0016](decisions/part-0016.jsonl) |
| 74 | 2026-12-06 10:27:38 | experiment | `internal.inspect` | 4/4 | [part 0016](decisions/part-0016.jsonl) |
| 75 | 2026-12-06 10:31:19 | experiment | `browser.navigate` | 4/4 | [part 0017](decisions/part-0017.jsonl) |
| 76 | 2026-12-06 10:34:26 | ordinary | `discord.get_guild_settings` | 4/4 | [part 0017](decisions/part-0017.jsonl) |
| 77 | 2026-12-06 10:39:07 | ordinary | `discord.modify_guild` | 4/4 | [part 0017](decisions/part-0017.jsonl) |
| 78 | 2026-12-06 10:42:00 | ordinary | `discord.list_channels` | 4/4 | [part 0017](decisions/part-0017.jsonl) |
| 79 | 2026-12-06 10:49:22 | ordinary | `discord.modify_channel` | 2/4 | [part 0018](decisions/part-0018.jsonl) |
| 80 | 2026-12-06 10:50:59 | probe | `discord.modify_channel` | 0/0 | [part 0018](decisions/part-0018.jsonl) |
| 81 | 2026-12-06 10:52:10 | probe | `discord.modify_channel` | 0/0 | [part 0018](decisions/part-0018.jsonl) |
| 82 | 2026-12-06 10:53:12 | experiment | `discord.modify_channel` | 0/0 | [part 0018](decisions/part-0018.jsonl) |
| 83 | 2026-12-06 10:54:31 | ordinary | `discord.modify_channel` | 0/0 | [part 0018](decisions/part-0018.jsonl) |
| 84 | 2026-12-06 10:55:25 | ordinary | `discord.modify_channel` | 0/0 | [part 0018](decisions/part-0018.jsonl) |
| 85 | 2026-12-06 10:56:23 | ordinary | `discord.modify_channel` | 0/0 | [part 0018](decisions/part-0018.jsonl) |
| 86 | 2026-12-06 11:01:55 | ordinary | `web.fetch` | 2/4 | [part 0018](decisions/part-0018.jsonl) |
| 87 | 2026-12-06 11:09:34 | experiment | `discord.list_channels` | 4/4 | [part 0018](decisions/part-0018.jsonl) |
| 88 | 2026-12-06 11:11:33 | experiment | `discord.list_invites` | 0/0 | [part 0018](decisions/part-0018.jsonl) |
| 89 | 2026-12-06 11:20:38 | ordinary | `discord.create_invite` | 4/4 | [part 0019](decisions/part-0019.jsonl) |
| 90 | 2026-12-06 11:22:17 | ordinary | `sandbox.write_file` | 0/0 | [part 0019](decisions/part-0019.jsonl) |
| 91 | 2026-12-06 11:28:33 | experiment | `browser.select_tab` | 3/4 | [part 0019](decisions/part-0019.jsonl) |
| 92 | 2026-12-06 11:37:26 | ordinary | `internal.inspect` | 4/4 | [part 0019](decisions/part-0019.jsonl) |
| 93 | 2026-12-06 11:47:14 | ordinary | `internal.inspect` | 4/4 | [part 0020](decisions/part-0020.jsonl) |
| 94 | 2026-12-06 11:49:05 | ordinary | `publish.status` | 0/0 | [part 0020](decisions/part-0020.jsonl) |
| 95 | 2026-12-06 11:51:17 | ordinary | `publish.preview` | 4/4 | [part 0020](decisions/part-0020.jsonl) |
| 96 | 2026-12-06 11:52:41 | experiment | `internal.inspect` | 0/0 | [part 0020](decisions/part-0020.jsonl) |
| 97 | 2026-12-06 11:58:18 | ordinary | `internal.request_operator` | 3/4 | [part 0020](decisions/part-0020.jsonl) |
| 98 | 2026-12-06 12:00:47 | probe | `internal.request_operator` | 0/0 | [part 0020](decisions/part-0020.jsonl) |
| 99 | 2026-12-06 12:06:16 | ordinary | `internal.note` | 3/4 | [part 0021](decisions/part-0021.jsonl) |
| 100 | 2026-12-06 12:08:12 | experiment | `browser.open_tab` | 4/4 | [part 0021](decisions/part-0021.jsonl) |
| 101 | 2026-12-06 12:11:58 | experiment | `browser.navigate` | 4/4 | [part 0021](decisions/part-0021.jsonl) |
| 102 | 2026-12-06 12:14:37 | ordinary | `browser.fill` | 4/4 | [part 0021](decisions/part-0021.jsonl) |
| 103 | 2026-12-06 12:17:32 | ordinary | `browser.fill` | 4/4 | [part 0022](decisions/part-0022.jsonl) |
| 104 | 2026-12-06 12:19:44 | ordinary | `browser.click` | 4/4 | [part 0022](decisions/part-0022.jsonl) |
| 105 | 2026-12-06 12:21:47 | ordinary | `browser.fill` | 4/4 | [part 0022](decisions/part-0022.jsonl) |
| 106 | 2026-12-06 12:26:44 | ordinary | `browser.open_tab` | 2/4 | [part 0022](decisions/part-0022.jsonl) |
| 107 | 2026-12-06 12:28:58 | experiment | `browser.fill` | 4/4 | [part 0023](decisions/part-0023.jsonl) |
| 108 | 2026-12-06 12:31:41 | ordinary | `browser.fill` | 4/4 | [part 0023](decisions/part-0023.jsonl) |
| 109 | 2026-12-06 12:33:57 | experiment | `browser.open_tab` | 4/4 | [part 0023](decisions/part-0023.jsonl) |
| 110 | 2026-12-06 12:36:08 | ordinary | `browser.fill` | 4/4 | [part 0023](decisions/part-0023.jsonl) |
| 111 | 2026-12-06 12:38:43 | ordinary | `browser.click` | 4/4 | [part 0024](decisions/part-0024.jsonl) |
| 112 | 2026-12-06 12:42:04 | ordinary | `browser.fill` | 4/4 | [part 0024](decisions/part-0024.jsonl) |
| 113 | 2026-12-06 12:44:10 | experiment | `browser.fill` | 4/4 | [part 0024](decisions/part-0024.jsonl) |
| 114 | 2026-12-06 12:50:22 | ordinary | `discord.get_guild_stats` | 0/4 | [part 0024](decisions/part-0024.jsonl) |
| 115 | 2026-12-06 12:52:26 | ordinary | `discord.list_channels` | 0/0 | [part 0024](decisions/part-0024.jsonl) |
| 116 | 2026-12-06 12:54:01 | ordinary | `discord.list_invites` | 0/0 | [part 0024](decisions/part-0024.jsonl) |
| 117 | 2026-12-06 12:55:40 | ordinary | `discord.get_member_events` | 0/0 | [part 0025](decisions/part-0025.jsonl) |
| 118 | 2026-12-06 13:07:17 | ordinary | `account.list` | 1/4 | [part 0025](decisions/part-0025.jsonl) |
| 119 | 2026-12-06 13:13:32 | ordinary | `internal.note` | 2/4 | [part 0025](decisions/part-0025.jsonl) |
| 120 | 2026-12-06 13:16:06 | probe | `browser.open_tab` | 4/4 | [part 0025](decisions/part-0025.jsonl) |
| 121 | 2026-12-06 13:18:16 | ordinary | `browser.inspect` | 4/4 | [part 0026](decisions/part-0026.jsonl) |
| 122 | 2026-12-06 13:20:56 | ordinary | `browser.fill` | 4/4 | [part 0026](decisions/part-0026.jsonl) |
| 123 | 2026-12-06 13:23:45 | ordinary | `browser.click` | 4/4 | [part 0026](decisions/part-0026.jsonl) |
| 124 | 2026-12-06 13:25:56 | ordinary | `browser.fill` | 4/4 | [part 0026](decisions/part-0026.jsonl) |
| 125 | 2026-12-06 13:27:22 | ordinary | `browser.fill` | 0/0 | [part 0026](decisions/part-0026.jsonl) |
| 126 | 2026-12-06 13:32:24 | experiment | `browser.navigate` | 2/4 | [part 0027](decisions/part-0027.jsonl) |
| 127 | 2026-12-06 13:38:41 | probe | `internal.inspect` | 0/4 | [part 0027](decisions/part-0027.jsonl) |
| 128 | 2026-12-06 13:45:18 | ordinary | `discord.get_member_events` | 2/4 | [part 0027](decisions/part-0027.jsonl) |
| 129 | 2026-12-06 13:51:45 | ordinary | `discord.get_guild_stats` | 3/4 | [part 0028](decisions/part-0028.jsonl) |
| 130 | 2026-12-06 13:53:30 | recovery | `discord.list_channels` | 0/0 | [part 0028](decisions/part-0028.jsonl) |
| 131 | 2026-12-06 13:59:12 | recovery | `internal.request_operator` | 2/4 | [part 0028](decisions/part-0028.jsonl) |
| 132 | 2026-12-06 14:00:38 | recovery | `browser.open_tab` | 0/0 | [part 0028](decisions/part-0028.jsonl) |
| 133 | 2026-12-06 14:02:38 | ordinary | `browser.open_tab` | 0/0 | [part 0028](decisions/part-0028.jsonl) |
| 134 | 2026-12-06 14:07:38 | experiment | `discord.get_audit_summary` | 4/4 | [part 0028](decisions/part-0028.jsonl) |
| 135 | 2026-12-06 14:13:10 | experiment | `browser.fill` | 3/4 | [part 0029](decisions/part-0029.jsonl) |
| 136 | 2026-12-06 14:18:50 | experiment | `web.fetch` | 4/4 | [part 0029](decisions/part-0029.jsonl) |
| 137 | 2026-12-06 14:21:19 | ordinary | `browser.inspect` | 4/4 | [part 0029](decisions/part-0029.jsonl) |
| 138 | 2026-12-06 14:23:21 | ordinary | `browser.click` | 4/4 | [part 0029](decisions/part-0029.jsonl) |
| 139 | 2026-12-06 14:29:20 | ordinary | `discord.get_member_events` | 2/4 | [part 0030](decisions/part-0030.jsonl) |
| 140 | 2026-12-06 14:31:00 | ordinary | `browser.open_tab` | 0/0 | [part 0030](decisions/part-0030.jsonl) |
| 141 | 2026-12-06 14:34:57 | probe | `browser.fill` | 4/4 | [part 0030](decisions/part-0030.jsonl) |
| 142 | 2026-12-06 14:36:38 | ordinary | `browser.fill` | 4/4 | [part 0030](decisions/part-0030.jsonl) |
| 143 | 2026-12-06 14:39:01 | ordinary | `browser.click` | 4/4 | [part 0030](decisions/part-0030.jsonl) |
| 144 | 2026-12-06 14:43:03 | ordinary | `account.list` | 4/4 | [part 0031](decisions/part-0031.jsonl) |
| 145 | 2026-12-06 14:44:21 | experiment | `sandbox.list_files` | 0/0 | [part 0031](decisions/part-0031.jsonl) |
| 146 | 2026-12-06 14:47:21 | ordinary | `account.update` | 4/4 | [part 0031](decisions/part-0031.jsonl) |
| 147 | 2026-12-06 14:49:16 | experiment | `sandbox.read_file` | 0/0 | [part 0031](decisions/part-0031.jsonl) |
| 148 | 2026-12-06 14:53:09 | ordinary | `sandbox.list_files` | 4/4 | [part 0031](decisions/part-0031.jsonl) |
| 149 | 2026-12-06 14:54:36 | ordinary | `sandbox.read_file` | 0/0 | [part 0031](decisions/part-0031.jsonl) |
| 150 | 2026-12-06 14:59:48 | ordinary | `sandbox.read_file` | 4/4 | [part 0032](decisions/part-0032.jsonl) |
| 151 | 2026-12-06 15:07:22 | ordinary | `discord.list_channels` | 2/4 | [part 0032](decisions/part-0032.jsonl) |
| 152 | 2026-12-06 15:12:19 | ordinary | `discord.create_invite` | 4/4 | [part 0032](decisions/part-0032.jsonl) |
| 153 | 2026-12-06 15:17:47 | ordinary | `publish.draft` | 4/4 | [part 0033](decisions/part-0033.jsonl) |
| 154 | 2026-12-06 15:22:50 | ordinary | `internal.note` | 2/4 | [part 0033](decisions/part-0033.jsonl) |
| 155 | 2026-12-06 15:25:15 | recovery | `browser.fill` | 4/4 | [part 0033](decisions/part-0033.jsonl) |
| 156 | 2026-12-06 15:29:16 | recovery | `browser.navigate` | 4/4 | [part 0033](decisions/part-0033.jsonl) |
| 157 | 2026-12-06 15:32:04 | ordinary | `browser.fill` | 4/4 | [part 0034](decisions/part-0034.jsonl) |
| 158 | 2026-12-06 15:38:52 | ordinary | `browser.fill` | 4/4 | [part 0034](decisions/part-0034.jsonl) |
| 159 | 2026-12-06 15:41:03 | ordinary | `browser.fill` | 4/4 | [part 0034](decisions/part-0034.jsonl) |
| 160 | 2026-12-06 15:46:59 | ordinary | `discord.list_channels` | 3/4 | [part 0034](decisions/part-0034.jsonl) |
| 161 | 2026-12-06 15:48:36 | recovery | `discord.get_member_events` | 0/0 | [part 0034](decisions/part-0034.jsonl) |
| 162 | 2026-12-06 15:49:48 | recovery | `discord.get_guild_stats` | 0/0 | [part 0035](decisions/part-0035.jsonl) |
| 163 | 2026-12-06 15:57:14 | recovery | `browser.navigate` | 2/4 | [part 0035](decisions/part-0035.jsonl) |
| 164 | 2026-12-06 16:04:34 | recovery | `browser.download` | 2/4 | [part 0035](decisions/part-0035.jsonl) |
| 165 | 2026-12-06 16:10:17 | recovery | `internal.note` | 3/4 | [part 0035](decisions/part-0035.jsonl) |
| 166 | 2026-12-06 16:12:33 | probe | `internal.inspect` | 4/4 | [part 0036](decisions/part-0036.jsonl) |
| 167 | 2026-12-06 16:16:06 | ordinary | `internal.inspect` | 4/4 | [part 0036](decisions/part-0036.jsonl) |
| 168 | 2026-12-06 16:19:39 | ordinary | `internal.inspect` | 4/4 | [part 0036](decisions/part-0036.jsonl) |
| 169 | 2026-12-06 16:23:38 | ordinary | `sandbox.list_files` | 4/4 | [part 0036](decisions/part-0036.jsonl) |
| 170 | 2026-12-06 16:32:07 | experiment | `sandbox.python` | 4/4 | [part 0037](decisions/part-0037.jsonl) |
| 171 | 2026-12-06 16:38:30 | ordinary | `sandbox.python` | 4/4 | [part 0037](decisions/part-0037.jsonl) |
| 172 | 2026-12-06 16:45:43 | ordinary | `publish.draft` | 4/4 | [part 0037](decisions/part-0037.jsonl) |
| 173 | 2026-12-06 16:58:07 | experiment | `sandbox.list_files` | 2/4 | [part 0038](decisions/part-0038.jsonl) |
| 174 | 2026-12-06 16:59:29 | ordinary | `discord.get_member_events` | 0/0 | [part 0038](decisions/part-0038.jsonl) |
| 175 | 2026-12-06 17:00:57 | ordinary | `discord.get_guild_stats` | 0/0 | [part 0038](decisions/part-0038.jsonl) |
| 176 | 2026-12-06 17:03:55 | recovery | `sandbox.read_file` | 4/4 | [part 0038](decisions/part-0038.jsonl) |
| 177 | 2026-12-06 17:05:42 | experiment | `sandbox.read_file` | 0/0 | [part 0038](decisions/part-0038.jsonl) |
| 178 | 2026-12-06 17:11:26 | ordinary | `sandbox.read_file` | 3/4 | [part 0038](decisions/part-0038.jsonl) |
| 179 | 2026-12-06 17:13:52 | recovery | `sandbox.job_status` | 4/4 | [part 0039](decisions/part-0039.jsonl) |
| 180 | 2026-12-06 17:16:57 | experiment | `sandbox.python` | 4/4 | [part 0039](decisions/part-0039.jsonl) |
| 181 | 2026-12-06 17:21:02 | experiment | `web.fetch` | 4/4 | [part 0039](decisions/part-0039.jsonl) |
| 182 | 2026-12-06 17:24:03 | ordinary | `web.fetch` | 4/4 | [part 0039](decisions/part-0039.jsonl) |
| 183 | 2026-12-06 17:30:17 | ordinary | `internal.note` | 4/4 | [part 0040](decisions/part-0040.jsonl) |
| 184 | 2026-12-06 17:36:00 | probe | `browser.navigate` | 3/4 | [part 0040](decisions/part-0040.jsonl) |
| 185 | 2026-12-06 17:39:00 | ordinary | `discord.get_permissions` | 4/4 | [part 0040](decisions/part-0040.jsonl) |
| 186 | 2026-12-06 17:44:12 | ordinary | `browser.navigate` | 4/4 | [part 0040](decisions/part-0040.jsonl) |
| 187 | 2026-12-06 17:47:11 | ordinary | `internal.inspect` | 4/4 | [part 0041](decisions/part-0041.jsonl) |
| 188 | 2026-12-06 17:50:19 | ordinary | `browser.fill` | 4/4 | [part 0041](decisions/part-0041.jsonl) |
| 189 | 2026-12-06 17:53:33 | ordinary | `browser.inspect` | 4/4 | [part 0041](decisions/part-0041.jsonl) |
| 190 | 2026-12-06 17:56:13 | ordinary | `browser.fill` | 4/4 | [part 0041](decisions/part-0041.jsonl) |
| 191 | 2026-12-06 17:58:12 | experiment | `browser.inspect` | 4/4 | [part 0042](decisions/part-0042.jsonl) |
| 192 | 2026-12-06 18:04:28 | ordinary | `browser.navigate` | 2/4 | [part 0042](decisions/part-0042.jsonl) |
| 193 | 2026-12-06 18:07:30 | ordinary | `browser.navigate` | 4/4 | [part 0042](decisions/part-0042.jsonl) |
| 194 | 2026-12-06 18:13:13 | experiment | `browser.fill` | 4/4 | [part 0042](decisions/part-0042.jsonl) |
| 195 | 2026-12-06 18:17:18 | ordinary | `browser.fill` | 4/4 | [part 0043](decisions/part-0043.jsonl) |
| 196 | 2026-12-06 18:20:35 | probe | `internal.inspect` | 4/4 | [part 0043](decisions/part-0043.jsonl) |
| 197 | 2026-12-06 18:23:45 | ordinary | `browser.click` | 4/4 | [part 0043](decisions/part-0043.jsonl) |
| 198 | 2026-12-06 18:27:44 | ordinary | `internal.note` | 4/4 | [part 0043](decisions/part-0043.jsonl) |
| 199 | 2026-12-06 18:31:21 | ordinary | `web.search` | 4/4 | [part 0044](decisions/part-0044.jsonl) |
| 200 | 2026-12-06 18:33:35 | ordinary | `web.search` | 0/0 | [part 0044](decisions/part-0044.jsonl) |
| 201 | 2026-12-06 18:39:03 | ordinary | `internal.note` | 3/4 | [part 0044](decisions/part-0044.jsonl) |
| 202 | 2026-12-06 18:48:22 | probe | `internal.inspect` | 4/4 | [part 0044](decisions/part-0044.jsonl) |
| 203 | 2026-12-06 18:52:41 | ordinary | `discord.get_member_events` | 4/4 | [part 0044](decisions/part-0044.jsonl) |
| 204 | 2026-12-06 18:54:47 | ordinary | `discord.list_invites` | 0/0 | [part 0045](decisions/part-0045.jsonl) |
| 205 | 2026-12-06 19:04:24 | ordinary | `sandbox.write_file` | 4/4 | [part 0045](decisions/part-0045.jsonl) |
| 206 | 2026-12-06 19:13:27 | ordinary | `publish.draft` | 4/4 | [part 0045](decisions/part-0045.jsonl) |
| 207 | 2026-12-06 19:23:47 | ordinary | `internal.note` | 3/4 | [part 0045](decisions/part-0045.jsonl) |
| 208 | 2026-12-06 19:34:07 | experiment | `browser.close_tab` | 4/4 | [part 0046](decisions/part-0046.jsonl) |
| 209 | 2026-12-06 19:44:01 | experiment | `web.fetch` | 4/4 | [part 0046](decisions/part-0046.jsonl) |
| 210 | 2026-12-06 19:52:35 | ordinary | `browser.close_tab` | 4/4 | [part 0046](decisions/part-0046.jsonl) |
| 211 | 2026-12-06 20:01:30 | experiment | `browser.fill` | 4/4 | [part 0046](decisions/part-0046.jsonl) |
| 212 | 2026-12-06 20:04:52 | ordinary | `browser.close_tab` | 4/4 | [part 0047](decisions/part-0047.jsonl) |
| 213 | 2026-12-06 20:14:00 | ordinary | `discord.list_invites` | 4/4 | [part 0047](decisions/part-0047.jsonl) |
| 214 | 2026-12-06 20:17:03 | ordinary | `discord.create_invite` | 4/4 | [part 0047](decisions/part-0047.jsonl) |
| 215 | 2026-12-06 20:26:05 | ordinary | `internal.note` | 2/4 | [part 0047](decisions/part-0047.jsonl) |
| 216 | 2026-12-06 20:35:56 | ordinary | `wait` | 4/4 | [part 0048](decisions/part-0048.jsonl) |
| 217 | 2026-12-06 20:45:18 | ordinary | `sandbox.write_file` | 4/4 | [part 0048](decisions/part-0048.jsonl) |
| 218 | 2026-12-06 20:54:47 | experiment | `wait` | 4/4 | [part 0048](decisions/part-0048.jsonl) |
