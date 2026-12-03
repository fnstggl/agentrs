# CAM Live run 8: `discord-100-live-20261201T062427Z`

CAM's own recorded logs of live run 8 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 263 lines, 51.8 MB, 62 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-4), [part-0002.jsonl](decisions/part-0002.jsonl) (5-8), [part-0003.jsonl](decisions/part-0003.jsonl) (9-12), [part-0004.jsonl](decisions/part-0004.jsonl) (13-16), [part-0005.jsonl](decisions/part-0005.jsonl) (17-20), [part-0006.jsonl](decisions/part-0006.jsonl) (21-24), [part-0007.jsonl](decisions/part-0007.jsonl) (25-28), [part-0008.jsonl](decisions/part-0008.jsonl) (29-32), [part-0009.jsonl](decisions/part-0009.jsonl) (33-36), [part-0010.jsonl](decisions/part-0010.jsonl) (37-40), [part-0011.jsonl](decisions/part-0011.jsonl) (41-44), [part-0012.jsonl](decisions/part-0012.jsonl) (45-48), [part-0013.jsonl](decisions/part-0013.jsonl) (49-52), [part-0014.jsonl](decisions/part-0014.jsonl) (53-56), [part-0015.jsonl](decisions/part-0015.jsonl) (57-60), [part-0016.jsonl](decisions/part-0016.jsonl) (61-64), [part-0017.jsonl](decisions/part-0017.jsonl) (65-68), [part-0018.jsonl](decisions/part-0018.jsonl) (69-72), [part-0019.jsonl](decisions/part-0019.jsonl) (73-76), [part-0020.jsonl](decisions/part-0020.jsonl) (77-80), [part-0021.jsonl](decisions/part-0021.jsonl) (81-84), [part-0022.jsonl](decisions/part-0022.jsonl) (85-88), [part-0023.jsonl](decisions/part-0023.jsonl) (89-92), [part-0024.jsonl](decisions/part-0024.jsonl) (93-96), [part-0025.jsonl](decisions/part-0025.jsonl) (97-100), [part-0026.jsonl](decisions/part-0026.jsonl) (101-104), [part-0027.jsonl](decisions/part-0027.jsonl) (105-108), [part-0028.jsonl](decisions/part-0028.jsonl) (109-112), [part-0029.jsonl](decisions/part-0029.jsonl) (113-116), [part-0030.jsonl](decisions/part-0030.jsonl) (117-120), [part-0031.jsonl](decisions/part-0031.jsonl) (121-124), [part-0032.jsonl](decisions/part-0032.jsonl) (125-128), [part-0033.jsonl](decisions/part-0033.jsonl) (129-132), [part-0034.jsonl](decisions/part-0034.jsonl) (133-136), [part-0035.jsonl](decisions/part-0035.jsonl) (137-140), [part-0036.jsonl](decisions/part-0036.jsonl) (141-144), [part-0037.jsonl](decisions/part-0037.jsonl) (145-148), [part-0038.jsonl](decisions/part-0038.jsonl) (149-152), [part-0039.jsonl](decisions/part-0039.jsonl) (153-156), [part-0040.jsonl](decisions/part-0040.jsonl) (157-160), [part-0041.jsonl](decisions/part-0041.jsonl) (161-164), [part-0042.jsonl](decisions/part-0042.jsonl) (165-168), [part-0043.jsonl](decisions/part-0043.jsonl) (169-172), [part-0044.jsonl](decisions/part-0044.jsonl) (173-176), [part-0045.jsonl](decisions/part-0045.jsonl) (177-180), [part-0046.jsonl](decisions/part-0046.jsonl) (181-184), [part-0047.jsonl](decisions/part-0047.jsonl) (185-188), [part-0048.jsonl](decisions/part-0048.jsonl) (189-192), [part-0049.jsonl](decisions/part-0049.jsonl) (193-196), [part-0050.jsonl](decisions/part-0050.jsonl) (197-200), [part-0051.jsonl](decisions/part-0051.jsonl) (201-204), [part-0052.jsonl](decisions/part-0052.jsonl) (205-208), [part-0053.jsonl](decisions/part-0053.jsonl) (209-212), [part-0054.jsonl](decisions/part-0054.jsonl) (213-216), [part-0055.jsonl](decisions/part-0055.jsonl) (217-220), [part-0056.jsonl](decisions/part-0056.jsonl) (221-224), [part-0057.jsonl](decisions/part-0057.jsonl) (225-230), [part-0058.jsonl](decisions/part-0058.jsonl) (231-237), [part-0059.jsonl](decisions/part-0059.jsonl) (238-245), [part-0060.jsonl](decisions/part-0060.jsonl) (246-252), [part-0061.jsonl](decisions/part-0061.jsonl) (253-259), [part-0062.jsonl](decisions/part-0062.jsonl) (260-263)

### events.jsonl — 4696 lines, 7.2 MB, 9 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-561), [part-0002.jsonl](events/part-0002.jsonl) (562-1165), [part-0003.jsonl](events/part-0003.jsonl) (1166-1752), [part-0004.jsonl](events/part-0004.jsonl) (1753-2288), [part-0005.jsonl](events/part-0005.jsonl) (2289-2838), [part-0006.jsonl](events/part-0006.jsonl) (2839-3457), [part-0007.jsonl](events/part-0007.jsonl) (3458-4078), [part-0008.jsonl](events/part-0008.jsonl) (4079-4648), [part-0009.jsonl](events/part-0009.jsonl) (4649-4696)

### learning_updates.jsonl — 1182 lines, 2.7 MB, 3 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-403), [part-0002.jsonl](learning_updates/part-0002.jsonl) (404-795), [part-0003.jsonl](learning_updates/part-0003.jsonl) (796-1182)

### meta_updates.jsonl — 255 lines, 0.3 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-255)

### predictions.jsonl — 29064 lines, 32.7 MB, 37 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-796), [part-0002.jsonl](predictions/part-0002.jsonl) (797-1596), [part-0003.jsonl](predictions/part-0003.jsonl) (1597-2395), [part-0004.jsonl](predictions/part-0004.jsonl) (2396-3190), [part-0005.jsonl](predictions/part-0005.jsonl) (3191-3989), [part-0006.jsonl](predictions/part-0006.jsonl) (3990-4788), [part-0007.jsonl](predictions/part-0007.jsonl) (4789-5581), [part-0008.jsonl](predictions/part-0008.jsonl) (5582-6382), [part-0009.jsonl](predictions/part-0009.jsonl) (6383-7181), [part-0010.jsonl](predictions/part-0010.jsonl) (7182-7977), [part-0011.jsonl](predictions/part-0011.jsonl) (7978-8777), [part-0012.jsonl](predictions/part-0012.jsonl) (8778-9576), [part-0013.jsonl](predictions/part-0013.jsonl) (9577-10375), [part-0014.jsonl](predictions/part-0014.jsonl) (10376-11170), [part-0015.jsonl](predictions/part-0015.jsonl) (11171-11969), [part-0016.jsonl](predictions/part-0016.jsonl) (11970-12768), [part-0017.jsonl](predictions/part-0017.jsonl) (12769-13567), [part-0018.jsonl](predictions/part-0018.jsonl) (13568-14362), [part-0019.jsonl](predictions/part-0019.jsonl) (14363-15160), [part-0020.jsonl](predictions/part-0020.jsonl) (15161-15958), [part-0021.jsonl](predictions/part-0021.jsonl) (15959-16753), [part-0022.jsonl](predictions/part-0022.jsonl) (16754-17551), [part-0023.jsonl](predictions/part-0023.jsonl) (17552-18350), [part-0024.jsonl](predictions/part-0024.jsonl) (18351-19145), [part-0025.jsonl](predictions/part-0025.jsonl) (19146-19943), [part-0026.jsonl](predictions/part-0026.jsonl) (19944-20742), [part-0027.jsonl](predictions/part-0027.jsonl) (20743-21541), [part-0028.jsonl](predictions/part-0028.jsonl) (21542-22333), [part-0029.jsonl](predictions/part-0029.jsonl) (22334-23135), [part-0030.jsonl](predictions/part-0030.jsonl) (23136-23933), [part-0031.jsonl](predictions/part-0031.jsonl) (23934-24727), [part-0032.jsonl](predictions/part-0032.jsonl) (24728-25525), [part-0033.jsonl](predictions/part-0033.jsonl) (25526-26324), [part-0034.jsonl](predictions/part-0034.jsonl) (26325-27126), [part-0035.jsonl](predictions/part-0035.jsonl) (27127-27950), [part-0036.jsonl](predictions/part-0036.jsonl) (27951-28774), [part-0037.jsonl](predictions/part-0037.jsonl) (28775-29064)

### obstacles.jsonl — 78 lines, 0.1 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-78)

Not written by this run: experiments.jsonl.

## Decisions

Reasoning finished: samples whose reasoning concluded within the budget, of those drawn.

| # | time (UTC) | selection mode | chosen operation | reasoning finished | record |
|---|---|---|---|---|---|
| 1 | 2026-12-01 06:27:40 | ordinary | `discord.get_guild_stats` | 2/4 | [part 0001](decisions/part-0001.jsonl) |
| 2 | 2026-12-01 06:29:50 | ordinary | `web.search` | 0/4 | [part 0001](decisions/part-0001.jsonl) |
| 3 | 2026-12-01 06:31:20 | ordinary | `web.fetch` | 0/4 | [part 0001](decisions/part-0001.jsonl) |
| 4 | 2026-12-01 06:33:02 | ordinary | `internal.inspect` | 0/4 | [part 0001](decisions/part-0001.jsonl) |
| 5 | 2026-12-01 06:38:04 | ordinary | `web.fetch` | 0/4 | [part 0002](decisions/part-0002.jsonl) |
| 6 | 2026-12-01 06:39:59 | ordinary | `internal.inspect` | 0/4 | [part 0002](decisions/part-0002.jsonl) |
| 7 | 2026-12-01 06:41:27 | ordinary | `internal.inspect` | 0/4 | [part 0002](decisions/part-0002.jsonl) |
| 8 | 2026-12-01 06:43:24 | ordinary | `internal.request_operator` | 0/4 | [part 0002](decisions/part-0002.jsonl) |
| 9 | 2026-12-01 06:44:57 | ordinary | `internal.inspect` | 0/4 | [part 0003](decisions/part-0003.jsonl) |
| 10 | 2026-12-01 06:46:23 | probe | `discord.get_member_events` | 1/4 | [part 0003](decisions/part-0003.jsonl) |
| 11 | 2026-12-01 06:48:16 | ordinary | `internal.inspect` | 0/4 | [part 0003](decisions/part-0003.jsonl) |
| 12 | 2026-12-01 06:49:56 | ordinary | `web.search` | 0/4 | [part 0003](decisions/part-0003.jsonl) |
| 13 | 2026-12-01 06:51:38 | ordinary | `internal.request_operator` | 0/4 | [part 0004](decisions/part-0004.jsonl) |
| 14 | 2026-12-01 06:53:29 | experiment | `wait` | 0/4 | [part 0004](decisions/part-0004.jsonl) |
| 15 | 2026-12-01 06:54:43 | probe | `internal.request_operator` | 0/4 | [part 0004](decisions/part-0004.jsonl) |
| 16 | 2026-12-01 06:56:20 | experiment | `discord.get_guild_stats` | 0/4 | [part 0004](decisions/part-0004.jsonl) |
| 17 | 2026-12-01 06:59:31 | ordinary | `internal.request_operator` | 0/4 | [part 0005](decisions/part-0005.jsonl) |
| 18 | 2026-12-01 07:01:22 | experiment | `discord.list_invites` | 0/4 | [part 0005](decisions/part-0005.jsonl) |
| 19 | 2026-12-01 07:03:18 | ordinary | `wait` | 0/4 | [part 0005](decisions/part-0005.jsonl) |
| 20 | 2026-12-01 07:04:32 | ordinary | `web.search` | 0/4 | [part 0005](decisions/part-0005.jsonl) |
| 21 | 2026-12-01 07:06:27 | ordinary | `internal.request_operator` | 0/4 | [part 0006](decisions/part-0006.jsonl) |
| 22 | 2026-12-01 07:08:05 | ordinary | `internal.request_operator` | 0/4 | [part 0006](decisions/part-0006.jsonl) |
| 23 | 2026-12-01 07:11:12 | ordinary | `discord.get_guild_stats` | 0/4 | [part 0006](decisions/part-0006.jsonl) |
| 24 | 2026-12-01 07:13:10 | ordinary | `discord.get_member_events` | 0/4 | [part 0006](decisions/part-0006.jsonl) |
| 25 | 2026-12-01 07:15:18 | ordinary | `internal.request_operator` | 0/4 | [part 0007](decisions/part-0007.jsonl) |
| 26 | 2026-12-01 07:16:58 | ordinary | `web.search` | 0/4 | [part 0007](decisions/part-0007.jsonl) |
| 27 | 2026-12-01 07:18:48 | ordinary | `discord.get_member_events` | 1/4 | [part 0007](decisions/part-0007.jsonl) |
| 28 | 2026-12-01 07:20:48 | ordinary | `web.search` | 0/4 | [part 0007](decisions/part-0007.jsonl) |
| 29 | 2026-12-01 07:22:28 | ordinary | `discord.get_member_events` | 0/4 | [part 0008](decisions/part-0008.jsonl) |
| 30 | 2026-12-01 07:24:33 | ordinary | `web.search` | 0/4 | [part 0008](decisions/part-0008.jsonl) |
| 31 | 2026-12-01 07:27:47 | ordinary | `discord.get_member_events` | 0/4 | [part 0008](decisions/part-0008.jsonl) |
| 32 | 2026-12-01 07:30:05 | ordinary | `web.search` | 0/4 | [part 0008](decisions/part-0008.jsonl) |
| 33 | 2026-12-01 07:32:34 | ordinary | `web.search` | 0/4 | [part 0009](decisions/part-0009.jsonl) |
| 34 | 2026-12-01 07:34:22 | ordinary | `wait` | 0/4 | [part 0009](decisions/part-0009.jsonl) |
| 35 | 2026-12-01 07:35:48 | ordinary | `web.search` | 0/4 | [part 0009](decisions/part-0009.jsonl) |
| 36 | 2026-12-01 07:37:57 | ordinary | `discord.get_member_events` | 0/4 | [part 0009](decisions/part-0009.jsonl) |
| 37 | 2026-12-01 07:39:42 | ordinary | `discord.get_audit_summary` | 0/4 | [part 0010](decisions/part-0010.jsonl) |
| 38 | 2026-12-01 07:42:01 | ordinary | `internal.request_operator` | 0/4 | [part 0010](decisions/part-0010.jsonl) |
| 39 | 2026-12-01 07:43:43 | ordinary | `discord.get_guild_settings` | 0/4 | [part 0010](decisions/part-0010.jsonl) |
| 40 | 2026-12-01 07:45:31 | ordinary | `discord.get_member_events` | 0/4 | [part 0010](decisions/part-0010.jsonl) |
| 41 | 2026-12-01 07:47:29 | probe | `internal.request_operator` | 0/4 | [part 0011](decisions/part-0011.jsonl) |
| 42 | 2026-12-01 07:49:04 | ordinary | `internal.inspect` | 0/4 | [part 0011](decisions/part-0011.jsonl) |
| 43 | 2026-12-01 07:51:40 | ordinary | `web.search` | 0/4 | [part 0011](decisions/part-0011.jsonl) |
| 44 | 2026-12-01 07:54:23 | ordinary | `internal.inspect` | 0/4 | [part 0011](decisions/part-0011.jsonl) |
| 45 | 2026-12-01 07:56:05 | ordinary | `discord.get_member_events` | 0/4 | [part 0012](decisions/part-0012.jsonl) |
| 46 | 2026-12-01 07:58:04 | ordinary | `wait` | 0/4 | [part 0012](decisions/part-0012.jsonl) |
| 47 | 2026-12-01 07:59:32 | ordinary | `wait` | 0/4 | [part 0012](decisions/part-0012.jsonl) |
| 48 | 2026-12-01 08:01:27 | ordinary | `internal.inspect` | 0/4 | [part 0012](decisions/part-0012.jsonl) |
| 49 | 2026-12-01 08:03:07 | ordinary | `discord.get_member_events` | 0/4 | [part 0013](decisions/part-0013.jsonl) |
| 50 | 2026-12-01 08:05:33 | ordinary | `web.search` | 0/4 | [part 0013](decisions/part-0013.jsonl) |
| 51 | 2026-12-01 08:07:26 | ordinary | `wait` | 0/4 | [part 0013](decisions/part-0013.jsonl) |
| 52 | 2026-12-01 08:09:27 | probe | `web.fetch` | 0/4 | [part 0013](decisions/part-0013.jsonl) |
| 53 | 2026-12-01 08:11:39 | ordinary | `internal.request_operator` | 0/4 | [part 0014](decisions/part-0014.jsonl) |
| 54 | 2026-12-01 08:13:30 | ordinary | `internal.request_operator` | 0/4 | [part 0014](decisions/part-0014.jsonl) |
| 55 | 2026-12-01 08:15:36 | ordinary | `internal.request_operator` | 0/4 | [part 0014](decisions/part-0014.jsonl) |
| 56 | 2026-12-01 08:17:34 | experiment | `web.fetch` | 0/4 | [part 0014](decisions/part-0014.jsonl) |
| 57 | 2026-12-01 08:19:13 | probe | `wait` | 0/4 | [part 0015](decisions/part-0015.jsonl) |
| 58 | 2026-12-01 08:20:38 | experiment | `wait` | 0/4 | [part 0015](decisions/part-0015.jsonl) |
| 59 | 2026-12-01 08:22:37 | ordinary | `wait` | 0/4 | [part 0015](decisions/part-0015.jsonl) |
| 60 | 2026-12-01 08:24:45 | experiment | `browser.open_tab` | 0/4 | [part 0015](decisions/part-0015.jsonl) |
| 61 | 2026-12-01 08:27:26 | ordinary | `internal.request_operator` | 0/4 | [part 0016](decisions/part-0016.jsonl) |
| 62 | 2026-12-01 08:30:23 | ordinary | `internal.request_operator` | 0/4 | [part 0016](decisions/part-0016.jsonl) |
| 63 | 2026-12-01 08:32:17 | ordinary | `discord.list_channels` | 0/4 | [part 0016](decisions/part-0016.jsonl) |
| 64 | 2026-12-01 08:34:32 | ordinary | `internal.request_operator` | 0/4 | [part 0016](decisions/part-0016.jsonl) |
| 65 | 2026-12-01 08:36:18 | ordinary | `internal.inspect` | 0/4 | [part 0017](decisions/part-0017.jsonl) |
| 66 | 2026-12-01 08:38:09 | ordinary | `sandbox.python` | 0/4 | [part 0017](decisions/part-0017.jsonl) |
| 67 | 2026-12-01 08:40:24 | ordinary | `wait` | 0/4 | [part 0017](decisions/part-0017.jsonl) |
| 68 | 2026-12-01 08:46:41 | ordinary | `browser.download` | 0/4 | [part 0017](decisions/part-0017.jsonl) |
| 69 | 2026-12-01 08:48:38 | ordinary | `internal.inspect` | 0/4 | [part 0018](decisions/part-0018.jsonl) |
| 70 | 2026-12-01 08:50:56 | probe | `internal.request_operator` | 0/4 | [part 0018](decisions/part-0018.jsonl) |
| 71 | 2026-12-01 08:53:39 | ordinary | `wait` | 0/4 | [part 0018](decisions/part-0018.jsonl) |
| 72 | 2026-12-01 08:55:17 | ordinary | `internal.request_operator` | 0/4 | [part 0018](decisions/part-0018.jsonl) |
| 73 | 2026-12-01 08:58:17 | ordinary | `internal.request_operator` | 0/4 | [part 0019](decisions/part-0019.jsonl) |
| 74 | 2026-12-01 09:01:07 | ordinary | `internal.request_operator` | 0/4 | [part 0019](decisions/part-0019.jsonl) |
| 75 | 2026-12-01 09:06:19 | ordinary | `internal.inspect` | 0/4 | [part 0019](decisions/part-0019.jsonl) |
| 76 | 2026-12-01 09:08:59 | ordinary | `discord.get_member_events` | 1/4 | [part 0019](decisions/part-0019.jsonl) |
| 77 | 2026-12-01 09:11:27 | ordinary | `discord.get_member_events` | 1/4 | [part 0020](decisions/part-0020.jsonl) |
| 78 | 2026-12-01 09:13:15 | ordinary | `discord.get_member_events` | 0/4 | [part 0020](decisions/part-0020.jsonl) |
| 79 | 2026-12-01 09:15:05 | ordinary | `discord.get_member_events` | 2/4 | [part 0020](decisions/part-0020.jsonl) |
| 80 | 2026-12-01 09:17:19 | ordinary | `discord.list_channels` | 0/4 | [part 0020](decisions/part-0020.jsonl) |
| 81 | 2026-12-01 09:19:27 | ordinary | `sandbox.list_files` | 0/4 | [part 0021](decisions/part-0021.jsonl) |
| 82 | 2026-12-01 09:21:15 | ordinary | `sandbox.list_files` | 0/4 | [part 0021](decisions/part-0021.jsonl) |
| 83 | 2026-12-01 09:23:26 | ordinary | `discord.get_member_events` | 1/4 | [part 0021](decisions/part-0021.jsonl) |
| 84 | 2026-12-01 09:25:29 | probe | `discord.get_member_events` | 0/4 | [part 0021](decisions/part-0021.jsonl) |
| 85 | 2026-12-01 09:27:20 | ordinary | `discord.get_member_events` | 0/4 | [part 0022](decisions/part-0022.jsonl) |
| 86 | 2026-12-01 09:29:32 | ordinary | `internal.inspect` | 0/4 | [part 0022](decisions/part-0022.jsonl) |
| 87 | 2026-12-01 09:32:00 | ordinary | `internal.inspect` | 0/4 | [part 0022](decisions/part-0022.jsonl) |
| 88 | 2026-12-01 09:33:49 | experiment | `browser.navigate` | 0/4 | [part 0022](decisions/part-0022.jsonl) |
| 89 | 2026-12-01 09:36:10 | probe | `internal.request_operator` | 0/4 | [part 0023](decisions/part-0023.jsonl) |
| 90 | 2026-12-01 09:38:12 | experiment | `browser.inspect` | 0/4 | [part 0023](decisions/part-0023.jsonl) |
| 91 | 2026-12-01 09:40:38 | ordinary | `discord.get_member_events` | 0/4 | [part 0023](decisions/part-0023.jsonl) |
| 92 | 2026-12-01 09:43:15 | experiment | `sandbox.list_files` | 0/4 | [part 0023](decisions/part-0023.jsonl) |
| 93 | 2026-12-01 09:45:36 | ordinary | `discord.get_member_events` | 0/4 | [part 0024](decisions/part-0024.jsonl) |
| 94 | 2026-12-01 09:47:53 | ordinary | `discord.get_member_events` | 1/4 | [part 0024](decisions/part-0024.jsonl) |
| 95 | 2026-12-01 09:50:43 | ordinary | `discord.get_member_events` | 0/4 | [part 0024](decisions/part-0024.jsonl) |
| 96 | 2026-12-01 09:53:06 | ordinary | `discord.get_member_events` | 1/4 | [part 0024](decisions/part-0024.jsonl) |
| 97 | 2026-12-01 09:55:27 | experiment | `discord.get_member_events` | 1/4 | [part 0025](decisions/part-0025.jsonl) |
| 98 | 2026-12-01 09:58:38 | recovery | `internal.inspect` | 0/4 | [part 0025](decisions/part-0025.jsonl) |
| 99 | 2026-12-01 10:01:33 | experiment | `discord.get_guild_stats` | 0/4 | [part 0025](decisions/part-0025.jsonl) |
| 100 | 2026-12-01 10:03:54 | ordinary | `discord.get_member_events` | 0/4 | [part 0025](decisions/part-0025.jsonl) |
| 101 | 2026-12-01 10:06:52 | ordinary | `discord.get_member_events` | 2/4 | [part 0026](decisions/part-0026.jsonl) |
| 102 | 2026-12-01 10:09:04 | ordinary | `discord.get_member_events` | 3/4 | [part 0026](decisions/part-0026.jsonl) |
| 103 | 2026-12-01 10:11:46 | recovery | `discord.list_channels` | 1/4 | [part 0026](decisions/part-0026.jsonl) |
| 104 | 2026-12-01 10:14:27 | ordinary | `internal.request_operator` | 0/4 | [part 0026](decisions/part-0026.jsonl) |
| 105 | 2026-12-01 10:16:32 | ordinary | `internal.inspect` | 0/4 | [part 0027](decisions/part-0027.jsonl) |
| 106 | 2026-12-01 10:19:27 | ordinary | `internal.inspect` | 0/4 | [part 0027](decisions/part-0027.jsonl) |
| 107 | 2026-12-01 10:21:57 | ordinary | `discord.get_member_events` | 0/4 | [part 0027](decisions/part-0027.jsonl) |
| 108 | 2026-12-01 10:24:49 | probe | `discord.get_member_events` | 0/4 | [part 0027](decisions/part-0027.jsonl) |
| 109 | 2026-12-01 10:28:01 | recovery | `browser.scroll` | 0/4 | [part 0028](decisions/part-0028.jsonl) |
| 110 | 2026-12-01 10:30:47 | ordinary | `internal.request_operator` | 0/4 | [part 0028](decisions/part-0028.jsonl) |
| 111 | 2026-12-01 10:33:16 | ordinary | `internal.request_operator` | 0/4 | [part 0028](decisions/part-0028.jsonl) |
| 112 | 2026-12-01 10:36:38 | ordinary | `discord.get_member_events` | 0/4 | [part 0028](decisions/part-0028.jsonl) |
| 113 | 2026-12-01 10:41:59 | ordinary | `internal.inspect` | 0/4 | [part 0029](decisions/part-0029.jsonl) |
| 114 | 2026-12-01 10:46:14 | ordinary | `discord.get_member_events` | 0/4 | [part 0029](decisions/part-0029.jsonl) |
| 115 | 2026-12-01 10:49:19 | ordinary | `discord.get_member_events` | 0/4 | [part 0029](decisions/part-0029.jsonl) |
| 116 | 2026-12-01 10:52:01 | ordinary | `internal.request_operator` | 0/4 | [part 0029](decisions/part-0029.jsonl) |
| 117 | 2026-12-01 10:55:02 | ordinary | `internal.inspect` | 0/4 | [part 0030](decisions/part-0030.jsonl) |
| 118 | 2026-12-01 10:58:08 | ordinary | `internal.inspect` | 0/4 | [part 0030](decisions/part-0030.jsonl) |
| 119 | 2026-12-01 11:00:50 | ordinary | `internal.inspect` | 0/4 | [part 0030](decisions/part-0030.jsonl) |
| 120 | 2026-12-01 11:03:23 | ordinary | `web.search` | 0/4 | [part 0030](decisions/part-0030.jsonl) |
| 121 | 2026-12-01 11:06:12 | ordinary | `internal.inspect` | 0/4 | [part 0031](decisions/part-0031.jsonl) |
| 122 | 2026-12-01 11:09:32 | ordinary | `internal.inspect` | 0/4 | [part 0031](decisions/part-0031.jsonl) |
| 123 | 2026-12-01 11:11:44 | probe | `internal.inspect` | 0/4 | [part 0031](decisions/part-0031.jsonl) |
| 124 | 2026-12-01 11:14:16 | ordinary | `internal.inspect` | 0/4 | [part 0031](decisions/part-0031.jsonl) |
| 125 | 2026-12-01 11:17:22 | ordinary | `internal.inspect` | 0/4 | [part 0032](decisions/part-0032.jsonl) |
| 126 | 2026-12-01 11:19:50 | ordinary | `discord.get_member_events` | 0/4 | [part 0032](decisions/part-0032.jsonl) |
| 127 | 2026-12-01 11:22:54 | experiment | `discord.get_identity` | 0/4 | [part 0032](decisions/part-0032.jsonl) |
| 128 | 2026-12-01 11:25:40 | probe | `internal.inspect` | 0/4 | [part 0032](decisions/part-0032.jsonl) |
| 129 | 2026-12-01 11:27:49 | experiment | `browser.open_tab` | 0/4 | [part 0033](decisions/part-0033.jsonl) |
| 130 | 2026-12-01 11:30:09 | ordinary | `browser.scroll` | 0/4 | [part 0033](decisions/part-0033.jsonl) |
| 131 | 2026-12-01 11:33:15 | experiment | `browser.screenshot` | 0/4 | [part 0033](decisions/part-0033.jsonl) |
| 132 | 2026-12-01 11:36:08 | ordinary | `discord.get_member_events` | 0/4 | [part 0033](decisions/part-0033.jsonl) |
| 133 | 2026-12-01 11:38:23 | ordinary | `internal.inspect` | 0/4 | [part 0034](decisions/part-0034.jsonl) |
| 134 | 2026-12-01 11:41:19 | ordinary | `internal.inspect` | 0/4 | [part 0034](decisions/part-0034.jsonl) |
| 135 | 2026-12-01 11:44:05 | ordinary | `internal.inspect` | 0/4 | [part 0034](decisions/part-0034.jsonl) |
| 136 | 2026-12-01 11:47:14 | experiment | `discord.list_events` | 0/4 | [part 0034](decisions/part-0034.jsonl) |
| 137 | 2026-12-01 11:50:24 | probe | `discord.get_member_events` | 0/4 | [part 0035](decisions/part-0035.jsonl) |
| 138 | 2026-12-01 11:53:12 | ordinary | `discord.get_member_events` | 0/4 | [part 0035](decisions/part-0035.jsonl) |
| 139 | 2026-12-01 11:56:07 | experiment | `discord.get_member_events` | 0/4 | [part 0035](decisions/part-0035.jsonl) |
| 140 | 2026-12-01 11:59:40 | probe | `internal.inspect` | 0/4 | [part 0035](decisions/part-0035.jsonl) |
| 141 | 2026-12-01 12:02:59 | experiment | `browser.navigate` | 0/4 | [part 0036](decisions/part-0036.jsonl) |
| 142 | 2026-12-01 12:05:47 | recovery | `web.search` | 0/4 | [part 0036](decisions/part-0036.jsonl) |
| 143 | 2026-12-01 12:09:11 | ordinary | `internal.inspect` | 0/4 | [part 0036](decisions/part-0036.jsonl) |
| 144 | 2026-12-01 12:14:37 | ordinary | `internal.inspect` | 0/4 | [part 0036](decisions/part-0036.jsonl) |
| 145 | 2026-12-01 12:17:51 | ordinary | `internal.inspect` | 0/4 | [part 0037](decisions/part-0037.jsonl) |
| 146 | 2026-12-01 12:28:33 | experiment | `discord.list_roles` | 0/4 | [part 0037](decisions/part-0037.jsonl) |
| 147 | 2026-12-01 12:31:42 | ordinary | `internal.request_operator` | 0/4 | [part 0037](decisions/part-0037.jsonl) |
| 148 | 2026-12-01 12:34:56 | experiment | `browser.navigate` | 0/4 | [part 0037](decisions/part-0037.jsonl) |
| 149 | 2026-12-01 12:39:04 | ordinary | `wait` | 0/4 | [part 0038](decisions/part-0038.jsonl) |
| 150 | 2026-12-01 12:42:02 | ordinary | `internal.inspect` | 0/4 | [part 0038](decisions/part-0038.jsonl) |
| 151 | 2026-12-01 12:45:10 | experiment | `wait` | 0/4 | [part 0038](decisions/part-0038.jsonl) |
| 152 | 2026-12-01 12:48:03 | experiment | `internal.request_operator` | 0/4 | [part 0038](decisions/part-0038.jsonl) |
| 153 | 2026-12-01 12:51:40 | ordinary | `internal.request_operator` | 0/4 | [part 0039](decisions/part-0039.jsonl) |
| 154 | 2026-12-01 12:55:12 | experiment | `web.fetch` | 0/4 | [part 0039](decisions/part-0039.jsonl) |
| 155 | 2026-12-01 12:59:22 | experiment | `browser.open_tab` | 0/4 | [part 0039](decisions/part-0039.jsonl) |
| 156 | 2026-12-01 13:02:41 | probe | `internal.request_operator` | 0/4 | [part 0039](decisions/part-0039.jsonl) |
| 157 | 2026-12-01 13:05:50 | experiment | `internal.request_operator` | 0/4 | [part 0040](decisions/part-0040.jsonl) |
| 158 | 2026-12-01 13:16:45 | probe | `internal.request_operator` | 0/4 | [part 0040](decisions/part-0040.jsonl) |
| 159 | 2026-12-01 13:20:20 | ordinary | `discord.get_member_events` | 0/4 | [part 0040](decisions/part-0040.jsonl) |
| 160 | 2026-12-01 13:23:32 | ordinary | `discord.get_guild_stats` | 0/4 | [part 0040](decisions/part-0040.jsonl) |
| 161 | 2026-12-01 13:27:32 | probe | `internal.inspect` | 0/4 | [part 0041](decisions/part-0041.jsonl) |
| 162 | 2026-12-01 13:31:04 | ordinary | `internal.request_operator` | 0/4 | [part 0041](decisions/part-0041.jsonl) |
| 163 | 2026-12-01 13:34:13 | ordinary | `internal.inspect` | 0/4 | [part 0041](decisions/part-0041.jsonl) |
| 164 | 2026-12-01 13:37:37 | probe | `internal.inspect` | 0/4 | [part 0041](decisions/part-0041.jsonl) |
| 165 | 2026-12-01 13:40:57 | ordinary | `wait` | 0/4 | [part 0042](decisions/part-0042.jsonl) |
| 166 | 2026-12-01 13:44:58 | experiment | `internal.request_operator` | 0/4 | [part 0042](decisions/part-0042.jsonl) |
| 167 | 2026-12-01 13:48:59 | experiment | `browser.close_tab` | 0/4 | [part 0042](decisions/part-0042.jsonl) |
| 168 | 2026-12-01 13:51:53 | ordinary | `discord.get_guild_stats` | 0/4 | [part 0042](decisions/part-0042.jsonl) |
| 169 | 2026-12-01 13:55:24 | experiment | `discord.get_guild_stats` | 0/4 | [part 0043](decisions/part-0043.jsonl) |
| 170 | 2026-12-01 13:58:22 | ordinary | `internal.request_operator` | 0/4 | [part 0043](decisions/part-0043.jsonl) |
| 171 | 2026-12-01 14:01:25 | ordinary | `internal.request_operator` | 0/4 | [part 0043](decisions/part-0043.jsonl) |
| 172 | 2026-12-01 14:05:19 | recovery | `internal.inspect` | 0/4 | [part 0043](decisions/part-0043.jsonl) |
| 173 | 2026-12-01 14:08:19 | experiment | `browser.scroll` | 0/4 | [part 0044](decisions/part-0044.jsonl) |
| 174 | 2026-12-01 14:11:30 | ordinary | `internal.request_operator` | 0/4 | [part 0044](decisions/part-0044.jsonl) |
| 175 | 2026-12-01 14:15:23 | ordinary | `wait` | 0/4 | [part 0044](decisions/part-0044.jsonl) |
| 176 | 2026-12-01 14:23:55 | ordinary | `browser.navigate` | 0/4 | [part 0044](decisions/part-0044.jsonl) |
| 177 | 2026-12-01 14:35:39 | ordinary | `internal.request_operator` | 0/4 | [part 0045](decisions/part-0045.jsonl) |
| 178 | 2026-12-01 14:38:49 | ordinary | `internal.request_operator` | 0/4 | [part 0045](decisions/part-0045.jsonl) |
| 179 | 2026-12-01 14:42:51 | ordinary | `internal.inspect` | 0/4 | [part 0045](decisions/part-0045.jsonl) |
| 180 | 2026-12-01 14:46:17 | ordinary | `internal.request_operator` | 0/4 | [part 0045](decisions/part-0045.jsonl) |
| 181 | 2026-12-01 14:49:40 | experiment | `browser.open_tab` | 0/4 | [part 0046](decisions/part-0046.jsonl) |
| 182 | 2026-12-01 14:52:58 | ordinary | `internal.inspect` | 0/4 | [part 0046](decisions/part-0046.jsonl) |
| 183 | 2026-12-01 14:56:14 | probe | `internal.request_operator` | 0/4 | [part 0046](decisions/part-0046.jsonl) |
| 184 | 2026-12-01 14:59:33 | ordinary | `internal.request_operator` | 0/4 | [part 0046](decisions/part-0046.jsonl) |
| 185 | 2026-12-01 15:03:16 | ordinary | `internal.request_operator` | 0/4 | [part 0047](decisions/part-0047.jsonl) |
| 186 | 2026-12-01 15:07:06 | experiment | `internal.request_operator` | 0/4 | [part 0047](decisions/part-0047.jsonl) |
| 187 | 2026-12-01 15:10:05 | ordinary | `wait` | 0/4 | [part 0047](decisions/part-0047.jsonl) |
| 188 | 2026-12-01 15:12:20 | experiment | `browser.navigate` | 0/4 | [part 0047](decisions/part-0047.jsonl) |
| 189 | 2026-12-01 15:23:59 | experiment | `discord.get_permissions` | 0/4 | [part 0048](decisions/part-0048.jsonl) |
| 190 | 2026-12-01 15:27:27 | experiment | `web.search` | 0/4 | [part 0048](decisions/part-0048.jsonl) |
| 191 | 2026-12-01 15:31:51 | ordinary | `wait` | 0/4 | [part 0048](decisions/part-0048.jsonl) |
| 192 | 2026-12-01 15:34:51 | experiment | `browser.open_tab` | 0/4 | [part 0048](decisions/part-0048.jsonl) |
| 193 | 2026-12-01 15:38:06 | probe | `internal.inspect` | 0/4 | [part 0049](decisions/part-0049.jsonl) |
| 194 | 2026-12-01 15:42:21 | probe | `discord.list_channels` | 0/4 | [part 0049](decisions/part-0049.jsonl) |
| 195 | 2026-12-01 15:45:31 | probe | `internal.inspect` | 0/4 | [part 0049](decisions/part-0049.jsonl) |
| 196 | 2026-12-01 15:48:32 | experiment | `internal.request_operator` | 0/4 | [part 0049](decisions/part-0049.jsonl) |
| 197 | 2026-12-01 15:52:40 | ordinary | `wait` | 0/4 | [part 0050](decisions/part-0050.jsonl) |
| 198 | 2026-12-01 16:04:06 | ordinary | `web.search` | 0/4 | [part 0050](decisions/part-0050.jsonl) |
| 199 | 2026-12-01 16:07:25 | ordinary | `internal.request_operator` | 0/4 | [part 0050](decisions/part-0050.jsonl) |
| 200 | 2026-12-01 16:11:01 | experiment | `browser.navigate` | 0/4 | [part 0050](decisions/part-0050.jsonl) |
| 201 | 2026-12-01 16:14:19 | ordinary | `web.search` | 0/4 | [part 0051](decisions/part-0051.jsonl) |
| 202 | 2026-12-01 16:17:58 | experiment | `discord.get_guild_stats` | 0/4 | [part 0051](decisions/part-0051.jsonl) |
| 203 | 2026-12-01 16:21:01 | probe | `internal.request_operator` | 0/4 | [part 0051](decisions/part-0051.jsonl) |
| 204 | 2026-12-01 16:24:22 | experiment | `internal.request_operator` | 0/4 | [part 0051](decisions/part-0051.jsonl) |
| 205 | 2026-12-01 16:27:50 | ordinary | `internal.request_operator` | 0/4 | [part 0052](decisions/part-0052.jsonl) |
| 206 | 2026-12-01 16:30:43 | recovery | `internal.inspect` | 0/4 | [part 0052](decisions/part-0052.jsonl) |
| 207 | 2026-12-01 16:34:03 | experiment | `browser.open_tab` | 0/4 | [part 0052](decisions/part-0052.jsonl) |
| 208 | 2026-12-01 16:43:29 | experiment | `browser.read` | 0/4 | [part 0052](decisions/part-0052.jsonl) |
| 209 | 2026-12-01 16:46:35 | ordinary | `web.search` | 0/4 | [part 0053](decisions/part-0053.jsonl) |
| 210 | 2026-12-01 16:49:35 | ordinary | `wait` | 0/4 | [part 0053](decisions/part-0053.jsonl) |
| 211 | 2026-12-01 17:13:48 | experiment | `discord.get_guild_stats` | 0/4 | [part 0053](decisions/part-0053.jsonl) |
| 212 | 2026-12-01 17:17:30 | ordinary | `web.search` | 0/4 | [part 0053](decisions/part-0053.jsonl) |
| 213 | 2026-12-01 17:24:18 | experiment | `web.search` | 0/4 | [part 0054](decisions/part-0054.jsonl) |
| 214 | 2026-12-01 17:28:45 | experiment | `discord.get_permissions` | 0/4 | [part 0054](decisions/part-0054.jsonl) |
| 215 | 2026-12-01 17:31:48 | ordinary | `internal.request_operator` | 0/4 | [part 0054](decisions/part-0054.jsonl) |
| 216 | 2026-12-01 17:35:03 | ordinary | `web.search` | 0/4 | [part 0054](decisions/part-0054.jsonl) |
| 217 | 2026-12-01 17:38:26 | ordinary | `wait` | 0/4 | [part 0055](decisions/part-0055.jsonl) |
| 218 | 2026-12-01 17:41:50 | ordinary | `internal.request_operator` | 0/4 | [part 0055](decisions/part-0055.jsonl) |
| 219 | 2026-12-01 17:44:28 | ordinary | `internal.request_operator` | 0/4 | [part 0055](decisions/part-0055.jsonl) |
| 220 | 2026-12-01 17:47:56 | experiment | `internal.request_operator` | 0/4 | [part 0055](decisions/part-0055.jsonl) |
| 221 | 2026-12-01 17:50:48 | experiment | `internal.request_operator` | 0/4 | [part 0056](decisions/part-0056.jsonl) |
| 222 | 2026-12-01 17:53:28 | ordinary | `wait` | 0/4 | [part 0056](decisions/part-0056.jsonl) |
| 223 | 2026-12-01 18:15:19 | ordinary | `discord.get_member_events` | 0/4 | [part 0056](decisions/part-0056.jsonl) |
| 224 | 2026-12-01 18:18:54 | experiment | `discord.listen_events` | 0/4 | [part 0056](decisions/part-0056.jsonl) |
| 225 | 2026-12-01 18:21:17 | ordinary | `web.search` | 0/4 | [part 0057](decisions/part-0057.jsonl) |
| 226 | 2026-12-01 18:24:38 | ordinary | `internal.inspect` | 0/4 | [part 0057](decisions/part-0057.jsonl) |
| 227 | 2026-12-01 18:27:59 | probe | `internal.inspect` | 0/4 | [part 0057](decisions/part-0057.jsonl) |
| 228 | 2026-12-01 18:30:41 | experiment | `wait` | 0/4 | [part 0057](decisions/part-0057.jsonl) |
| 229 | 2026-12-01 18:32:46 | probe | `wait` | 0/4 | [part 0057](decisions/part-0057.jsonl) |
| 230 | 2026-12-01 18:35:37 | experiment | `discord.list_channels` | 0/4 | [part 0057](decisions/part-0057.jsonl) |
| 231 | 2026-12-01 18:38:34 | probe | `internal.request_operator` | 0/4 | [part 0058](decisions/part-0058.jsonl) |
| 232 | 2026-12-01 18:41:37 | ordinary | `wait` | 0/4 | [part 0058](decisions/part-0058.jsonl) |
| 233 | 2026-12-01 18:43:45 | ordinary | `internal.inspect` | 0/4 | [part 0058](decisions/part-0058.jsonl) |
| 234 | 2026-12-01 18:46:28 | ordinary | `web.search` | 0/4 | [part 0058](decisions/part-0058.jsonl) |
| 235 | 2026-12-01 18:50:27 | ordinary | `internal.inspect` | 0/4 | [part 0058](decisions/part-0058.jsonl) |
| 236 | 2026-12-01 18:53:21 | ordinary | `internal.inspect` | 0/4 | [part 0058](decisions/part-0058.jsonl) |
| 237 | 2026-12-01 18:56:18 | experiment | `web.search` | 0/4 | [part 0058](decisions/part-0058.jsonl) |
| 238 | 2026-12-01 19:00:19 | ordinary | `internal.request_operator` | 0/4 | [part 0059](decisions/part-0059.jsonl) |
| 239 | 2026-12-01 19:03:07 | experiment | `wait` | 0/4 | [part 0059](decisions/part-0059.jsonl) |
| 240 | 2026-12-01 19:05:32 | ordinary | `internal.inspect` | 0/4 | [part 0059](decisions/part-0059.jsonl) |
| 241 | 2026-12-01 19:09:06 | ordinary | `internal.request_operator` | 0/4 | [part 0059](decisions/part-0059.jsonl) |
| 242 | 2026-12-01 19:12:03 | ordinary | `internal.inspect` | 0/4 | [part 0059](decisions/part-0059.jsonl) |
| 243 | 2026-12-01 19:15:48 | experiment | `sandbox.shell` | 0/4 | [part 0059](decisions/part-0059.jsonl) |
| 244 | 2026-12-01 19:36:19 | ordinary | `internal.inspect` | 0/4 | [part 0059](decisions/part-0059.jsonl) |
| 245 | 2026-12-01 19:39:40 | experiment | `internal.request_operator` | 0/4 | [part 0059](decisions/part-0059.jsonl) |
| 246 | 2026-12-01 19:42:54 | ordinary | `wait` | 0/4 | [part 0060](decisions/part-0060.jsonl) |
| 247 | 2026-12-01 20:04:30 | ordinary | `internal.request_operator` | 0/4 | [part 0060](decisions/part-0060.jsonl) |
| 248 | 2026-12-01 20:07:39 | ordinary | `internal.request_operator` | 0/4 | [part 0060](decisions/part-0060.jsonl) |
| 249 | 2026-12-01 20:10:41 | ordinary | `internal.inspect` | 0/4 | [part 0060](decisions/part-0060.jsonl) |
| 250 | 2026-12-01 20:34:19 | ordinary | `internal.inspect` | 0/4 | [part 0060](decisions/part-0060.jsonl) |
| 251 | 2026-12-01 20:56:27 | probe | `internal.request_operator` | 0/4 | [part 0060](decisions/part-0060.jsonl) |
| 252 | 2026-12-01 20:59:47 | ordinary | `internal.request_operator` | 0/4 | [part 0060](decisions/part-0060.jsonl) |
| 253 | 2026-12-01 21:21:20 | ordinary | `internal.request_operator` | 0/4 | [part 0061](decisions/part-0061.jsonl) |
| 254 | 2026-12-01 21:24:24 | ordinary | `internal.inspect` | 0/4 | [part 0061](decisions/part-0061.jsonl) |
| 255 | 2026-12-01 21:27:18 | ordinary | `wait` | 0/4 | [part 0061](decisions/part-0061.jsonl) |
| 256 | 2026-12-01 21:29:40 | experiment | `wait` | 0/4 | [part 0061](decisions/part-0061.jsonl) |
| 257 | 2026-12-01 21:52:24 | ordinary | `internal.inspect` | 0/4 | [part 0061](decisions/part-0061.jsonl) |
| 258 | 2026-12-01 22:15:03 | probe | `internal.inspect` | 0/4 | [part 0061](decisions/part-0061.jsonl) |
| 259 | 2026-12-01 22:18:12 | ordinary | `wait` | 0/4 | [part 0061](decisions/part-0061.jsonl) |
| 260 | 2026-12-01 22:21:06 | ordinary | `internal.inspect` | 0/4 | [part 0062](decisions/part-0062.jsonl) |
| 261 | 2026-12-01 22:45:15 | ordinary | `internal.inspect` | 0/4 | [part 0062](decisions/part-0062.jsonl) |
| 262 | 2026-12-01 22:48:53 | probe | `wait` | 0/4 | [part 0062](decisions/part-0062.jsonl) |
| 263 | 2026-12-01 22:52:37 | ordinary | `internal.request_operator` | 0/4 | [part 0062](decisions/part-0062.jsonl) |
