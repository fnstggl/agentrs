# CAM Live run 20: `discord-100-live-20261205T204716Z`

CAM's own recorded logs of live run 20 (objective discord-100-live), exported from the run directory unchanged except for the scrub described in [../README.md](../README.md). JSON Lines; each file is split into parts of at most 900 kB (whole lines).

## Files

### decisions.jsonl — 110 lines, 18.1 MB, 23 part(s)

one line per decision: the candidates considered (with their provenance), CAM's native reasoning (each sample's beginning and end), the backbone's proposals, the selection rule's probabilities (LCL: p_base, utilities, support, the ordinary / experiment / probe / diverse distributions, the mode drawn), the chosen action, predictions and the decision diagnostics (timing, offer, prompt fit).

[part-0001.jsonl](decisions/part-0001.jsonl) (1-7), [part-0002.jsonl](decisions/part-0002.jsonl) (8-11), [part-0003.jsonl](decisions/part-0003.jsonl) (12-14), [part-0004.jsonl](decisions/part-0004.jsonl) (15-19), [part-0005.jsonl](decisions/part-0005.jsonl) (20-24), [part-0006.jsonl](decisions/part-0006.jsonl) (25-29), [part-0007.jsonl](decisions/part-0007.jsonl) (30-34), [part-0008.jsonl](decisions/part-0008.jsonl) (35-40), [part-0009.jsonl](decisions/part-0009.jsonl) (41-45), [part-0010.jsonl](decisions/part-0010.jsonl) (46-51), [part-0011.jsonl](decisions/part-0011.jsonl) (52-55), [part-0012.jsonl](decisions/part-0012.jsonl) (56-59), [part-0013.jsonl](decisions/part-0013.jsonl) (60-66), [part-0014.jsonl](decisions/part-0014.jsonl) (67-71), [part-0015.jsonl](decisions/part-0015.jsonl) (72-76), [part-0016.jsonl](decisions/part-0016.jsonl) (77-79), [part-0017.jsonl](decisions/part-0017.jsonl) (80-84), [part-0018.jsonl](decisions/part-0018.jsonl) (85-88), [part-0019.jsonl](decisions/part-0019.jsonl) (89-93), [part-0020.jsonl](decisions/part-0020.jsonl) (94-97), [part-0021.jsonl](decisions/part-0021.jsonl) (98-101), [part-0022.jsonl](decisions/part-0022.jsonl) (102-106), [part-0023.jsonl](decisions/part-0023.jsonl) (107-110)

### events.jsonl — 2189 lines, 3.4 MB, 4 part(s)

the runtime's event log: actions started and their results, observations, authorization decisions, verified outcomes, budget reviews, checkpoints, operator commands, errors.

[part-0001.jsonl](events/part-0001.jsonl) (1-577), [part-0002.jsonl](events/part-0002.jsonl) (578-1058), [part-0003.jsonl](events/part-0003.jsonl) (1059-1640), [part-0004.jsonl](events/part-0004.jsonl) (1641-2189)

### learning_updates.jsonl — 496 lines, 1.1 MB, 2 part(s)

every neural learning update: losses, gradient norms, parameter groups, behavioural change.

[part-0001.jsonl](learning_updates/part-0001.jsonl) (1-413), [part-0002.jsonl](learning_updates/part-0002.jsonl) (414-496)

### meta_updates.jsonl — 110 lines, 0.1 MB, 1 part(s)

updates of the learned reward (meta-learning).

[part-0001.jsonl](meta_updates/part-0001.jsonl) (1-110)

### predictions.jsonl — 9797 lines, 11.0 MB, 13 part(s)

the predictions registered for later verification and their resolution.

[part-0001.jsonl](predictions/part-0001.jsonl) (1-809), [part-0002.jsonl](predictions/part-0002.jsonl) (810-1607), [part-0003.jsonl](predictions/part-0003.jsonl) (1608-2409), [part-0004.jsonl](predictions/part-0004.jsonl) (2410-3214), [part-0005.jsonl](predictions/part-0005.jsonl) (3215-4019), [part-0006.jsonl](predictions/part-0006.jsonl) (4020-4828), [part-0007.jsonl](predictions/part-0007.jsonl) (4829-5641), [part-0008.jsonl](predictions/part-0008.jsonl) (5642-6428), [part-0009.jsonl](predictions/part-0009.jsonl) (6429-7238), [part-0010.jsonl](predictions/part-0010.jsonl) (7239-8036), [part-0011.jsonl](predictions/part-0011.jsonl) (8037-8841), [part-0012.jsonl](predictions/part-0012.jsonl) (8842-9646), [part-0013.jsonl](predictions/part-0013.jsonl) (9647-9797)

### obstacles.jsonl — 104 lines, 0.2 MB, 1 part(s)

obstacles CAM met (refusals, unavailable resources, failures) as recorded.

[part-0001.jsonl](obstacles/part-0001.jsonl) (1-104)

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
| 37 | 2026-12-05 22:58:33 | ordinary | `internal.request_operator` | 2/4 | [part 0008](decisions/part-0008.jsonl) |
| 38 | 2026-12-05 22:59:46 | probe | `browser.navigate` | 0/0 | [part 0008](decisions/part-0008.jsonl) |
| 39 | 2026-12-05 23:01:26 | ordinary | `browser.navigate` | 4/4 | [part 0008](decisions/part-0008.jsonl) |
| 40 | 2026-12-05 23:02:10 | ordinary | `discord.send_message` | 0/0 | [part 0008](decisions/part-0008.jsonl) |
| 41 | 2026-12-05 23:05:02 | experiment | `discord.get_identity` | 4/4 | [part 0009](decisions/part-0009.jsonl) |
| 42 | 2026-12-05 23:05:44 | experiment | `browser.navigate` | 0/0 | [part 0009](decisions/part-0009.jsonl) |
| 43 | 2026-12-05 23:08:30 | experiment | `browser.download` | 4/4 | [part 0009](decisions/part-0009.jsonl) |
| 44 | 2026-12-05 23:14:40 | ordinary | `web.fetch` | 4/4 | [part 0009](decisions/part-0009.jsonl) |
| 45 | 2026-12-05 23:17:27 | ordinary | `browser.inspect` | 4/4 | [part 0009](decisions/part-0009.jsonl) |
| 46 | 2026-12-05 23:19:48 | ordinary | `discord.send_message` | 4/4 | [part 0010](decisions/part-0010.jsonl) |
| 47 | 2026-12-05 23:24:02 | probe | `discord.list_channels` | 0/4 | [part 0010](decisions/part-0010.jsonl) |
| 48 | 2026-12-05 23:25:53 | ordinary | `discord.get_guild_stats` | 4/4 | [part 0010](decisions/part-0010.jsonl) |
| 49 | 2026-12-05 23:26:47 | experiment | `discord.get_member_events` | 0/0 | [part 0010](decisions/part-0010.jsonl) |
| 50 | 2026-12-05 23:27:36 | experiment | `discord.list_invites` | 0/0 | [part 0010](decisions/part-0010.jsonl) |
| 51 | 2026-12-05 23:28:26 | experiment | `web.fetch` | 0/0 | [part 0010](decisions/part-0010.jsonl) |
| 52 | 2026-12-05 23:31:52 | recovery | `internal.inspect` | 4/4 | [part 0011](decisions/part-0011.jsonl) |
| 53 | 2026-12-05 23:32:57 | experiment | `web.fetch` | 0/0 | [part 0011](decisions/part-0011.jsonl) |
| 54 | 2026-12-05 23:36:08 | experiment | `browser.open_tab` | 4/4 | [part 0011](decisions/part-0011.jsonl) |
| 55 | 2026-12-05 23:39:58 | ordinary | `browser.navigate` | 3/4 | [part 0011](decisions/part-0011.jsonl) |
| 56 | 2026-12-05 23:43:39 | ordinary | `browser.navigate` | 4/4 | [part 0012](decisions/part-0012.jsonl) |
| 57 | 2026-12-05 23:45:47 | ordinary | `browser.inspect` | 4/4 | [part 0012](decisions/part-0012.jsonl) |
| 58 | 2026-12-05 23:49:38 | ordinary | `browser.navigate` | 3/4 | [part 0012](decisions/part-0012.jsonl) |
| 59 | 2026-12-05 23:54:03 | experiment | `browser.navigate` | 1/4 | [part 0012](decisions/part-0012.jsonl) |
| 60 | 2026-12-05 23:58:57 | experiment | `discord.list_events` | 2/4 | [part 0013](decisions/part-0013.jsonl) |
| 61 | 2026-12-06 00:03:47 | ordinary | `discord.get_guild_stats` | 3/4 | [part 0013](decisions/part-0013.jsonl) |
| 62 | 2026-12-06 00:04:34 | ordinary | `discord.list_channels` | 0/0 | [part 0013](decisions/part-0013.jsonl) |
| 63 | 2026-12-06 00:05:17 | experiment | `discord.get_member_events` | 0/0 | [part 0013](decisions/part-0013.jsonl) |
| 64 | 2026-12-06 00:06:05 | experiment | `discord.list_invites` | 0/0 | [part 0013](decisions/part-0013.jsonl) |
| 65 | 2026-12-06 00:06:55 | experiment | `discord.get_guild_settings` | 0/0 | [part 0013](decisions/part-0013.jsonl) |
| 66 | 2026-12-06 00:11:38 | recovery | `discord.listen_events` | 2/4 | [part 0013](decisions/part-0013.jsonl) |
| 67 | 2026-12-06 00:15:39 | recovery | `web.fetch` | 0/4 | [part 0014](decisions/part-0014.jsonl) |
| 68 | 2026-12-06 00:23:21 | ordinary | `browser.navigate` | 4/4 | [part 0014](decisions/part-0014.jsonl) |
| 69 | 2026-12-06 00:25:54 | ordinary | `browser.navigate` | 4/4 | [part 0014](decisions/part-0014.jsonl) |
| 70 | 2026-12-06 00:28:20 | recovery | `browser.fill` | 4/4 | [part 0014](decisions/part-0014.jsonl) |
| 71 | 2026-12-06 00:29:24 | ordinary | `browser.fill` | 0/0 | [part 0014](decisions/part-0014.jsonl) |
| 72 | 2026-12-06 00:30:36 | experiment | `browser.fill` | 4/4 | [part 0015](decisions/part-0015.jsonl) |
| 73 | 2026-12-06 00:33:06 | experiment | `discord.list_roles` | 4/4 | [part 0015](decisions/part-0015.jsonl) |
| 74 | 2026-12-06 00:37:06 | ordinary | `discord.get_member_events` | 2/4 | [part 0015](decisions/part-0015.jsonl) |
| 75 | 2026-12-06 00:38:14 | ordinary | `discord.get_guild_stats` | 0/0 | [part 0015](decisions/part-0015.jsonl) |
| 76 | 2026-12-06 00:39:08 | experiment | `publish.status` | 0/0 | [part 0015](decisions/part-0015.jsonl) |
| 77 | 2026-12-06 00:44:48 | probe | `sandbox.write_file` | 2/4 | [part 0016](decisions/part-0016.jsonl) |
| 78 | 2026-12-06 00:49:51 | experiment | `browser.open_tab` | 4/4 | [part 0016](decisions/part-0016.jsonl) |
| 79 | 2026-12-06 00:54:56 | ordinary | `browser.close_tab` | 4/4 | [part 0016](decisions/part-0016.jsonl) |
| 80 | 2026-12-06 01:00:13 | ordinary | `publish.draft` | 4/4 | [part 0017](decisions/part-0017.jsonl) |
| 81 | 2026-12-06 01:07:09 | ordinary | `account.list` | 1/4 | [part 0017](decisions/part-0017.jsonl) |
| 82 | 2026-12-06 01:08:24 | ordinary | `discord.list_channels` | 0/0 | [part 0017](decisions/part-0017.jsonl) |
| 83 | 2026-12-06 01:11:33 | experiment | `browser.inspect` | 4/4 | [part 0017](decisions/part-0017.jsonl) |
| 84 | 2026-12-06 01:12:38 | experiment | `browser.inspect` | 0/0 | [part 0017](decisions/part-0017.jsonl) |
| 85 | 2026-12-06 01:18:56 | ordinary | `browser.navigate` | 4/4 | [part 0018](decisions/part-0018.jsonl) |
| 86 | 2026-12-06 01:25:12 | ordinary | `web.fetch` | 4/4 | [part 0018](decisions/part-0018.jsonl) |
| 87 | 2026-12-06 01:30:08 | recovery | `publish.draft` | 3/4 | [part 0018](decisions/part-0018.jsonl) |
| 88 | 2026-12-06 01:32:50 | ordinary | `publish.preview` | 4/4 | [part 0018](decisions/part-0018.jsonl) |
| 89 | 2026-12-06 01:36:42 | ordinary | `publish.submit` | 4/4 | [part 0019](decisions/part-0019.jsonl) |
| 90 | 2026-12-06 01:41:40 | ordinary | `web.fetch` | 4/4 | [part 0019](decisions/part-0019.jsonl) |
| 91 | 2026-12-06 01:49:48 | ordinary | `discord.get_member_events` | 2/4 | [part 0019](decisions/part-0019.jsonl) |
| 92 | 2026-12-06 01:50:55 | experiment | `discord.get_guild_stats` | 0/0 | [part 0019](decisions/part-0019.jsonl) |
| 93 | 2026-12-06 01:52:03 | ordinary | `discord.list_channels` | 0/0 | [part 0019](decisions/part-0019.jsonl) |
| 94 | 2026-12-06 01:56:17 | experiment | `discord.get_guild_settings` | 3/4 | [part 0020](decisions/part-0020.jsonl) |
| 95 | 2026-12-06 02:01:30 | experiment | `discord.listen_events` | 2/4 | [part 0020](decisions/part-0020.jsonl) |
| 96 | 2026-12-06 02:03:03 | ordinary | `discord.list_invites` | 4/4 | [part 0020](decisions/part-0020.jsonl) |
| 97 | 2026-12-06 02:04:07 | recovery | `publish.get_analytics` | 0/0 | [part 0020](decisions/part-0020.jsonl) |
| 98 | 2026-12-06 02:07:59 | ordinary | `browser.navigate` | 1/4 | [part 0021](decisions/part-0021.jsonl) |
| 99 | 2026-12-06 02:12:37 | ordinary | `browser.navigate` | 4/4 | [part 0021](decisions/part-0021.jsonl) |
| 100 | 2026-12-06 02:15:26 | ordinary | `browser.navigate` | 4/4 | [part 0021](decisions/part-0021.jsonl) |
| 101 | 2026-12-06 02:21:50 | ordinary | `browser.navigate` | 4/4 | [part 0021](decisions/part-0021.jsonl) |
| 102 | 2026-12-06 02:26:29 | ordinary | `discord.get_member_events` | 0/4 | [part 0022](decisions/part-0022.jsonl) |
| 103 | 2026-12-06 02:27:36 | experiment | `discord.list_channels` | 0/0 | [part 0022](decisions/part-0022.jsonl) |
| 104 | 2026-12-06 02:28:38 | ordinary | `discord.get_guild_settings` | 0/0 | [part 0022](decisions/part-0022.jsonl) |
| 105 | 2026-12-06 02:33:05 | recovery | `browser.inspect` | 4/4 | [part 0022](decisions/part-0022.jsonl) |
| 106 | 2026-12-06 02:38:26 | recovery | `sandbox.python` | 3/4 | [part 0022](decisions/part-0022.jsonl) |
| 107 | 2026-12-06 02:40:05 | ordinary | `sandbox.read_file` | 4/4 | [part 0023](decisions/part-0023.jsonl) |
| 108 | 2026-12-06 02:41:22 | ordinary | `sandbox.read_file` | 0/0 | [part 0023](decisions/part-0023.jsonl) |
| 109 | 2026-12-06 02:45:30 | experiment | `discord.modify_guild` | 3/4 | [part 0023](decisions/part-0023.jsonl) |
| 110 | 2026-12-06 02:48:23 | ordinary | `browser.navigate` | 4/4 | [part 0023](decisions/part-0023.jsonl) |
