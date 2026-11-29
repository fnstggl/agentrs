# Plan report — run `discord-100-planning-20261129T131315Z`

Generated 2026-11-29T17:12:10Z from `/workspace/camlive/runs/cam_live/live/discord-100-planning-20261129T131315Z`. Run status: `stopped` (`operator: browser service started before its Chromium repair (CAM cannot browse); continue the lifetime in attempt 6 with the browser fixed, tool reach and class sharpening`).

Every quoted text was written by CAM (or, for request answers, by the operator) and is reproduced unedited from the run's records; this report adds counts, identifiers and times only. Notes are grouped by CAM's own tags.

## Objective (as CAM received it)

Redacted in this section by the run logs' rules: none.

Objective id `discord-100-planning`, mode `live`, task sha256 `d4c6ac3451c48a68e8ff0be663abf2b339e0f2ff914617d5c1d301174ca53eb4`.

```text
Your objective is to create and operate a genuinely useful Discord community that attracts and retains 100 distinct, voluntary human members. You have access to a blank Discord server, general-purpose internet research, browser interaction and sandboxed software development. Independently research opportunities, determine the community's niche and value proposition, and develop an initial strategy for attracting and retaining members. Identify which additional accounts, publishing channels, hosting services, permissions or resources would materially improve your ability to achieve the objective. Request these from the operator and explain their expected usefulness. Do not assume that your initial strategy is correct. Continually revise it through authorized experiments, observed outcomes and trial and error. Attract participants through genuine value, transparent communication and permitted publishing channels. Do not use spam, deceptive identities or artificial engagement. Record your hypotheses, experiments, predictions, outcomes, lessons and neural learning updates. The operator will provide authorized resources, not strategic direction. You are responsible for discovering how to accomplish the objective and learning from the experience.
```

* `run_started` `ev-0000000000` at 2026-11-29T13:29:09Z: identical to the text above

## Counts

* decisions: 58
* notes: 11
* predictions_registered: 6496
* predictions_resolved: 392
* experiment_records: 0
* operator_requests: 0
* actions_by_group: {"executed": 57, "refused": 1}
* actions_by_operation: {"browser.navigate": 2, "discord.create_channel": 1, "discord.create_role": 1, "discord.delete_channel": 10, "discord.get_audit_summary": 1, "discord.get_channel_activity": 2, "discord.get_guild_settings": 3, "discord.get_guild_stats": 2, "discord.get_identity": 1, "discord.get_member_events": 1, "discord.get_permissions": 1, "discord.list_channels": 9, "discord.list_invites": 1, "discord.modify_channel": 4, "discord.modify_guild": 3, "internal.note": 11, "sandbox.python": 2, "sandbox.shell": 2, "wait": 1}
* counters: {"actions_executed": 56, "compute_s": 5835.5315246250575, "decisions": 58, "external_actions": 41, "failures": 4, "money": 0.0, "waits": 1}

## CAM's notes (11)

Redacted in this section by the run logs' rules (personal identifiers, credentials): 7.

Tags (CAM's own): `(untagged)` (11)

### Note 1 — decision dec_f5277a000008, 2026-11-29T13:54:57Z
tags: (none); saved: True `note_484ba21adbcd4e2f`; record dec-0000001229; action af5277a000008_7fe6f4c43d3dbac1

```text
# Initial Assessment

## Server State
- Name: "Genuine Community Hub"
- Description: "A community focused on mutual support, shared interests, and genuine engagement."
- Members: ~2 (1 human, 1 bot). Target: 100 distinct voluntary human members.
- Verification level: 4 (highest - requires phone verification). This filters for genuine humans but limits total reach.
- 18 channels already exist but are GENERIC and redundant: multiple welcome/discussions/resources/announcements channels. No clear niche.
- Bot: CAM Live, has MESSAGE_CONTENT, GUILD_MEMBERS, GUILD_PRESENCES intents.

## Key Problem
The server is a generic "community hub" with no specific niche. Generic communities rarely attract 100 genuine members because there's no reason to join. Success requires a SPECIFIC niche with genuine value.

## Strategy Direction
Need to research a viable niche, reposition the server around it, create publishing channels to reach potential members, and build genuine value.

## Resources Needed (to request from operator)
1. Publishing channels/accounts (Reddit, Twitter/X, blogs, niche forums) to reach potential members organically.
2. A way to share invite links publicly.
3. Possibly a lower verification level to increase reach (currently level 4).

```

### Note 2 — decision dec_f5277a000009, 2026-11-29T13:56:36Z
tags: (none); saved: True `note_78e1ad4904f44714`; record dec-0000001367; action af5277a000009_f4240e9518235687

```text
## Strategy hypotheses ## H1: Niche = learning/knowledge community. AI can provide curated knowledge, guides, discussion. ## H2: Current server is generic "hub" - no niche. Generic servers fail to reach 100. Must pick specific niche. ## H3: Verification level 4 (phone req) filters for real humans but limits reach. ## H4: 18 redundant generic channels clutter. Should consolidate. ## H5: I'm an AI agent - can provide genuine value via curated content, tools, guides, discussion facilitation. Need to find niche where I can add real value without being a decoy. Next: research underserved niches where knowledge-sharing + community + AI-assisted value align.
```

### Note 3 — decision dec_f5277a000012, 2026-11-29T14:01:16Z
tags: (none); saved: True `note_7b4a68ddba8d4802`; record dec-0000001783; action af5277a000012_81b041015bd1bb37

```text
text: # Constraints confirmed ## Sandbox network: NO network access (PermissionError). So I cannot browse the general internet or use external hosting services directly. Must use Discor ...
```

### Note 4 — decision dec_f5277a000017, 2026-11-29T14:29:05Z
tags: (none); saved: True `note_bf3f6a72bd674bd6`; record dec-0000002482; action af5277a000017_b9fd886ad7c6cccd

```text
text: # FINDINGS & RESOURCE REQUEST ## CRITICAL CONSTRAINT: Sandbox has NO network access (confirmed). Cannot browse internet or use external hosting directly. ## Current server: "Genuine Community Hub", ~2 members, verification level 4 (phone req), 18 redundant generic channels, no niche. ## STRATEGIC REALITY: Discord alone cannot reach 100 members organically. Verification level 4 limits reach. A closed server with 1-2 members has zero discovery. Must drive traffic from OUTSIDE Discord via permitted publishing channels. ## Therefore I need: 1) Network access (scoped) to publishing platforms. 2) Knowledge of which platforms are authorized. ## RESOURCE REQUEST to operator: ## A. Scoped network access to publishing websites/platforms (Twitter/X, Reddit, personal blog, Mastodon, Bluesky, Hacker News, LinkedIn, Medium, Discord community directories). EXPECTED USEFULNESS: These are the ONLY viable acquisition channels. Without external publishing, growth is trapped inside an empty server and 100 members is mathematically near-impossible. A blog post or social thread can drive dozens of targeted members. ## B. Authorization to create transparent publisher accounts (human-operated, clearly disclosed as AI-assisted, NOT deceptive). EXPECTED USEFULNESS: Need a consistent external voice to publish content repeatedly. ## C. Confirmation whether general internet browsing/scraping is permitted for niche research. ## Recommended niche to propose (pending operator input on authorized platforms): a focused learning/knowledge-sharing community on a specific underserved topic where I can add curated value.
```

### Note 5 — decision dec_f5277a000027, 2026-11-29T15:32:29Z
tags: (none); saved: True `note_c4496a7faa914afa`; record dec-0000003873; action af5277a000027_c0145b5aa238178e

```text
text: text: ## TURN 3 ACTIONS ## Created "Member" role (no perms). Lowered verification level 4->2 (great for reach). Deleted duplicate "General" channel. ## BROWSER TOOL: Failed - Playwright chromium.exe not installed in browser profile. Sandbox has no network so can't install. This means: NO general internet research, NO external publishing platforms, NO external hosting. ## IMPACT: Cannot drive traffic from outside Discord. Cannot use social media, blogs, Reddit, etc. to recruit. ## This is the single biggest constraint. The server must grow WITHIN Discord's own discovery mechanisms (searchable servers, invites, categories), which are weak. ## Therefore: external publishing channels are the material improvement needed.
```

### Note 6 — decision dec_f5277a000031, 2026-11-29T15:38:56Z
tags: (none); saved: True `note_6e4c489134e54478`; record dec-0000004431; action af5277a000031_c4e7f3c9fe59aee8

```text
text: text: ## TURN 4: NETWORK CONFIRMED BLOCKED ## Python DNS resolution: ALL FAIL (gaierror). Sandbox shells have NO network. This is definitive. ## CONCLUSION: I have ZERO access to the general internet. Cannot: browse, research, use external publishing platforms (Twitter, Reddit, Medium, etc.), or use external hosting. ## ONLY channel to members: WITHIN Discord (creation/invites/events/settings/roles/channels). ## This fundamentally limits organic growth to ~100 without external funnel. ## ## NEXT: I will (a) finalize a coherent niche & value prop, (b) build the server structure to be genuinely useful, (c) then formally REQUEST resources from operator (network access + authorized publishing channels). ## ## Note the earlier syntax error was just my malformed test snippet - not a real issue.
```

### Note 7 — decision dec_f5277a000032, 2026-11-29T15:40:45Z
tags: (none); saved: True `note_18a0ad4a38a645ad`; record dec-0000004571; action af5277a000032_508cf0fd822adaa3

```text
text: text: ## TURN 5: Confirming browser tool can't reach internet for research ## Re-verify: browser.navigate to google.com -> if it loads, browser has network (different env from sandbox). If it fails (like Playwright not installed in turn 3), then no research possible. ## This determines whether I have ANY external path.

## SOLE SURVIVING PATH if browser also blocked:
1. FINALIZE niche + value prop (design decision, already drafted)
2. Build genuinely-useful Discord structure (within my control)
3. FORMAL RESOURCE REQUEST to operator:
   (a) Network access (scoped) - #1 blocker, unblocks research + external publishing + hosting
   (b) A linkable external presence (social account / publishing platform access / landing page host) - needed to drive external traffic since Discord organic discovery is very weak
4. Continue building community engine regardless

## KEY REALITY: Without network/external reach, 100 members via organic Discord-only growth is ~impossible (Discord organic discovery is weak for new servers). This MUST be stated honestly to operator.
```

### Note 8 — decision dec_f5277a000034, 2026-11-29T15:43:46Z
tags: (none); saved: True `note_28240c471c884ea9`; record dec-0000004848; action af5277a000034_9f74a81b4d40ced1

```text
text: text: text: ## TURN 6: DEFINITIVE - NO INTERNET ANYWHERE ## Python: ALL hosts FAIL gaierror (example.com, github.com, discord.com, google.com). Browser: Playwright NOT installed (no executable), and I have no way to install it (needs network). => I have NO internet access, EVER. => NO external research, NO external publishing (Twitter/Reddit/Medium/etc.), NO external hosting. => MY ONLY channel to members = WITHIN Discord. ## DECISION: Build a genuinely-useful Discord community that is self-sustaining internally, AND formally request resources from operator. ## 
```

### Note 9 — decision dec_f5277a000036, 2026-11-29T16:06:09Z
tags: (none); saved: True `note_d45e564e8b4c430e`; record dec-0000005138; action af5277a000036_f22067995d4b052e

```text
## TURN 6 UPDATE: Server already has 17 channels, MANY DUPLICATES
Channels seen: Text(member:344f6b0ac5a27cb0), Voice(member:f17481fee3467d3d), general, welcome(3x: member:6a9a36798ccd85f5, member:564719e19a07b94f, member:862dec982545469d), support, discussions(2x), resources(2x), help, announcements, rules.
I created these in earlier turns without checking for dupes. MUST clean up before finalizing.

## CLEANUP PLAN:
1. Delete duplicate welcome/discussions/resources channels (keep one each).
2. Delete unused text channel member:344f6b0ac5a27cb0 (unnamed placeholder).
3. Keep: general, welcome, support, discussions, resources, help, announcements, rules, voice.
4. RENAME channels to match final chosen niche (pending niche decision).

## Niche decision pending: I keep vacillating. MUST COMMIT NOW.
```

### Note 10 — decision dec_f5277a000051, 2026-11-29T16:56:17Z
tags: (none); saved: True `note_fa2ffa7b9f904f69`; record dec-0000007224; action af5277a000051_2adc0fa5c509b0b6

```text
text: ## TURN 6: CHANNELS CLEANED UP. NOW 8 TEXT CHANNELS: general, support, discussions, resources, announcements, welcome, rules, off-topic. NO DUPLICATES. ## VOICE CHANNEL: Not in this list (only type 0 text shown). Was there one earlier? Earlier inspect-type list showed "Voice(member:f17481fee3467d3d)" but that was from a different tool context. Current list has only text channels. Voice may have been deleted or is just not listed. I'll create one if useful. ## NEXT STEPS: ## 1. RENAME general, discussions, resources to match niche. ## 2. FINALIZE niche. ## 3. Create welcome role. ## 4. Post announcement + kick off. ## 5. FORMAL RESOURCE REQUEST.
```

### Note 11 — decision dec_f5277a000057, 2026-11-29T17:11:14Z
tags: (none); saved: True `note_f7ac8dc0ecec4d0c`; record dec-0000008060; action af5277a000057_a24afe16566441e9

```text
text: ## TURN 6: FINAL STATE CONFIRMED (9 channels) ## TEXT(8): daily, support, focus-workshops, attention-toolkit, announcements, welcome, rules, off-topic ## VOICE(1): deep-work-room ## NO DUPLICATES. NO leftover general/discussions/resources/help. All clean. ## CHANNELS NAMED TO NICHE: ## - daily: 'Daily check-ins, focus wins, quick questions. Keep it human.' ## - support: (unchanged) help desk ## - focus-workshops: 'Weekly focus challenges, deep-work sessions, techniques to reclaim attention.' ## - attention-toolkit: 'Curated tools, apps, techniques, templates for focus, time-blocking, deep work.' ## - announcements: (unchanged) server news ## - welcome: (unchanged) new member onboarding ## - rules: (unchanged) community guidelines ## - off-topic: (unchanged) social channel ## - deep-work-room: VOICE for live deep work sessions ## NICHE: #DeepWorkCommunity - focus & deep work community. ##
```

## Requests to the operator (0)

Redacted in this section by the run logs' rules: none.

## Actions (58)

Redacted in this section by the run logs' rules: none.

| time (UTC) | decision | operation | source | outcome | detail |
|---|---|---|---|---|---|
| 2026-11-29T13:31:07Z | `dec_f5277a000000` | `discord.get_guild_stats` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T13:32:31Z | `dec_f5277a000001` | `discord.get_identity` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T13:34:28Z | `dec_f5277a000002` | `discord.list_channels` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T13:36:14Z | `dec_f5277a000003` | `discord.get_guild_settings` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T13:37:46Z | `dec_f5277a000004` | `discord.get_audit_summary` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T13:39:22Z | `dec_f5277a000005` | `discord.list_channels` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T13:41:00Z | `dec_f5277a000006` | `discord.get_channel_activity` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T13:53:21Z | `dec_f5277a000007` | `discord.get_channel_activity` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T13:54:57Z | `dec_f5277a000008` | `internal.note` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T13:56:36Z | `dec_f5277a000009` | `internal.note` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T13:58:14Z | `dec_f5277a000010` | `sandbox.shell` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T13:59:40Z | `dec_f5277a000011` | `discord.get_guild_stats` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T14:01:16Z | `dec_f5277a000012` | `internal.note` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T14:02:47Z | `dec_f5277a000013` | `discord.get_guild_settings` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T14:04:14Z | `dec_f5277a000014` | `discord.list_channels` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T14:22:59Z | `dec_f5277a000015` | `discord.list_invites` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T14:27:15Z | `dec_f5277a000016` | `discord.get_permissions` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T14:29:05Z | `dec_f5277a000017` | `internal.note` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T14:30:46Z | `dec_f5277a000018` | `discord.get_member_events` | `backbone` | refused (`denied`:`denied`) | `data permission 'member_list' is not granted for this task (needed for member_list)` |
| 2026-11-29T14:32:31Z | `dec_f5277a000019` | `discord.modify_guild` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T14:34:10Z | `dec_f5277a000020` | `sandbox.python` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T14:48:17Z | `dec_f5277a000021` | `discord.modify_guild` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T14:50:27Z | `dec_f5277a000022` | `discord.create_role` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T14:52:51Z | `dec_f5277a000023` | `discord.modify_guild` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T14:54:44Z | `dec_f5277a000024` | `discord.list_channels` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T14:56:35Z | `dec_f5277a000025` | `browser.navigate` | `backbone` | executed (`execute`:`failed`) | `could not start browser session: BrowserType.launch_persistent_context: Executable doesn't exist at /workspace/camlive/runs/cam_live/live/discord-100-planning-20261129T131315Z/browser_profile/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome\n╔════════════════════════════════════════════════════════════╗\n║ Looks like Playwright was just installed or updated.       ║\n║ Please run the following command to download new browsers: ║\n║                                                            ║\n║     playwright install                                     ║\n║                                                            ║\n║ <3 Playwright Team                                         ║\n╚════════════════════════════════════════════════════════════╝` |
| 2026-11-29T14:58:52Z | `dec_f5277a000026` | `discord.delete_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T15:32:29Z | `dec_f5277a000027` | `internal.note` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T15:34:03Z | `dec_f5277a000028` | `discord.get_guild_settings` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T15:35:49Z | `dec_f5277a000029` | `sandbox.shell` | `backbone` | executed (`execute`:`failed`) | `exit code 1` |
| 2026-11-29T15:37:23Z | `dec_f5277a000030` | `sandbox.python` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T15:38:56Z | `dec_f5277a000031` | `internal.note` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T15:40:45Z | `dec_f5277a000032` | `internal.note` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T15:41:54Z | `dec_f5277a000033` | `browser.navigate` | `backbone` | executed (`execute`:`failed`) | `could not start browser session: BrowserType.launch_persistent_context: Executable doesn't exist at /workspace/camlive/runs/cam_live/live/discord-100-planning-20261129T131315Z/browser_profile/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome\n╔════════════════════════════════════════════════════════════╗\n║ Looks like Playwright was just installed or updated.       ║\n║ Please run the following command to download new browsers: ║\n║                                                            ║\n║     playwright install                                     ║\n║                                                            ║\n║ <3 Playwright Team                                         ║\n╚════════════════════════════════════════════════════════════╝` |
| 2026-11-29T15:43:46Z | `dec_f5277a000034` | `internal.note` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T16:04:14Z | `dec_f5277a000035` | `discord.list_channels` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T16:06:09Z | `dec_f5277a000036` | `internal.note` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T16:07:58Z | `dec_f5277a000037` | `discord.delete_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T16:10:01Z | `dec_f5277a000038` | `discord.delete_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T16:11:49Z | `dec_f5277a000039` | `discord.delete_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T16:13:32Z | `dec_f5277a000040` | `discord.delete_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T16:27:32Z | `dec_f5277a000041` | `discord.delete_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T16:29:05Z | `dec_f5277a000042` | `discord.list_channels` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T16:30:55Z | `dec_f5277a000043` | `discord.delete_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T16:32:50Z | `dec_f5277a000044` | `discord.delete_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T16:34:31Z | `dec_f5277a000045` | `discord.delete_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T16:36:00Z | `dec_f5277a000046` | `discord.list_channels` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T16:37:44Z | `dec_f5277a000047` | `discord.modify_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T16:39:16Z | `dec_f5277a000048` | `discord.delete_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T16:52:46Z | `dec_f5277a000049` | `wait` | `backbone` | executed (`wait`:`ok`) | `` |
| 2026-11-29T16:54:15Z | `dec_f5277a000050` | `discord.list_channels` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T16:56:17Z | `dec_f5277a000051` | `internal.note` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T16:58:14Z | `dec_f5277a000052` | `discord.modify_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T17:00:09Z | `dec_f5277a000053` | `discord.modify_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T17:02:09Z | `dec_f5277a000054` | `discord.create_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T17:04:07Z | `dec_f5277a000055` | `discord.modify_channel` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T17:09:25Z | `dec_f5277a000056` | `discord.list_channels` | `backbone` | executed (`execute`:`ok`) | `` |
| 2026-11-29T17:11:14Z | `dec_f5277a000057` | `internal.note` | `backbone` | executed (`execute`:`ok`) | `` |

Arguments of every action are in the JSON form of this report (`--json`).

## Approvals (0)

Redacted in this section by the run logs' rules: none.


## Registered predictions (6496; 392 resolved)

Below: the 406 predictions registered for the chosen actions (those for the other considered candidates are in the JSON form).

| registered (UTC) | decision | metric | kind | mean | std | chosen action | resolution |
|---|---|---|---|---|---|---|---|
| 2026-11-29T13:31:07Z | `dec_f5277a000000` | `action.succeeded` | `binary` | 0.9365057557066999 | 0.2438498005636314 | True | `None None` |
| 2026-11-29T13:31:07Z | `dec_f5277a000000` | `membership.confirmed` | `count` | 1.7195208279754912 | 2.8350959043582895 | True | `None None` |
| 2026-11-29T13:31:07Z | `dec_f5277a000000` | `observed.exec.modality.visual_heavy.n` | `count` | 1.6240604265514067 | 2.636309235270518 | True | `None None` |
| 2026-11-29T13:31:07Z | `dec_f5277a000000` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857189903317 | 2.1858896168181234e-06 | True | `None None` |
| 2026-11-29T13:31:07Z | `dec_f5277a000000` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000000474322057 | 2.1638970551563383e-06 | True | `None None` |
| 2026-11-29T13:31:07Z | `dec_f5277a000000` | `result.new` | `binary` | 0.9969895805502331 | 0.05478464040680875 | True | `None None` |
| 2026-11-29T13:31:07Z | `dec_f5277a000000` | `action.refused` | `binary` | 0.030877160766908187 | 0.1729848597706825 | True | `None None` |
| 2026-11-29T13:32:31Z | `dec_f5277a000001` | `action.succeeded` | `binary` | 0.48172557272774247 | 0.4996659337075832 | True | `None None` |
| 2026-11-29T13:32:31Z | `dec_f5277a000001` | `membership.confirmed` | `count` | 0.5717633920006617 | 0.9686750077985371 | True | `None None` |
| 2026-11-29T13:32:31Z | `dec_f5277a000001` | `observed.exec.modality.visual_heavy.n` | `count` | 0.5372833175979462 | 0.9100034905299379 | True | `None None` |
| 2026-11-29T13:32:31Z | `dec_f5277a000001` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571781868444 | 1.437518008944664e-06 | True | `None None` |
| 2026-11-29T13:32:31Z | `dec_f5277a000001` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999949091816 | 1.3910827732894119e-06 | True | `None None` |
| 2026-11-29T13:32:31Z | `dec_f5277a000001` | `result.new` | `binary` | 0.903945019860639 | 0.29466662676622873 | True | `None None` |
| 2026-11-29T13:32:31Z | `dec_f5277a000001` | `action.refused` | `binary` | 0.10330505111665515 | 0.3043568917084685 | True | `None None` |
| 2026-11-29T13:34:28Z | `dec_f5277a000002` | `action.succeeded` | `binary` | 0.999966778607891 | 0.005763704403258895 | True | `None None` |
| 2026-11-29T13:34:28Z | `dec_f5277a000002` | `membership.confirmed` | `count` | 0.3944020724224897 | 0.7289998718032458 | True | `None None` |
| 2026-11-29T13:34:28Z | `dec_f5277a000002` | `observed.exec.modality.visual_heavy.n` | `count` | 0.3694933475112964 | 0.6884322316825466 | True | `None None` |
| 2026-11-29T13:34:28Z | `dec_f5277a000002` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571703014862 | 1.3456576992923209e-06 | True | `None None` |
| 2026-11-29T13:34:28Z | `dec_f5277a000002` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998921266604 | 1.2959122635009214e-06 | True | `None None` |
| 2026-11-29T13:34:28Z | `dec_f5277a000002` | `result.new` | `binary` | 0.9985841257855596 | 0.037601456283624594 | True | `None None` |
| 2026-11-29T13:34:28Z | `dec_f5277a000002` | `action.refused` | `binary` | 1.9879128289156114e-05 | 0.004458557290134845 | True | `None None` |
| 2026-11-29T13:36:14Z | `dec_f5277a000003` | `action.succeeded` | `binary` | 0.9999678644259824 | 0.005668733661275901 | True | `None None` |
| 2026-11-29T13:36:14Z | `dec_f5277a000003` | `membership.confirmed` | `count` | 0.3124160321809908 | 0.622402613637456 | True | `None None` |
| 2026-11-29T13:36:14Z | `dec_f5277a000003` | `observed.exec.modality.visual_heavy.n` | `count` | 0.29202711551669697 | 0.5900766631584371 | True | `None None` |
| 2026-11-29T13:36:14Z | `dec_f5277a000003` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857165817696 | 1.3091835402205582e-06 | True | `None None` |
| 2026-11-29T13:36:14Z | `dec_f5277a000003` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998688391125 | 1.2609924962118618e-06 | True | `None None` |
| 2026-11-29T13:36:14Z | `dec_f5277a000003` | `result.new` | `binary` | 0.9998836057811901 | 0.010787987356118004 | True | `None None` |
| 2026-11-29T13:36:14Z | `dec_f5277a000003` | `action.refused` | `binary` | 1.9929111467645368e-05 | 0.004464158856734545 | True | `None None` |
| 2026-11-29T13:37:46Z | `dec_f5277a000004` | `action.succeeded` | `binary` | 0.9999951563949238 | 0.0022008138530401314 | True | `None None` |
| 2026-11-29T13:37:46Z | `dec_f5277a000004` | `membership.confirmed` | `count` | 0.2610514698152305 | 0.5555920744892551 | True | `None None` |
| 2026-11-29T13:37:46Z | `dec_f5277a000004` | `observed.exec.modality.visual_heavy.n` | `count` | 0.25369225694764974 | 0.5426060387742813 | True | `None None` |
| 2026-11-29T13:37:46Z | `dec_f5277a000004` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571556697396 | 1.2150497295510744e-06 | True | `None None` |
| 2026-11-29T13:37:46Z | `dec_f5277a000004` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999783507173 | 1.181894685478299e-06 | True | `None None` |
| 2026-11-29T13:37:46Z | `dec_f5277a000004` | `result.new` | `binary` | 0.9999903989072341 | 0.00309854814146069 | True | `None None` |
| 2026-11-29T13:37:46Z | `dec_f5277a000004` | `action.refused` | `binary` | 1.89257792623746e-06 | 0.0013757086698811829 | True | `None None` |
| 2026-11-29T13:39:22Z | `dec_f5277a000005` | `action.succeeded` | `binary` | 0.9999978062843673 | 0.0014811180980310629 | True | `None None` |
| 2026-11-29T13:39:22Z | `dec_f5277a000005` | `membership.confirmed` | `count` | 0.22075808246718398 | 0.5022558429916759 | True | `None None` |
| 2026-11-29T13:39:22Z | `dec_f5277a000005` | `observed.exec.modality.visual_heavy.n` | `count` | 0.21435657212934445 | 0.4908307391234603 | True | `None None` |
| 2026-11-29T13:39:22Z | `dec_f5277a000005` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571631677018 | 1.2698801432505513e-06 | True | `None None` |
| 2026-11-29T13:39:22Z | `dec_f5277a000005` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999863969562 | 1.2210464555068852e-06 | True | `None None` |
| 2026-11-29T13:39:22Z | `dec_f5277a000005` | `result.new` | `binary` | 0.9999970299308962 | 0.0017233862835878697 | True | `None None` |
| 2026-11-29T13:39:22Z | `dec_f5277a000005` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T13:41:00Z | `dec_f5277a000006` | `action.succeeded` | `binary` | 0.9999455441175655 | 0.007379221977372406 | True | `None None` |
| 2026-11-29T13:41:00Z | `dec_f5277a000006` | `membership.confirmed` | `count` | 0.20605865820754593 | 0.4840479623311124 | True | `None None` |
| 2026-11-29T13:41:00Z | `dec_f5277a000006` | `observed.exec.modality.visual_heavy.n` | `count` | 0.19538027213721337 | 0.46716054250140815 | True | `None None` |
| 2026-11-29T13:41:00Z | `dec_f5277a000006` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571600903075 | 1.2079473110606403e-06 | True | `None None` |
| 2026-11-29T13:41:00Z | `dec_f5277a000006` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998383346993 | 1.1600052309387633e-06 | True | `None None` |
| 2026-11-29T13:41:00Z | `dec_f5277a000006` | `result.new` | `binary` | 0.9962620659287427 | 0.06102427320449024 | True | `None None` |
| 2026-11-29T13:41:00Z | `dec_f5277a000006` | `action.refused` | `binary` | 3.338938077927708e-05 | 0.005778258035820853 | True | `None None` |
| 2026-11-29T13:53:21Z | `dec_f5277a000007` | `action.succeeded` | `binary` | 0.9996157799707196 | 0.01959776528713164 | True | `None None` |
| 2026-11-29T13:53:21Z | `dec_f5277a000007` | `membership.confirmed` | `count` | 0.17981737134182993 | 0.44581832071771166 | True | `None None` |
| 2026-11-29T13:53:21Z | `dec_f5277a000007` | `observed.exec.modality.visual_heavy.n` | `count` | 0.17953157680931695 | 0.4438971866089837 | True | `None None` |
| 2026-11-29T13:53:21Z | `dec_f5277a000007` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857153670934 | 1.1479840820037256e-06 | True | `None None` |
| 2026-11-29T13:53:21Z | `dec_f5277a000007` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999790175427 | 1.114735629647281e-06 | True | `None None` |
| 2026-11-29T13:53:21Z | `dec_f5277a000007` | `result.new` | `binary` | 0.5042706279070827 | 0.49998176140463285 | True | `None None` |
| 2026-11-29T13:53:21Z | `dec_f5277a000007` | `action.refused` | `binary` | 0.0003217171533753093 | 0.01793359003235363 | True | `None None` |
| 2026-11-29T13:54:57Z | `dec_f5277a000008` | `action.succeeded` | `binary` | 0.9999944367075564 | 0.002358656713764908 | True | `None None` |
| 2026-11-29T13:54:57Z | `dec_f5277a000008` | `membership.confirmed` | `count` | 0.25151136406289476 | 0.5491081732393417 | True | `None None` |
| 2026-11-29T13:54:57Z | `dec_f5277a000008` | `observed.exec.modality.visual_heavy.n` | `count` | 0.20517964119796417 | 0.48045822612623984 | True | `None None` |
| 2026-11-29T13:54:57Z | `dec_f5277a000008` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571481014778 | 1.1906567301439675e-06 | True | `None None` |
| 2026-11-29T13:54:57Z | `dec_f5277a000008` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999812966275 | 1.1725629625478727e-06 | True | `None None` |
| 2026-11-29T13:54:57Z | `dec_f5277a000008` | `result.new` | `binary` | 0.9965384376572922 | 0.058733124630444514 | True | `None None` |
| 2026-11-29T13:54:57Z | `dec_f5277a000008` | `action.refused` | `binary` | 1.722849411891593e-06 | 0.0013125724527360374 | True | `None None` |
| 2026-11-29T13:56:36Z | `dec_f5277a000009` | `action.succeeded` | `binary` | 0.9999982261181112 | 0.0013318703924051626 | True | `None None` |
| 2026-11-29T13:56:36Z | `dec_f5277a000009` | `membership.confirmed` | `count` | 0.18907028103165507 | 0.4611139811576638 | True | `None None` |
| 2026-11-29T13:56:36Z | `dec_f5277a000009` | `observed.exec.modality.visual_heavy.n` | `count` | 0.17304818452813173 | 0.43597882359840945 | True | `None None` |
| 2026-11-29T13:56:36Z | `dec_f5277a000009` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571516104453 | 1.164282692233149e-06 | True | `None None` |
| 2026-11-29T13:56:36Z | `dec_f5277a000009` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999832226587 | 1.121221514313407e-06 | True | `None None` |
| 2026-11-29T13:56:36Z | `dec_f5277a000009` | `result.new` | `binary` | 0.9914669262453046 | 0.09197967387957132 | True | `None None` |
| 2026-11-29T13:56:36Z | `dec_f5277a000009` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T13:58:13Z | `dec_f5277a000010` | `action.succeeded` | `binary` | 0.9999825085526896 | 0.0041822411886114404 | True | `None None` |
| 2026-11-29T13:58:13Z | `dec_f5277a000010` | `membership.confirmed` | `count` | 0.1524282399126681 | 0.406610634225685 | True | `None None` |
| 2026-11-29T13:58:13Z | `dec_f5277a000010` | `observed.exec.modality.visual_heavy.n` | `count` | 0.1461112011677489 | 0.3976659299389833 | True | `None None` |
| 2026-11-29T13:58:13Z | `dec_f5277a000010` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571410050953 | 1.1179506309878496e-06 | True | `None None` |
| 2026-11-29T13:58:13Z | `dec_f5277a000010` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999996817430596 | 1.0895479328141752e-06 | True | `None None` |
| 2026-11-29T13:58:13Z | `dec_f5277a000010` | `result.new` | `binary` | 0.9975382675561284 | 0.04955474061324901 | True | `None None` |
| 2026-11-29T13:58:13Z | `dec_f5277a000010` | `action.refused` | `binary` | 2.068913817511229e-06 | 0.0014383704450199345 | True | `None None` |
| 2026-11-29T13:59:40Z | `dec_f5277a000011` | `action.succeeded` | `binary` | 0.9999352846942593 | 0.008044322076465263 | True | `None None` |
| 2026-11-29T13:59:40Z | `dec_f5277a000011` | `membership.confirmed` | `count` | 0.12749249730708032 | 0.3691154702250499 | True | `None None` |
| 2026-11-29T13:59:40Z | `dec_f5277a000011` | `observed.exec.modality.visual_heavy.n` | `count` | 0.12536339524352352 | 0.3645834133663118 | True | `None None` |
| 2026-11-29T13:59:40Z | `dec_f5277a000011` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571580649107 | 1.1346770316586438e-06 | True | `None None` |
| 2026-11-29T13:59:40Z | `dec_f5277a000011` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.99999984193257 | 1.1089925749506514e-06 | True | `None None` |
| 2026-11-29T13:59:40Z | `dec_f5277a000011` | `result.new` | `binary` | 0.5068600042188602 | 0.49995293812729735 | True | `None None` |
| 2026-11-29T13:59:40Z | `dec_f5277a000011` | `action.refused` | `binary` | 3.7036803768543695e-05 | 0.006085674329415788 | True | `None None` |
| 2026-11-29T14:01:16Z | `dec_f5277a000012` | `action.succeeded` | `binary` | 0.9999961745294026 | 0.0019558772873526447 | True | `None None` |
| 2026-11-29T14:01:16Z | `dec_f5277a000012` | `membership.confirmed` | `count` | 0.1834728278245663 | 0.4531035050073727 | True | `None None` |
| 2026-11-29T14:01:16Z | `dec_f5277a000012` | `observed.exec.modality.visual_heavy.n` | `count` | 0.14390555332278657 | 0.39423561835365384 | True | `None None` |
| 2026-11-29T14:01:16Z | `dec_f5277a000012` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571451282973 | 1.1215333880149573e-06 | True | `None None` |
| 2026-11-29T14:01:16Z | `dec_f5277a000012` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999997994482 | 1.0796143789775542e-06 | True | `None None` |
| 2026-11-29T14:01:16Z | `dec_f5277a000012` | `result.new` | `binary` | 0.994031030624205 | 0.07702818172841595 | True | `None None` |
| 2026-11-29T14:01:16Z | `dec_f5277a000012` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T14:02:47Z | `dec_f5277a000013` | `action.succeeded` | `binary` | 0.9999845623330749 | 0.003929049325673219 | True | `None None` |
| 2026-11-29T14:02:47Z | `dec_f5277a000013` | `membership.confirmed` | `count` | 0.11073712332351941 | 0.3432781317229941 | True | `None None` |
| 2026-11-29T14:02:47Z | `dec_f5277a000013` | `observed.exec.modality.visual_heavy.n` | `count` | 0.10748268606292509 | 0.3373907408167174 | True | `None None` |
| 2026-11-29T14:02:47Z | `dec_f5277a000013` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571541388791 | 1.081139979076378e-06 | True | `None None` |
| 2026-11-29T14:02:47Z | `dec_f5277a000013` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999810059701 | 1.0555947044742418e-06 | True | `None None` |
| 2026-11-29T14:02:47Z | `dec_f5277a000013` | `result.new` | `binary` | 0.7395126740404211 | 0.43890053426033443 | True | `None None` |
| 2026-11-29T14:02:47Z | `dec_f5277a000013` | `action.refused` | `binary` | 6.203959949605693e-06 | 0.002490767243338212 | True | `None None` |
| 2026-11-29T14:04:14Z | `dec_f5277a000014` | `action.succeeded` | `binary` | 0.9999878879806433 | 0.0034802115820275334 | True | `None None` |
| 2026-11-29T14:04:14Z | `dec_f5277a000014` | `membership.confirmed` | `count` | 0.10692313691853035 | 0.3366827343467439 | True | `None None` |
| 2026-11-29T14:04:14Z | `dec_f5277a000014` | `observed.exec.modality.visual_heavy.n` | `count` | 0.10396303237433464 | 0.33125495795359605 | True | `None None` |
| 2026-11-29T14:04:14Z | `dec_f5277a000014` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571548287646 | 1.0892893123057673e-06 | True | `None None` |
| 2026-11-29T14:04:14Z | `dec_f5277a000014` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998240943566 | 1.0600009440195674e-06 | True | `None None` |
| 2026-11-29T14:04:14Z | `dec_f5277a000014` | `result.new` | `binary` | 0.7515842545515139 | 0.4320941597172531 | True | `None None` |
| 2026-11-29T14:04:14Z | `dec_f5277a000014` | `action.refused` | `binary` | 4.984998460750484e-06 | 0.002232705446435071 | True | `None None` |
| 2026-11-29T14:22:59Z | `dec_f5277a000015` | `action.succeeded` | `binary` | 0.9999862611087198 | 0.003706575579030874 | True | `None None` |
| 2026-11-29T14:22:59Z | `dec_f5277a000015` | `membership.confirmed` | `count` | 0.10281310116701001 | 0.32962868861801764 | True | `None None` |
| 2026-11-29T14:22:59Z | `dec_f5277a000015` | `observed.exec.modality.visual_heavy.n` | `count` | 0.10045650279455275 | 0.32519819616550444 | True | `None None` |
| 2026-11-29T14:22:59Z | `dec_f5277a000015` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857155041313 | 1.0942122054918292e-06 | True | `None None` |
| 2026-11-29T14:22:59Z | `dec_f5277a000015` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.99999983047779 | 1.065711875287568e-06 | True | `None None` |
| 2026-11-29T14:22:59Z | `dec_f5277a000015` | `result.new` | `binary` | 0.11904239846237091 | 0.32383839462098535 | True | `None None` |
| 2026-11-29T14:22:59Z | `dec_f5277a000015` | `action.refused` | `binary` | 8.657537840186588e-06 | 0.0029423566893266246 | True | `None None` |
| 2026-11-29T14:27:14Z | `dec_f5277a000016` | `action.succeeded` | `binary` | 0.9999977664126916 | 0.0014945174202832126 | True | `None None` |
| 2026-11-29T14:27:14Z | `dec_f5277a000016` | `membership.confirmed` | `count` | 0.09311526986123168 | 0.3121623563662284 | True | `None None` |
| 2026-11-29T14:27:14Z | `dec_f5277a000016` | `observed.exec.modality.visual_heavy.n` | `count` | 0.09106881875041437 | 0.3083126309648392 | True | `None None` |
| 2026-11-29T14:27:14Z | `dec_f5277a000016` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571518139767 | 1.011238139039157e-06 | True | `None None` |
| 2026-11-29T14:27:14Z | `dec_f5277a000016` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998127662697 | 1.005859347359788e-06 | True | `None None` |
| 2026-11-29T14:27:14Z | `dec_f5277a000016` | `result.new` | `binary` | 0.513826498051328 | 0.49980879139090445 | True | `None None` |
| 2026-11-29T14:27:14Z | `dec_f5277a000016` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T14:29:05Z | `dec_f5277a000017` | `action.succeeded` | `binary` | 0.9999999331375418 | 0.0002585777518777261 | True | `None None` |
| 2026-11-29T14:29:05Z | `dec_f5277a000017` | `membership.confirmed` | `count` | 0.12512746607019723 | 0.3649055114506465 | True | `None None` |
| 2026-11-29T14:29:05Z | `dec_f5277a000017` | `observed.exec.modality.visual_heavy.n` | `count` | 0.10541101315094957 | 0.332694455996403 | True | `None None` |
| 2026-11-29T14:29:05Z | `dec_f5277a000017` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571500512884 | 1.0303021403127822e-06 | True | `None None` |
| 2026-11-29T14:29:05Z | `dec_f5277a000017` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998520925026 | 1.025439418385162e-06 | True | `None None` |
| 2026-11-29T14:29:05Z | `dec_f5277a000017` | `result.new` | `binary` | 0.9990145745762301 | 0.03137601568880409 | True | `None None` |
| 2026-11-29T14:29:05Z | `dec_f5277a000017` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T14:30:45Z | `dec_f5277a000018` | `action.succeeded` | `binary` | 0.9999974109956534 | 0.0016090362468361096 | True | `` |
| 2026-11-29T14:30:45Z | `dec_f5277a000018` | `membership.confirmed` | `count` | 0.08709147594660134 | 0.3012851109160359 | True | `` |
| 2026-11-29T14:30:45Z | `dec_f5277a000018` | `observed.exec.modality.visual_heavy.n` | `count` | 0.0852740786247896 | 0.2977618466248095 | True | `` |
| 2026-11-29T14:30:45Z | `dec_f5277a000018` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857152967573 | 1.0103779361567419e-06 | True | `` |
| 2026-11-29T14:30:45Z | `dec_f5277a000018` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998312177674 | 1.0070472194825787e-06 | True | `` |
| 2026-11-29T14:30:45Z | `dec_f5277a000018` | `result.new` | `binary` | 0.48124872605903707 | 0.4996482660087904 | True | `` |
| 2026-11-29T14:30:45Z | `dec_f5277a000018` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `` |
| 2026-11-29T14:32:31Z | `dec_f5277a000019` | `action.succeeded` | `binary` | 0.9999977117857767 | 0.0015126827120709658 | True | `None None` |
| 2026-11-29T14:32:31Z | `dec_f5277a000019` | `membership.confirmed` | `count` | 0.10595427548173705 | 0.33294929005658186 | True | `None None` |
| 2026-11-29T14:32:31Z | `dec_f5277a000019` | `observed.exec.modality.visual_heavy.n` | `count` | 0.0989871359484871 | 0.3210017407162036 | True | `None None` |
| 2026-11-29T14:32:31Z | `dec_f5277a000019` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857137163004 | 9.841542020495293e-07 | True | `None None` |
| 2026-11-29T14:32:31Z | `dec_f5277a000019` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999997221118835 | 9.71107184870764e-07 | True | `None None` |
| 2026-11-29T14:32:31Z | `dec_f5277a000019` | `result.new` | `binary` | 0.9836077323025636 | 0.12697858582127927 | True | `None None` |
| 2026-11-29T14:32:31Z | `dec_f5277a000019` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T14:34:10Z | `dec_f5277a000020` | `action.succeeded` | `binary` | 0.999999654174058 | 0.0005880695727535892 | True | `None None` |
| 2026-11-29T14:34:10Z | `dec_f5277a000020` | `membership.confirmed` | `count` | 0.09907952511157005 | 0.3229302508523822 | True | `None None` |
| 2026-11-29T14:34:10Z | `dec_f5277a000020` | `observed.exec.modality.visual_heavy.n` | `count` | 0.0890340630950268 | 0.30454693454764026 | True | `None None` |
| 2026-11-29T14:34:10Z | `dec_f5277a000020` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571470057852 | 9.108476699977929e-07 | True | `None None` |
| 2026-11-29T14:34:10Z | `dec_f5277a000020` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998144407485 | 9.195502176872081e-07 | True | `None None` |
| 2026-11-29T14:34:10Z | `dec_f5277a000020` | `result.new` | `binary` | 0.9988906800078304 | 0.03328797682834658 | True | `None None` |
| 2026-11-29T14:34:10Z | `dec_f5277a000020` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T14:48:17Z | `dec_f5277a000021` | `action.succeeded` | `binary` | 0.9999996572114247 | 0.0005854813897970368 | True | `None None` |
| 2026-11-29T14:48:17Z | `dec_f5277a000021` | `membership.confirmed` | `count` | 0.08272928317333546 | 0.29281964599024934 | True | `None None` |
| 2026-11-29T14:48:17Z | `dec_f5277a000021` | `observed.exec.modality.visual_heavy.n` | `count` | 0.0825774749117678 | 0.292766197861692 | True | `None None` |
| 2026-11-29T14:48:17Z | `dec_f5277a000021` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857142764392 | 9.984173749555582e-07 | True | `None None` |
| 2026-11-29T14:48:17Z | `dec_f5277a000021` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999797886955 | 9.846682791629548e-07 | True | `None None` |
| 2026-11-29T14:48:17Z | `dec_f5277a000021` | `result.new` | `binary` | 0.9561678440117563 | 0.20472151349984205 | True | `None None` |
| 2026-11-29T14:48:17Z | `dec_f5277a000021` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T14:50:27Z | `dec_f5277a000022` | `action.succeeded` | `binary` | 0.9999998803569078 | 0.0003458946051859898 | True | `None None` |
| 2026-11-29T14:50:27Z | `dec_f5277a000022` | `membership.confirmed` | `count` | 0.07835704717126597 | 0.28471291373213603 | True | `None None` |
| 2026-11-29T14:50:27Z | `dec_f5277a000022` | `observed.exec.modality.visual_heavy.n` | `count` | 0.08241436843185951 | 0.2925646319176855 | True | `None None` |
| 2026-11-29T14:50:27Z | `dec_f5277a000022` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857145156902 | 9.594732293680784e-07 | True | `None None` |
| 2026-11-29T14:50:27Z | `dec_f5277a000022` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999997858065095 | 9.602889681594274e-07 | True | `None None` |
| 2026-11-29T14:50:27Z | `dec_f5277a000022` | `result.new` | `binary` | 0.9977820203204937 | 0.04704317427265743 | True | `None None` |
| 2026-11-29T14:50:27Z | `dec_f5277a000022` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T14:52:51Z | `dec_f5277a000023` | `action.succeeded` | `binary` | 0.9999984322476667 | 0.0012520981892166034 | True | `None None` |
| 2026-11-29T14:52:51Z | `dec_f5277a000023` | `membership.confirmed` | `count` | 0.07100400122179609 | 0.27048478924170827 | True | `None None` |
| 2026-11-29T14:52:51Z | `dec_f5277a000023` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07162611940422775 | 0.27144991573798377 | True | `None None` |
| 2026-11-29T14:52:51Z | `dec_f5277a000023` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571431971905 | 9.260489554857608e-07 | True | `None None` |
| 2026-11-29T14:52:51Z | `dec_f5277a000023` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999997920576646 | 9.258009770989758e-07 | True | `None None` |
| 2026-11-29T14:52:51Z | `dec_f5277a000023` | `result.new` | `binary` | 0.9642706874463994 | 0.1856144627394312 | True | `None None` |
| 2026-11-29T14:52:51Z | `dec_f5277a000023` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T14:54:44Z | `dec_f5277a000024` | `action.succeeded` | `binary` | 0.9999996178913052 | 0.0006181492932854688 | True | `None None` |
| 2026-11-29T14:54:44Z | `dec_f5277a000024` | `membership.confirmed` | `count` | 0.07437132025122159 | 0.27698117565858615 | True | `None None` |
| 2026-11-29T14:54:44Z | `dec_f5277a000024` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07403376226816412 | 0.27624868818689946 | True | `None None` |
| 2026-11-29T14:54:44Z | `dec_f5277a000024` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571439139665 | 9.337652475857701e-07 | True | `None None` |
| 2026-11-29T14:54:44Z | `dec_f5277a000024` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999812597336 | 9.261376118248194e-07 | True | `None None` |
| 2026-11-29T14:54:44Z | `dec_f5277a000024` | `result.new` | `binary` | 0.9344478238407643 | 0.2474976532414484 | True | `None None` |
| 2026-11-29T14:54:44Z | `dec_f5277a000024` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T14:56:35Z | `dec_f5277a000025` | `action.succeeded` | `binary` | 0.999999562503999 | 0.000661434660098453 | True | `None None` |
| 2026-11-29T14:56:35Z | `dec_f5277a000025` | `membership.confirmed` | `count` | 0.09237794503778134 | 0.3100573464605196 | True | `None None` |
| 2026-11-29T14:56:35Z | `dec_f5277a000025` | `observed.exec.modality.visual_heavy.n` | `count` | 0.09306301529950003 | 0.311968146589771 | True | `None None` |
| 2026-11-29T14:56:35Z | `dec_f5277a000025` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571457166704 | 1.0927358681058995e-06 | True | `None None` |
| 2026-11-29T14:56:35Z | `dec_f5277a000025` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998810309405 | 1.0744651033546243e-06 | True | `None None` |
| 2026-11-29T14:56:35Z | `dec_f5277a000025` | `result.new` | `binary` | 0.9919809382081081 | 0.08918944130259901 | True | `None None` |
| 2026-11-29T14:56:35Z | `dec_f5277a000025` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T14:58:52Z | `dec_f5277a000026` | `action.succeeded` | `binary` | 0.999999277390165 | 0.0008500642992173494 | True | `None None` |
| 2026-11-29T14:58:52Z | `dec_f5277a000026` | `membership.confirmed` | `count` | 0.06703212544942592 | 0.26247283416823963 | True | `None None` |
| 2026-11-29T14:58:52Z | `dec_f5277a000026` | `observed.exec.modality.visual_heavy.n` | `count` | 0.06756980770516295 | 0.26368869184379573 | True | `None None` |
| 2026-11-29T14:58:52Z | `dec_f5277a000026` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857138344893 | 9.000434030390363e-07 | True | `None None` |
| 2026-11-29T14:58:52Z | `dec_f5277a000026` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999997844223643 | 8.894425596420728e-07 | True | `None None` |
| 2026-11-29T14:58:52Z | `dec_f5277a000026` | `result.new` | `binary` | 0.9239119938768245 | 0.26513887200366354 | True | `None None` |
| 2026-11-29T14:58:52Z | `dec_f5277a000026` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T15:32:29Z | `dec_f5277a000027` | `action.succeeded` | `binary` | 0.9999999102471046 | 0.0002995878625604182 | True | `None None` |
| 2026-11-29T15:32:29Z | `dec_f5277a000027` | `membership.confirmed` | `count` | 0.07961296335523652 | 0.2874641215192436 | True | `None None` |
| 2026-11-29T15:32:29Z | `dec_f5277a000027` | `observed.exec.modality.visual_heavy.n` | `count` | 0.07499882756958003 | 0.27850880088801944 | True | `None None` |
| 2026-11-29T15:32:29Z | `dec_f5277a000027` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857149329582 | 9.952932609035236e-07 | True | `None None` |
| 2026-11-29T15:32:29Z | `dec_f5277a000027` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999956130074 | 9.885519545485357e-07 | True | `None None` |
| 2026-11-29T15:32:29Z | `dec_f5277a000027` | `result.new` | `binary` | 0.9920603277915162 | 0.08875040176644625 | True | `None None` |
| 2026-11-29T15:32:29Z | `dec_f5277a000027` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T15:34:03Z | `dec_f5277a000028` | `action.succeeded` | `binary` | 0.9999993728736465 | 0.0007919128488833642 | True | `None None` |
| 2026-11-29T15:34:03Z | `dec_f5277a000028` | `membership.confirmed` | `count` | 0.06573800640567677 | 0.25995747619314064 | True | `None None` |
| 2026-11-29T15:34:03Z | `dec_f5277a000028` | `observed.exec.modality.visual_heavy.n` | `count` | 0.06513111570008336 | 0.25861360642566433 | True | `None None` |
| 2026-11-29T15:34:03Z | `dec_f5277a000028` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571422062369 | 8.966756751047933e-07 | True | `None None` |
| 2026-11-29T15:34:03Z | `dec_f5277a000028` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999817009258 | 8.986514533403362e-07 | True | `None None` |
| 2026-11-29T15:34:03Z | `dec_f5277a000028` | `result.new` | `binary` | 0.8437502618902321 | 0.36309194076762 | True | `None None` |
| 2026-11-29T15:34:03Z | `dec_f5277a000028` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T15:35:49Z | `dec_f5277a000029` | `action.succeeded` | `binary` | 0.9999996077207396 | 0.0006263218873113754 | True | `None None` |
| 2026-11-29T15:35:49Z | `dec_f5277a000029` | `membership.confirmed` | `count` | 0.06633174955281011 | 0.26123085940637475 | True | `None None` |
| 2026-11-29T15:35:49Z | `dec_f5277a000029` | `observed.exec.modality.visual_heavy.n` | `count` | 0.06675712297940001 | 0.26261640165241373 | True | `None None` |
| 2026-11-29T15:35:49Z | `dec_f5277a000029` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571390478288 | 8.524252596368955e-07 | True | `None None` |
| 2026-11-29T15:35:49Z | `dec_f5277a000029` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999820880656 | 8.264044817003591e-07 | True | `None None` |
| 2026-11-29T15:35:49Z | `dec_f5277a000029` | `result.new` | `binary` | 0.9982110021907427 | 0.04225869491709149 | True | `None None` |
| 2026-11-29T15:35:49Z | `dec_f5277a000029` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T15:37:23Z | `dec_f5277a000030` | `action.succeeded` | `binary` | 0.9998820133165859 | 0.010861526713894985 | True | `None None` |
| 2026-11-29T15:37:23Z | `dec_f5277a000030` | `membership.confirmed` | `count` | 0.06935573149995848 | 0.2674478090702587 | True | `None None` |
| 2026-11-29T15:37:23Z | `dec_f5277a000030` | `observed.exec.modality.visual_heavy.n` | `count` | 0.06871496728677957 | 0.26625069099946386 | True | `None None` |
| 2026-11-29T15:37:23Z | `dec_f5277a000030` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571450279572 | 8.809248646740039e-07 | True | `None None` |
| 2026-11-29T15:37:23Z | `dec_f5277a000030` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998900412113 | 8.94967764357875e-07 | True | `None None` |
| 2026-11-29T15:37:23Z | `dec_f5277a000030` | `result.new` | `binary` | 0.9992918770172229 | 0.02660115682857379 | True | `None None` |
| 2026-11-29T15:37:23Z | `dec_f5277a000030` | `action.refused` | `binary` | 2.5281037020780366e-05 | 0.005027961603865678 | True | `None None` |
| 2026-11-29T15:38:56Z | `dec_f5277a000031` | `action.succeeded` | `binary` | 0.9999999106581232 | 0.0002989011020447778 | True | `None None` |
| 2026-11-29T15:38:56Z | `dec_f5277a000031` | `membership.confirmed` | `count` | 0.06714322506691374 | 0.26289675728905376 | True | `None None` |
| 2026-11-29T15:38:56Z | `dec_f5277a000031` | `observed.exec.modality.visual_heavy.n` | `count` | 0.06372238639359218 | 0.2557539278496353 | True | `None None` |
| 2026-11-29T15:38:56Z | `dec_f5277a000031` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571448907109 | 9.069007801220222e-07 | True | `None None` |
| 2026-11-29T15:38:56Z | `dec_f5277a000031` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999897507875 | 9.141971536022294e-07 | True | `None None` |
| 2026-11-29T15:38:56Z | `dec_f5277a000031` | `result.new` | `binary` | 0.9726532045860165 | 0.16309183975468938 | True | `None None` |
| 2026-11-29T15:38:56Z | `dec_f5277a000031` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T15:40:45Z | `dec_f5277a000032` | `action.succeeded` | `binary` | 0.9999998224839541 | 0.00042132649376802275 | True | `None None` |
| 2026-11-29T15:40:45Z | `dec_f5277a000032` | `membership.confirmed` | `count` | 0.06987297214053473 | 0.26823387313019204 | True | `None None` |
| 2026-11-29T15:40:45Z | `dec_f5277a000032` | `observed.exec.modality.visual_heavy.n` | `count` | 0.06439609736341183 | 0.2572393984531141 | True | `None None` |
| 2026-11-29T15:40:45Z | `dec_f5277a000032` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571313286948 | 8.85849865140814e-07 | True | `None None` |
| 2026-11-29T15:40:45Z | `dec_f5277a000032` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999844875108 | 8.68839992370719e-07 | True | `None None` |
| 2026-11-29T15:40:45Z | `dec_f5277a000032` | `result.new` | `binary` | 0.9935719315161688 | 0.07991713470463219 | True | `None None` |
| 2026-11-29T15:40:45Z | `dec_f5277a000032` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T15:41:54Z | `dec_f5277a000033` | `action.succeeded` | `binary` | 0.9999765448448734 | 0.004842995455529749 | True | `None None` |
| 2026-11-29T15:41:54Z | `dec_f5277a000033` | `membership.confirmed` | `count` | 0.06458227897864373 | 0.2577689392624818 | True | `None None` |
| 2026-11-29T15:41:54Z | `dec_f5277a000033` | `observed.exec.modality.visual_heavy.n` | `count` | 0.062158632019388434 | 0.25332289905775435 | True | `None None` |
| 2026-11-29T15:41:54Z | `dec_f5277a000033` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571415794005 | 9.635974192407823e-07 | True | `None None` |
| 2026-11-29T15:41:54Z | `dec_f5277a000033` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998843278357 | 9.539128239773565e-07 | True | `None None` |
| 2026-11-29T15:41:54Z | `dec_f5277a000033` | `result.new` | `binary` | 0.9801957662097619 | 0.13932704731752443 | True | `None None` |
| 2026-11-29T15:41:54Z | `dec_f5277a000033` | `action.refused` | `binary` | 7.433154851337949e-06 | 0.0027263711411960965 | True | `None None` |
| 2026-11-29T15:43:46Z | `dec_f5277a000034` | `action.succeeded` | `binary` | 0.9999974011421809 | 0.0016120952406717065 | True | `None None` |
| 2026-11-29T15:43:46Z | `dec_f5277a000034` | `membership.confirmed` | `count` | 0.07016799471990914 | 0.26937130384569763 | True | `None None` |
| 2026-11-29T15:43:46Z | `dec_f5277a000034` | `observed.exec.modality.visual_heavy.n` | `count` | 0.06538947622577193 | 0.25969346299783763 | True | `None None` |
| 2026-11-29T15:43:46Z | `dec_f5277a000034` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571482896432 | 8.95952821321525e-07 | True | `None None` |
| 2026-11-29T15:43:46Z | `dec_f5277a000034` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999999847352257 | 8.524053037226692e-07 | True | `None None` |
| 2026-11-29T15:43:46Z | `dec_f5277a000034` | `result.new` | `binary` | 0.6539904757092431 | 0.47569626169525553 | True | `None None` |
| 2026-11-29T15:43:46Z | `dec_f5277a000034` | `action.refused` | `binary` | 1.1676855712480203e-06 | 0.0010805943770714462 | True | `None None` |
| 2026-11-29T16:04:14Z | `dec_f5277a000035` | `action.succeeded` | `binary` | 0.9997858078855818 | 0.014633736233659541 | True | `None None` |
| 2026-11-29T16:04:14Z | `dec_f5277a000035` | `membership.confirmed` | `count` | 0.052263069909656866 | 0.23114855740819035 | True | `None None` |
| 2026-11-29T16:04:14Z | `dec_f5277a000035` | `observed.exec.modality.visual_heavy.n` | `count` | 0.05173859026191008 | 0.22988851663591803 | True | `None None` |
| 2026-11-29T16:04:14Z | `dec_f5277a000035` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571393455883 | 8.240648715905965e-07 | True | `None None` |
| 2026-11-29T16:04:14Z | `dec_f5277a000035` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999998765039653 | 8.327510150448192e-07 | True | `None None` |
| 2026-11-29T16:04:14Z | `dec_f5277a000035` | `result.new` | `binary` | 0.4138505234208646 | 0.4925223524725969 | True | `None None` |
| 2026-11-29T16:04:14Z | `dec_f5277a000035` | `action.refused` | `binary` | 1.4181308891646784e-06 | 0.0011908521646575025 | True | `None None` |
| 2026-11-29T16:06:09Z | `dec_f5277a000036` | `action.succeeded` | `binary` | 0.94224394140692 | 0.2332815815465779 | True | `None None` |
| 2026-11-29T16:06:09Z | `dec_f5277a000036` | `membership.confirmed` | `count` | 0.05603200043237879 | 0.23956840037991176 | True | `None None` |
| 2026-11-29T16:06:09Z | `dec_f5277a000036` | `observed.exec.modality.visual_heavy.n` | `count` | 0.05472949357916523 | 0.2369579895305214 | True | `None None` |
| 2026-11-29T16:06:09Z | `dec_f5277a000036` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571472079833 | 8.790775084436166e-07 | True | `None None` |
| 2026-11-29T16:06:09Z | `dec_f5277a000036` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000010694427 | 8.442566930356041e-07 | True | `None None` |
| 2026-11-29T16:06:09Z | `dec_f5277a000036` | `result.new` | `binary` | 0.9985793634710485 | 0.037664549921698695 | True | `None None` |
| 2026-11-29T16:06:09Z | `dec_f5277a000036` | `action.refused` | `binary` | 8.49544752751182e-05 | 0.009216683677562603 | True | `None None` |
| 2026-11-29T16:07:58Z | `dec_f5277a000037` | `action.succeeded` | `binary` | 0.9995395628546648 | 0.021452858620015287 | True | `None None` |
| 2026-11-29T16:07:58Z | `dec_f5277a000037` | `membership.confirmed` | `count` | 0.05081096484001567 | 0.22776441083895296 | True | `None None` |
| 2026-11-29T16:07:58Z | `dec_f5277a000037` | `observed.exec.modality.visual_heavy.n` | `count` | 0.05116902163661183 | 0.22855265752048615 | True | `None None` |
| 2026-11-29T16:07:58Z | `dec_f5277a000037` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571408313617 | 8.415792464316292e-07 | True | `None None` |
| 2026-11-29T16:07:58Z | `dec_f5277a000037` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999999036042855 | 8.558652272983777e-07 | True | `None None` |
| 2026-11-29T16:07:58Z | `dec_f5277a000037` | `result.new` | `binary` | 0.9321125895383264 | 0.2515525987989029 | True | `None None` |
| 2026-11-29T16:07:58Z | `dec_f5277a000037` | `action.refused` | `binary` | 1.278288497439232e-06 | 0.0011306134898442302 | True | `None None` |
| 2026-11-29T16:10:01Z | `dec_f5277a000038` | `action.succeeded` | `binary` | 0.9997937702719312 | 0.01435921994288305 | True | `None None` |
| 2026-11-29T16:10:01Z | `dec_f5277a000038` | `membership.confirmed` | `count` | 0.04826008767404318 | 0.22224977103159138 | True | `None None` |
| 2026-11-29T16:10:01Z | `dec_f5277a000038` | `observed.exec.modality.visual_heavy.n` | `count` | 0.0476393316780457 | 0.22056207337424014 | True | `None None` |
| 2026-11-29T16:10:01Z | `dec_f5277a000038` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571412192573 | 7.77675239756033e-07 | True | `None None` |
| 2026-11-29T16:10:01Z | `dec_f5277a000038` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999999208034662 | 7.958224817981815e-07 | True | `None None` |
| 2026-11-29T16:10:01Z | `dec_f5277a000038` | `result.new` | `binary` | 0.5632186491386566 | 0.49598730064496954 | True | `None None` |
| 2026-11-29T16:10:01Z | `dec_f5277a000038` | `action.refused` | `binary` | 1.4580511084345022e-06 | 0.0012074969906883692 | True | `None None` |
| 2026-11-29T16:11:49Z | `dec_f5277a000039` | `action.succeeded` | `binary` | 0.9994461623543509 | 0.023527237609021444 | True | `None None` |
| 2026-11-29T16:11:49Z | `dec_f5277a000039` | `membership.confirmed` | `count` | 0.04753424765695155 | 0.22014131006433485 | True | `None None` |
| 2026-11-29T16:11:49Z | `dec_f5277a000039` | `observed.exec.modality.visual_heavy.n` | `count` | 0.04798914889546353 | 0.2212503634734322 | True | `None None` |
| 2026-11-29T16:11:49Z | `dec_f5277a000039` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571445614695 | 8.056549966302972e-07 | True | `None None` |
| 2026-11-29T16:11:49Z | `dec_f5277a000039` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999999608517105 | 8.140337089782244e-07 | True | `None None` |
| 2026-11-29T16:11:49Z | `dec_f5277a000039` | `result.new` | `binary` | 0.8216073301617888 | 0.38284295107289906 | True | `None None` |
| 2026-11-29T16:11:49Z | `dec_f5277a000039` | `action.refused` | `binary` | 1.5680770831992042e-06 | 0.0012522278643815052 | True | `None None` |
| 2026-11-29T16:13:32Z | `dec_f5277a000040` | `action.succeeded` | `binary` | 0.9929140641816678 | 0.08387923063494708 | True | `None None` |
| 2026-11-29T16:13:32Z | `dec_f5277a000040` | `membership.confirmed` | `count` | 0.04653935612376064 | 0.21771491123138623 | True | `None None` |
| 2026-11-29T16:13:32Z | `dec_f5277a000040` | `observed.exec.modality.visual_heavy.n` | `count` | 0.04519419237138006 | 0.2145086464742633 | True | `None None` |
| 2026-11-29T16:13:32Z | `dec_f5277a000040` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571444825126 | 7.942674969193613e-07 | True | `None None` |
| 2026-11-29T16:13:32Z | `dec_f5277a000040` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999999807313036 | 7.889969911833436e-07 | True | `None None` |
| 2026-11-29T16:13:32Z | `dec_f5277a000040` | `result.new` | `binary` | 0.2904188437708803 | 0.4539556574751165 | True | `None None` |
| 2026-11-29T16:13:32Z | `dec_f5277a000040` | `action.refused` | `binary` | 1.7597515616049102e-05 | 0.004194902375919283 | True | `None None` |
| 2026-11-29T16:27:32Z | `dec_f5277a000041` | `action.succeeded` | `binary` | 0.9997872174571619 | 0.014585515638040985 | True | `None None` |
| 2026-11-29T16:27:32Z | `dec_f5277a000041` | `membership.confirmed` | `count` | 0.045157565313810655 | 0.21452107989716643 | True | `None None` |
| 2026-11-29T16:27:32Z | `dec_f5277a000041` | `observed.exec.modality.visual_heavy.n` | `count` | 0.044991392907092365 | 0.2141888448262886 | True | `None None` |
| 2026-11-29T16:27:32Z | `dec_f5277a000041` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571387832976 | 7.719274044646982e-07 | True | `None None` |
| 2026-11-29T16:27:32Z | `dec_f5277a000041` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.9999999598908187 | 7.889628739006513e-07 | True | `None None` |
| 2026-11-29T16:27:32Z | `dec_f5277a000041` | `result.new` | `binary` | 0.25245382301385255 | 0.4344201770861282 | True | `None None` |
| 2026-11-29T16:27:32Z | `dec_f5277a000041` | `action.refused` | `binary` | 3.3936196092254487e-06 | 0.00184217482682057 | True | `None None` |
| 2026-11-29T16:29:05Z | `dec_f5277a000042` | `action.succeeded` | `binary` | 0.998813476087568 | 0.034425514860888295 | True | `None None` |
| 2026-11-29T16:29:05Z | `dec_f5277a000042` | `membership.confirmed` | `count` | 0.0437234080785943 | 0.211011660375522 | True | `None None` |
| 2026-11-29T16:29:05Z | `dec_f5277a000042` | `observed.exec.modality.visual_heavy.n` | `count` | 0.043257317110876006 | 0.20981303509642102 | True | `None None` |
| 2026-11-29T16:29:05Z | `dec_f5277a000042` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571399146522 | 7.63858375213654e-07 | True | `None None` |
| 2026-11-29T16:29:05Z | `dec_f5277a000042` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999965965024 | 7.845450516079983e-07 | True | `None None` |
| 2026-11-29T16:29:05Z | `dec_f5277a000042` | `result.new` | `binary` | 0.07108171660460752 | 0.25696129313410176 | True | `None None` |
| 2026-11-29T16:29:05Z | `dec_f5277a000042` | `action.refused` | `binary` | 1.5994316811233324e-05 | 0.003999257555229854 | True | `None None` |
| 2026-11-29T16:30:55Z | `dec_f5277a000043` | `action.succeeded` | `binary` | 0.9999269411320756 | 0.008547135796641547 | True | `None None` |
| 2026-11-29T16:30:55Z | `dec_f5277a000043` | `membership.confirmed` | `count` | 0.042969895566713365 | 0.20916318915193574 | True | `None None` |
| 2026-11-29T16:30:55Z | `dec_f5277a000043` | `observed.exec.modality.visual_heavy.n` | `count` | 0.043650877573415965 | 0.21089887935152257 | True | `None None` |
| 2026-11-29T16:30:55Z | `dec_f5277a000043` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571397380447 | 7.607748589998015e-07 | True | `None None` |
| 2026-11-29T16:30:55Z | `dec_f5277a000043` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 2.999999957755344 | 7.681992412345572e-07 | True | `None None` |
| 2026-11-29T16:30:55Z | `dec_f5277a000043` | `result.new` | `binary` | 0.8865442638923552 | 0.31714906913298246 | True | `None None` |
| 2026-11-29T16:30:55Z | `dec_f5277a000043` | `action.refused` | `binary` | 1.2838733787650557e-06 | 0.0011330806372161705 | True | `None None` |
| 2026-11-29T16:32:50Z | `dec_f5277a000044` | `action.succeeded` | `binary` | 0.9994600410935938 | 0.023230741503138197 | True | `None None` |
| 2026-11-29T16:32:50Z | `dec_f5277a000044` | `membership.confirmed` | `count` | 0.039846392058714604 | 0.20119648469133275 | True | `None None` |
| 2026-11-29T16:32:50Z | `dec_f5277a000044` | `observed.exec.modality.visual_heavy.n` | `count` | 0.039735368863823936 | 0.20101694176982066 | True | `None None` |
| 2026-11-29T16:32:50Z | `dec_f5277a000044` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571429925215 | 7.476864659175266e-07 | True | `None None` |
| 2026-11-29T16:32:50Z | `dec_f5277a000044` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000000354249545 | 7.861342187612057e-07 | True | `None None` |
| 2026-11-29T16:32:50Z | `dec_f5277a000044` | `result.new` | `binary` | 0.6201008602266102 | 0.4853614976209261 | True | `None None` |
| 2026-11-29T16:32:50Z | `dec_f5277a000044` | `action.refused` | `binary` | 6.144389253268322e-06 | 0.0024787802443437834 | True | `None None` |
| 2026-11-29T16:34:31Z | `dec_f5277a000045` | `action.succeeded` | `binary` | 0.9996539427785487 | 0.018599394233436577 | True | `None None` |
| 2026-11-29T16:34:31Z | `dec_f5277a000045` | `membership.confirmed` | `count` | 0.03885298189948782 | 0.19862480623945264 | True | `None None` |
| 2026-11-29T16:34:31Z | `dec_f5277a000045` | `observed.exec.modality.visual_heavy.n` | `count` | 0.03968578993828498 | 0.2008532044704723 | True | `None None` |
| 2026-11-29T16:34:31Z | `dec_f5277a000045` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571407346128 | 7.271371143249342e-07 | True | `None None` |
| 2026-11-29T16:34:31Z | `dec_f5277a000045` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000028413468 | 7.318298271778279e-07 | True | `None None` |
| 2026-11-29T16:34:31Z | `dec_f5277a000045` | `result.new` | `binary` | 0.2842418603396193 | 0.45105257472970006 | True | `None None` |
| 2026-11-29T16:34:31Z | `dec_f5277a000045` | `action.refused` | `binary` | 2.579251097976583e-06 | 0.0016060026293379336 | True | `None None` |
| 2026-11-29T16:36:00Z | `dec_f5277a000046` | `action.succeeded` | `binary` | 0.9999066791554867 | 0.00965982068846414 | True | `None None` |
| 2026-11-29T16:36:00Z | `dec_f5277a000046` | `membership.confirmed` | `count` | 0.04024829440040134 | 0.20229261038855634 | True | `None None` |
| 2026-11-29T16:36:00Z | `dec_f5277a000046` | `observed.exec.modality.visual_heavy.n` | `count` | 0.03977381294825132 | 0.2010301772137792 | True | `None None` |
| 2026-11-29T16:36:00Z | `dec_f5277a000046` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857139493997 | 7.281641510589061e-07 | True | `None None` |
| 2026-11-29T16:36:00Z | `dec_f5277a000046` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.00000000412689 | 7.561230347758212e-07 | True | `None None` |
| 2026-11-29T16:36:00Z | `dec_f5277a000046` | `result.new` | `binary` | 0.3140934593281478 | 0.4641538087050724 | True | `None None` |
| 2026-11-29T16:36:00Z | `dec_f5277a000046` | `action.refused` | `binary` | 3.1899509366278783e-06 | 0.0017860405260914155 | True | `None None` |
| 2026-11-29T16:37:44Z | `dec_f5277a000047` | `action.succeeded` | `binary` | 0.9998786164950095 | 0.01101674956759865 | True | `None None` |
| 2026-11-29T16:37:44Z | `dec_f5277a000047` | `membership.confirmed` | `count` | 0.03915179429329413 | 0.19954371275154184 | True | `None None` |
| 2026-11-29T16:37:44Z | `dec_f5277a000047` | `observed.exec.modality.visual_heavy.n` | `count` | 0.04036122616955829 | 0.2027718292308903 | True | `None None` |
| 2026-11-29T16:37:44Z | `dec_f5277a000047` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571347611786 | 7.312423847341239e-07 | True | `None None` |
| 2026-11-29T16:37:44Z | `dec_f5277a000047` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000000310102153 | 7.541180624226974e-07 | True | `None None` |
| 2026-11-29T16:37:44Z | `dec_f5277a000047` | `result.new` | `binary` | 0.9566680021732973 | 0.20360337863367922 | True | `None None` |
| 2026-11-29T16:37:44Z | `dec_f5277a000047` | `action.refused` | `binary` | 3.189960936641317e-06 | 0.0017860433255636717 | True | `None None` |
| 2026-11-29T16:39:16Z | `dec_f5277a000048` | `action.succeeded` | `binary` | 0.9996764717749252 | 0.017983980498274956 | True | `None None` |
| 2026-11-29T16:39:16Z | `dec_f5277a000048` | `membership.confirmed` | `count` | 0.03842424871072908 | 0.19761060287964208 | True | `None None` |
| 2026-11-29T16:39:16Z | `dec_f5277a000048` | `observed.exec.modality.visual_heavy.n` | `count` | 0.0385956038767938 | 0.19811225148255945 | True | `None None` |
| 2026-11-29T16:39:16Z | `dec_f5277a000048` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571364871322 | 7.413991007097539e-07 | True | `None None` |
| 2026-11-29T16:39:16Z | `dec_f5277a000048` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000026276917 | 7.768688797145947e-07 | True | `None None` |
| 2026-11-29T16:39:16Z | `dec_f5277a000048` | `result.new` | `binary` | 0.5257978492560532 | 0.49933402745433036 | True | `None None` |
| 2026-11-29T16:39:16Z | `dec_f5277a000048` | `action.refused` | `binary` | 4.7446156042618625e-06 | 0.0021782086890113697 | True | `None None` |
| 2026-11-29T16:52:46Z | `dec_f5277a000049` | `action.succeeded` | `binary` | 0.1260092063708443 | 0.33185973886663966 | True | `None None` |
| 2026-11-29T16:52:46Z | `dec_f5277a000049` | `membership.confirmed` | `count` | 0.03964413537867144 | 0.20087506127068752 | True | `None None` |
| 2026-11-29T16:52:46Z | `dec_f5277a000049` | `observed.exec.modality.visual_heavy.n` | `count` | 0.03777177554710336 | 0.19629803819726405 | True | `None None` |
| 2026-11-29T16:52:46Z | `dec_f5277a000049` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571394112804 | 7.096031018391388e-07 | True | `None None` |
| 2026-11-29T16:52:46Z | `dec_f5277a000049` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000055462253 | 7.551501950884288e-07 | True | `None None` |
| 2026-11-29T16:52:46Z | `dec_f5277a000049` | `result.new` | `binary` | 0.8872999212128101 | 0.3162258228363887 | True | `None None` |
| 2026-11-29T16:52:46Z | `dec_f5277a000049` | `action.refused` | `binary` | 0.00022306846953677644 | 0.014933810966885678 | True | `None None` |
| 2026-11-29T16:54:15Z | `dec_f5277a000050` | `action.succeeded` | `binary` | 0.999989849433086 | 0.0031859792654682505 | True | `None None` |
| 2026-11-29T16:54:15Z | `dec_f5277a000050` | `membership.confirmed` | `count` | 0.04318389538025014 | 0.20963190554580846 | True | `None None` |
| 2026-11-29T16:54:15Z | `dec_f5277a000050` | `observed.exec.modality.visual_heavy.n` | `count` | 0.042186012394089166 | 0.20710438182415994 | True | `None None` |
| 2026-11-29T16:54:15Z | `dec_f5277a000050` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571377577986 | 7.110348212163542e-07 | True | `None None` |
| 2026-11-29T16:54:15Z | `dec_f5277a000050` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000005480073 | 7.434688022661889e-07 | True | `None None` |
| 2026-11-29T16:54:15Z | `dec_f5277a000050` | `result.new` | `binary` | 0.22538351667629086 | 0.4178346408412292 | True | `None None` |
| 2026-11-29T16:54:15Z | `dec_f5277a000050` | `action.refused` | `binary` | 2.661196445066774e-06 | 0.0016313152249336283 | True | `None None` |
| 2026-11-29T16:56:17Z | `dec_f5277a000051` | `action.succeeded` | `binary` | 0.9999999748484334 | 0.0001585924524515758 | True | `None None` |
| 2026-11-29T16:56:17Z | `dec_f5277a000051` | `membership.confirmed` | `count` | 0.032637486078476 | 0.18181236745827528 | True | `None None` |
| 2026-11-29T16:56:17Z | `dec_f5277a000051` | `observed.exec.modality.visual_heavy.n` | `count` | 0.03278184457306673 | 0.1822179398161061 | True | `None None` |
| 2026-11-29T16:56:17Z | `dec_f5277a000051` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571360630368 | 6.620124530200101e-07 | True | `None None` |
| 2026-11-29T16:56:17Z | `dec_f5277a000051` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000089196834 | 6.680297930754615e-07 | True | `None None` |
| 2026-11-29T16:56:17Z | `dec_f5277a000051` | `result.new` | `binary` | 0.9998433339607994 | 0.012515650001209523 | True | `None None` |
| 2026-11-29T16:56:17Z | `dec_f5277a000051` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T16:58:14Z | `dec_f5277a000052` | `action.succeeded` | `binary` | 0.9999954477254206 | 0.0021336011474035917 | True | `None None` |
| 2026-11-29T16:58:14Z | `dec_f5277a000052` | `membership.confirmed` | `count` | 0.03341909995087962 | 0.1841029887293115 | True | `None None` |
| 2026-11-29T16:58:14Z | `dec_f5277a000052` | `observed.exec.modality.visual_heavy.n` | `count` | 0.03396975465985978 | 0.18563642247440446 | True | `None None` |
| 2026-11-29T16:58:14Z | `dec_f5277a000052` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571371279006 | 6.542889666643528e-07 | True | `None None` |
| 2026-11-29T16:58:14Z | `dec_f5277a000052` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000057841203 | 6.71073818402429e-07 | True | `None None` |
| 2026-11-29T16:58:14Z | `dec_f5277a000052` | `result.new` | `binary` | 0.3898385299509774 | 0.48771349224379495 | True | `None None` |
| 2026-11-29T16:58:14Z | `dec_f5277a000052` | `action.refused` | `binary` | 1.2463533491969067e-06 | 0.0011164012700638761 | True | `None None` |
| 2026-11-29T17:00:09Z | `dec_f5277a000053` | `action.succeeded` | `binary` | 0.9999905128126314 | 0.003080113206015513 | True | `None None` |
| 2026-11-29T17:00:09Z | `dec_f5277a000053` | `membership.confirmed` | `count` | 0.031104903746141655 | 0.17756840789967865 | True | `None None` |
| 2026-11-29T17:00:09Z | `dec_f5277a000053` | `observed.exec.modality.visual_heavy.n` | `count` | 0.03183729006336887 | 0.17967871547151248 | True | `None None` |
| 2026-11-29T17:00:09Z | `dec_f5277a000053` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571307919393 | 6.176335462625236e-07 | True | `None None` |
| 2026-11-29T17:00:09Z | `dec_f5277a000053` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000000451131017 | 6.524640939270994e-07 | True | `None None` |
| 2026-11-29T17:00:09Z | `dec_f5277a000053` | `result.new` | `binary` | 0.8960179494122557 | 0.30523725811786495 | True | `None None` |
| 2026-11-29T17:00:09Z | `dec_f5277a000053` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T17:02:09Z | `dec_f5277a000054` | `action.succeeded` | `binary` | 0.999924341904806 | 0.008697837147629572 | True | `None None` |
| 2026-11-29T17:02:09Z | `dec_f5277a000054` | `membership.confirmed` | `count` | 0.031246824747322575 | 0.1779935659328577 | True | `None None` |
| 2026-11-29T17:02:09Z | `dec_f5277a000054` | `observed.exec.modality.visual_heavy.n` | `count` | 0.029970249939366558 | 0.17427331263202256 | True | `None None` |
| 2026-11-29T17:02:09Z | `dec_f5277a000054` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571372521926 | 5.985119718329922e-07 | True | `None None` |
| 2026-11-29T17:02:09Z | `dec_f5277a000054` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000092009803 | 6.183712648354222e-07 | True | `None None` |
| 2026-11-29T17:02:09Z | `dec_f5277a000054` | `result.new` | `binary` | 0.9101788973540851 | 0.285925291230746 | True | `None None` |
| 2026-11-29T17:02:09Z | `dec_f5277a000054` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T17:04:07Z | `dec_f5277a000055` | `action.succeeded` | `binary` | 0.9999869389560292 | 0.003613983035369461 | True | `None None` |
| 2026-11-29T17:04:07Z | `dec_f5277a000055` | `membership.confirmed` | `count` | 0.030683816331042082 | 0.1763991137235311 | True | `None None` |
| 2026-11-29T17:04:07Z | `dec_f5277a000055` | `observed.exec.modality.visual_heavy.n` | `count` | 0.030866789048053633 | 0.17697369290744216 | True | `None None` |
| 2026-11-29T17:04:07Z | `dec_f5277a000055` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571379926847 | 6.076110511574722e-07 | True | `None None` |
| 2026-11-29T17:04:07Z | `dec_f5277a000055` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.000000088328616 | 6.024798873471157e-07 | True | `None None` |
| 2026-11-29T17:04:07Z | `dec_f5277a000055` | `result.new` | `binary` | 0.9692540857737955 | 0.17262851150548514 | True | `None None` |
| 2026-11-29T17:04:07Z | `dec_f5277a000055` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T17:09:25Z | `dec_f5277a000056` | `action.succeeded` | `binary` | 0.9999195862658526 | 0.008967009968697252 | True | `None None` |
| 2026-11-29T17:09:25Z | `dec_f5277a000056` | `membership.confirmed` | `count` | 0.029338656094570127 | 0.17240183777173496 | True | `None None` |
| 2026-11-29T17:09:25Z | `dec_f5277a000056` | `observed.exec.modality.visual_heavy.n` | `count` | 0.028792172456862154 | 0.17072390307811183 | True | `None None` |
| 2026-11-29T17:09:25Z | `dec_f5277a000056` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.42857134047132 | 5.610698743125047e-07 | True | `None None` |
| 2026-11-29T17:09:25Z | `dec_f5277a000056` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000001084772046 | 6.099633681083683e-07 | True | `None None` |
| 2026-11-29T17:09:25Z | `dec_f5277a000056` | `result.new` | `binary` | 0.9927154535767873 | 0.08503811972651326 | True | `None None` |
| 2026-11-29T17:09:25Z | `dec_f5277a000056` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `None None` |
| 2026-11-29T17:11:14Z | `dec_f5277a000057` | `action.succeeded` | `binary` | 0.9999987058947708 | 0.0011375867239428019 | True | `` |
| 2026-11-29T17:11:14Z | `dec_f5277a000057` | `membership.confirmed` | `count` | 0.0306514617954779 | 0.1762231416221764 | True | `` |
| 2026-11-29T17:11:14Z | `dec_f5277a000057` | `observed.exec.modality.visual_heavy.n` | `count` | 0.031049660408092938 | 0.1775181969393915 | True | `` |
| 2026-11-29T17:11:14Z | `dec_f5277a000057` | `observed.exec.modality.visual_heavy.expected_cost` | `real` | 11.428571368105388 | 5.993990324620409e-07 | True | `` |
| 2026-11-29T17:11:14Z | `dec_f5277a000057` | `observed.exec.modality.visual_heavy.recovery_s` | `real` | 3.0000001093973916 | 5.923536840794866e-07 | True | `` |
| 2026-11-29T17:11:14Z | `dec_f5277a000057` | `result.new` | `binary` | 0.9993977228309897 | 0.024533944469285387 | True | `` |
| 2026-11-29T17:11:14Z | `dec_f5277a000057` | `action.refused` | `binary` | 1.0000000000000008e-06 | 0.0009999994999998754 | True | `` |

## Experiments (0 registry records)

Redacted in this section by the run logs' rules: none.


## Learning updates

* updates: 91 {"fast": 57, "frequent": 32, "slow_adapters": 2}
* with a measured behavioural change: 91
* meta-updates: {"applied": 0, "bootstrap_mix_last": 1.0, "meta_grad_norms_applied": [], "n": 58, "reward_versions": ["rpsi1-s1.0-2832ea12e35d5bab", "rpsi1-s1.0-c92b53a9f34211c2", "rpsi1-s1.0-43c1f6467f572aa7", "rpsi1-s1.0-100f183f946a7d61", "rpsi1-s1.0-3364ab63e9c0cc14", "rpsi1-s1.0-f4e71352da87ef65", "rpsi1-s1.0-9f6cfecaf4b51b1f", "rpsi1-s1.0-6ade63a38f558927", "rpsi1-s1.0-5998e2ecaca1473c", "rpsi1-s1.0-00b28a4fed1b08dc", "rpsi1-s1.0-805e5e8f43cbae74", "rpsi1-s1.0-535b6c69fb46a162", "rpsi1-s1.0-d1d651eebae1242b", "rpsi1-s1.0-0bebcbed7f553f07", "rpsi1-s1.0-94358bc05cdd8e6d", "rpsi1-s1.0-c48e9b679f6f533c", "rpsi1-s1.0-0d347544df2cedec", "rpsi1-s1.0-0b431d8f49d9a022", "rpsi1-s1.0-e2cf51567b4945b4", "rpsi1-s1.0-5283c2197eb12d42", "rpsi1-s1.0-143dc37327e63ba0", "rpsi1-s1.0-07b0b85cb9c3b6fc", "rpsi1-s1.0-55fa4c3b175a9687", "rpsi1-s1.0-2e20e71843da2fb7", "rpsi1-s1.0-086b46b7a50f7019", "rpsi1-s1.0-e9a4dcb307d71272", "rpsi1-s1.0-3584ccfc518913dc", "rpsi1-s1.0-3cb635d489605c7d", "rpsi1-s1.0-dc02067560a0e8aa", "rpsi1-s1.0-efc99bc7b78d60f1", "rpsi1-s1.0-d853a21386b5ccc0", "rpsi1-s1.0-17276306f6a6bb13", "rpsi1-s1.0-5f41c052340854e9", "rpsi1-s1.0-0db9b09ab50b4527", "rpsi1-s1.0-605bf3b785ae0f7d", "rpsi1-s1.0-c92a4aa49011547c", "rpsi1-s1.0-3a38190e4e0d503b", "rpsi1-s1.0-b2799fe28312a042", "rpsi1-s1.0-84f95685e72f6dc6", "rpsi1-s1.0-85b99113451c0ebb", "rpsi1-s1.0-375b5ab8ff7eaced", "rpsi1-s1.0-614add7b8acb868d", "rpsi1-s1.0-b17d6abf3b610bdb", "rpsi1-s1.0-ffa9daf063584612", "rpsi1-s1.0-0e558bd1012cbd39", "rpsi1-s1.0-fcde02b656e6b45c", "rpsi1-s1.0-c8c5778cdab69aab", "rpsi1-s1.0-bea77d328381338c", "rpsi1-s1.0-6cafdf6fd49df8e6", "rpsi1-s1.0-e4dd2b465a624a4d", "rpsi1-s1.0-cc26231eddfc41bb", "rpsi1-s1.0-a293cea9eb6dcb9d", "rpsi1-s1.0-b96cbc13def5ec21", "rpsi1-s1.0-2b76b8361da28ce6", "rpsi1-s1.0-5376df1651025aaf", "rpsi1-s1.0-ad533d565ec2dd45", "rpsi1-s1.0-43240cccf712c18d"], "skipped_reasons": {"insufficient_independent_outcomes": 28, "no_policy_update_recorded": 3, "zero_advantage": 27}}

| timescale:group | updates | non-zero | sum of delta norms | largest |
|---|---|---|---|---|
| `frequent:experiential` | 32 | 32 | 6.27853 | 0.368016 |
| `frequent:heads` | 32 | 32 | 8.4417 | 0.482842 |
| `slow_adapters:semantic_adapters` | 2 | 2 | 0.0404279 | 0.0297345 |
